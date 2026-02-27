"""
Date Wingman – FastAPI Backend

WebSocket service that:
1. Receives "start_step" commands from the browser (which video step to analyze)
2. Extracts audio from the local video file
3. Sends it to Modulate's Velma-2 batch STT API (emotion + diarization)
4. Runs the WingmanEngine (Groq LLM) against a rolling ConversationBuffer
5. Pushes transcript + nudge events back to the frontend via WebSocket

Uses Modulate batch REST API for reliable emotion-aware transcription.
"""

import os
import json
import asyncio
import logging
import subprocess
import tempfile
from typing import Optional

import httpx
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from dotenv import load_dotenv

from conversation_buffer import (
    ConversationBuffer,
    emotion_to_score,
    emotion_to_category,
)
from wingman import WingmanEngine

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"), override=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("wingman-backend")

app = FastAPI(title="Date Wingman")

MODULATE_API_KEY = os.getenv("MODULATE_API_KEY", "")
DEMO_MODE = os.getenv("DEMO_MODE", "false").lower() == "true"

MODULATE_BATCH_URL = "https://modulate-developer-apis.com/api/velma-2-stt-batch"

# Serve frontend static files
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

# Serve demo videos
VIDEOS_DIR = os.path.join(os.path.dirname(__file__), "videos")
if os.path.isdir(VIDEOS_DIR):
    app.mount("/videos", StaticFiles(directory=VIDEOS_DIR), name="videos")

# Video file mapping (1-indexed)
VIDEO_FILES = {i: os.path.join(VIDEOS_DIR, f"{i}.MOV") for i in range(1, 7)}


@app.get("/")
async def root():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.get("/api/config")
async def get_config():
    """Return app configuration flags to the frontend."""
    return {"demo_mode": DEMO_MODE}


# ---- Modulate Velma-2 Batch API ----


def extract_audio_wav(video_path: str, output_path: str) -> bool:
    """Extract 16kHz mono WAV audio from a video file using ffmpeg."""
    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                video_path,
                "-ar",
                "16000",
                "-ac",
                "1",
                "-acodec",
                "pcm_s16le",
                output_path,
            ],
            capture_output=True,
            timeout=30,
        )
        if result.returncode != 0:
            logger.error("ffmpeg error: %s", result.stderr.decode()[-300:])
            return False
        logger.info(
            "Extracted audio from %s -> %s", os.path.basename(video_path), output_path
        )
        return True
    except Exception as e:
        logger.error("Audio extraction failed: %s", e)
        return False


async def analyze_with_modulate(wav_path: str) -> list:
    """
    Send a WAV file to Modulate's Velma-2 batch STT API.
    Returns a list of utterance dicts with text, emotion, speaker.
    """
    if not MODULATE_API_KEY:
        logger.error("MODULATE_API_KEY not set")
        return []

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            with open(wav_path, "rb") as f:
                resp = await client.post(
                    MODULATE_BATCH_URL,
                    headers={"X-API-Key": MODULATE_API_KEY},
                    files={"upload_file": (os.path.basename(wav_path), f, "audio/wav")},
                    data={
                        "speaker_diarization": "true",
                        "emotion_signal": "true",
                    },
                )

            if resp.status_code != 200:
                logger.error(
                    "Modulate batch API error %d: %s", resp.status_code, resp.text[:300]
                )
                return []

            data = resp.json()
            utterances = data.get("utterances", [])
            logger.info(
                "Modulate batch result: %d utterance(s), total text: '%s'",
                len(utterances),
                data.get("text", "")[:80],
            )
            return utterances

    except Exception as e:
        logger.error("Modulate batch API call failed: %s", e)
        return []


# ---- Pre-extract audio on startup for faster response ----

# Cache extracted WAV paths so we don't re-extract every time
_audio_cache: dict[int, str] = {}


@app.on_event("startup")
async def preextract_audio():
    """Pre-extract audio from all video files on startup for faster analysis."""
    temp_dir = tempfile.mkdtemp(prefix="wingman_audio_")
    logger.info("Pre-extracting audio to %s", temp_dir)

    for idx, video_path in VIDEO_FILES.items():
        if not os.path.exists(video_path):
            logger.warning("Video file not found: %s", video_path)
            continue

        wav_path = os.path.join(temp_dir, f"video_{idx}.wav")
        if extract_audio_wav(video_path, wav_path):
            _audio_cache[idx] = wav_path
            logger.info("Cached audio for video %d: %s", idx, wav_path)

    logger.info(
        "Audio pre-extraction complete: %d/%d videos",
        len(_audio_cache),
        len(VIDEO_FILES),
    )


# ---- WebSocket endpoint ----


@app.websocket("/ws/audio")
async def audio_websocket(ws: WebSocket):
    """
    Frontend sends JSON control messages:
      {"type": "start_step", "index": N}  — analyze video N (0-indexed)

    Backend responds with:
      {"type": "transcript", ...}  — Modulate transcription + emotion
      {"type": "nudge", ...}       — Groq-generated dating suggestion
      {"type": "error", ...}       — error message
      {"type": "step_complete", "index": N}  — analysis for step N is done
    """
    await ws.accept()
    logger.info("Client WebSocket connected")

    buffer = ConversationBuffer()
    engine = WingmanEngine()
    send_lock = asyncio.Lock()

    # Track background analysis tasks so we can cancel on disconnect
    active_tasks: list[asyncio.Task] = []

    async def safe_send(data: dict):
        """Send JSON to frontend, guarded by lock to avoid concurrent writes."""
        try:
            async with send_lock:
                await ws.send_json(data)
        except Exception:
            pass

    async def process_step(step_index: int):
        """
        Full pipeline for one video step:
        1. Get pre-extracted audio
        2. Call Modulate batch API
        3. Process utterances + run Groq
        4. Send results to frontend
        """
        video_num = step_index + 1  # videos are 1-indexed
        logger.info("Processing step %d (video %d)", step_index, video_num)

        wav_path = _audio_cache.get(video_num)
        if not wav_path or not os.path.exists(wav_path):
            logger.error("No cached audio for video %d", video_num)
            await safe_send(
                {
                    "type": "error",
                    "message": f"No audio available for video {video_num}",
                }
            )
            await safe_send({"type": "step_complete", "index": step_index})
            return

        # Step 1: Modulate batch analysis
        utterances = await analyze_with_modulate(wav_path)

        if not utterances:
            logger.warning("No utterances from Modulate for video %d", video_num)
            await safe_send(
                {
                    "type": "error",
                    "message": "Modulate returned no utterances",
                }
            )
            await safe_send({"type": "step_complete", "index": step_index})
            return

        # Step 2: Process each utterance — send transcript events + build buffer
        for utt in utterances:
            text = utt.get("text", "").strip()
            if not text:
                continue

            emotion = utt.get("emotion") or "Neutral"
            speaker = utt.get("speaker", 0)
            score = emotion_to_score(emotion)
            category = emotion_to_category(emotion)

            # Send transcript to frontend
            await safe_send(
                {
                    "type": "transcript",
                    "text": text,
                    "is_final": True,
                    "emotion": emotion,
                    "emotion_score": score,
                    "emotion_category": category,
                    "speaker": speaker,
                }
            )

            # Add to conversation buffer
            buffer.add(text, emotion, score, speaker)
            logger.info(
                "Utterance [speaker %d]: '%s' emotion=%s (%.2f)",
                speaker,
                text[:50],
                emotion,
                score,
            )

        # Step 3: Run Groq evaluation for nudge
        logger.info("Running wingman evaluation, buffer has %d utterances", len(buffer))
        nudge = await engine.evaluate(buffer)

        if nudge:
            # Determine best emotion: prefer Groq-inferred over Modulate's "Neutral"
            # Check if Modulate's dominant emotion for this step was Neutral
            modulate_emotions = [utt.get("emotion", "Neutral") for utt in utterances]
            dominant_modulate = (
                modulate_emotions[-1] if modulate_emotions else "Neutral"
            )
            groq_emotion = nudge.detected_emotion or "Neutral"

            # If Modulate said Neutral but Groq inferred something more specific, use Groq's
            best_emotion = dominant_modulate
            if dominant_modulate == "Neutral" and groq_emotion != "Neutral":
                best_emotion = groq_emotion
                logger.info(
                    "Overriding Modulate Neutral with Groq-inferred emotion: %s",
                    groq_emotion,
                )

            best_score = emotion_to_score(best_emotion)
            best_category = emotion_to_category(best_emotion)

            # If we upgraded the emotion, send a corrected transcript event
            # so the frontend has the right emotion before showing results
            if best_emotion != dominant_modulate:
                last_text = utterances[-1].get("text", "") if utterances else ""
                await safe_send(
                    {
                        "type": "transcript",
                        "text": last_text,
                        "is_final": True,
                        "emotion": best_emotion,
                        "emotion_score": best_score,
                        "emotion_category": best_category,
                        "speaker": utterances[-1].get("speaker", 0)
                        if utterances
                        else 0,
                    }
                )

            await safe_send(
                {
                    "type": "nudge",
                    "category": nudge.category,
                    "message": nudge.message,
                    "confidence": nudge.confidence,
                    "detected_emotion": best_emotion,
                    "detected_emotion_score": best_score,
                    "detected_emotion_category": best_category,
                }
            )
            logger.info(
                "Nudge sent: [%s] %s (emotion: %s)",
                nudge.category,
                nudge.message,
                best_emotion,
            )
        else:
            logger.info("No nudge generated")

        # Signal step complete
        await safe_send({"type": "step_complete", "index": step_index})
        logger.info("Step %d complete", step_index)

    try:
        while True:
            message = await ws.receive()

            if message["type"] == "websocket.disconnect":
                break

            # Handle text messages (JSON control commands)
            if "text" in message and message["text"]:
                try:
                    ctrl = json.loads(message["text"])
                    ctrl_type = ctrl.get("type", "")

                    if ctrl_type == "start_step":
                        step_idx = ctrl.get("index", 0)
                        logger.info("Frontend: start_step %d", step_idx)

                        # Run analysis in background so WS stays responsive
                        task = asyncio.create_task(process_step(step_idx))
                        active_tasks.append(task)
                        # Clean up completed tasks
                        active_tasks[:] = [t for t in active_tasks if not t.done()]

                except json.JSONDecodeError:
                    logger.warning("Received non-JSON text message, ignoring")

            # Ignore binary messages (no longer needed — audio comes from local files)
            elif "bytes" in message and message["bytes"]:
                pass  # silently ignore

    except WebSocketDisconnect:
        logger.info("Client disconnected")
    except Exception as e:
        logger.error("WebSocket error: %s", e, exc_info=True)
    finally:
        # Cancel any in-flight analysis tasks
        for task in active_tasks:
            task.cancel()
        logger.info("Session ended")
