"""
WingmanEngine: LLM-powered dating coach that evaluates the conversation buffer
and generates contextual, specific behavioral nudges using Groq (LLaMA 3.3 70B).
Falls back to basic rules if no API key is configured.

Uses Modulate's rich emotion labels (26 categories) for deeper conversational
awareness compared to simple positive/negative/neutral sentiment.
"""

import os
import re
import time
import json
import logging
from dataclasses import dataclass
from typing import Optional, List

import httpx

from conversation_buffer import ConversationBuffer, POSITIVE_EMOTIONS, NEGATIVE_EMOTIONS

logger = logging.getLogger("wingman-backend")

# Cooldown between nudges (seconds) to avoid spamming the user
NUDGE_COOLDOWN_SECONDS = 0.3

# Minimum number of substantial final utterances before we start evaluating
MIN_UTTERANCES_TO_EVALUATE = 1

# How many recent utterances to include in the LLM context
CONTEXT_WINDOW = 12

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"), override=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """\
You are a real-time dating coach whispering advice into someone's ear during a date. \
You can hear both sides of the conversation and see each person's emotional state in real time. \
Your job is to give ONE short, specific, actionable piece of advice based on what was JUST said \
and the emotional signals you're reading.

Rules:
- Reference the ACTUAL words, topics, or emotions from the conversation. Never be generic.
- Keep it to 1-2 sentences MAX. Be punchy and direct.
- You have access to granular emotion labels per utterance from voice analysis (e.g., Happy, Bored, \
Excited, Frustrated, Interested, Anxious, Sad, Amused, Hopeful, Confident). Use these for precise advice.
- Pay attention to EMOTIONAL SHIFTS — if someone just went from Anxious to Interested, or from \
Happy to Sad, call that out and advise accordingly.
- If the date is going well (positive emotions trending), suggest ways to deepen the connection: \
share something personal, find common ground, or suggest a future activity together.
- If emotions dip (negative emotions detected), suggest empathy moves: validate their feelings, \
ask a gentle question, or offer a comforting pivot.
- If you detect nervousness (Anxious, Stressed), suggest calming moves: humor, shared vulnerability, \
or a compliment to put them at ease.
- If you detect excitement or joy (Excited, Happy, Amused), suggest riding the wave: match their \
energy, build on the topic, share your own enthusiasm.
- If vulnerability appears (Sad, Concerned), suggest emotional presence: listen actively, \
don't try to fix it, acknowledge their courage in sharing.
- When the mood recovers after a dip, suggest celebrating the moment or expressing gratitude.
- Format your response as JSON: {"category": "tip|boost|warning|insight", "message": "...", "confidence": 0.0-1.0, "detected_emotion": "..."}
- "tip" = something to say/do next, "boost" = things are going great keep going, \
"warning" = something is off or needs care, "insight" = observation about the emotional dynamic
- "detected_emotion" = your best assessment of the speaker's PRIMARY emotion right now. \
Choose from: Excited, Happy, Proud, Affectionate, Amused, Confident, Interested, Hopeful, \
Relieved, Calm, Neutral, Surprised, Confused, Tired, Bored, Concerned, Disappointed, \
Anxious, Stressed, Frustrated, Afraid, Ashamed, Sad, Disgusted, Angry, Contemptuous. \
Use the transcript words, tone cues, and context to infer the real emotion — do NOT just \
echo the voice-analysis label if it says "Neutral" but the words clearly convey a specific feeling.
- ONLY output the JSON, nothing else.\
"""


@dataclass
class Nudge:
    category: str  # "warning" | "tip" | "boost" | "insight"
    message: str
    confidence: float  # 0.0-1.0
    timestamp: float
    detected_emotion: str = "Neutral"  # Groq-inferred emotion from transcript context


class WingmanEngine:
    """Evaluates a ConversationBuffer and produces actionable dating nudges via Groq."""

    def __init__(self):
        self._last_nudge_time: float = 0.0
        self._nudge_history: List[Nudge] = []
        self._last_nudge_message: str = ""
        self._http_client = httpx.AsyncClient(timeout=15.0)

    async def evaluate(self, buffer: ConversationBuffer) -> Optional[Nudge]:
        """
        Run LLM-powered evaluation against conversation buffer.
        Returns a Nudge if warranted, otherwise None.
        """
        now = time.time()
        if now - self._last_nudge_time < NUDGE_COOLDOWN_SECONDS:
            return None

        utts = buffer.utterances
        if len(utts) < MIN_UTTERANCES_TO_EVALUATE:
            return None

        # Build conversation transcript for LLM
        recent = utts[-CONTEXT_WINDOW:]
        transcript_lines = []
        for u in recent:
            speaker_tag = f"Speaker {u.speaker}" if u.speaker else "Speaker"
            emotion_tag = (
                f"[{speaker_tag} | emotion={u.emotion}, score={u.emotion_score:.2f}]"
            )
            transcript_lines.append(f'{emotion_tag} "{u.text}"')

        transcript = "\n".join(transcript_lines)

        # Try LLM-powered nudge, fall back to rules if it fails
        nudge = None
        if GROQ_API_KEY and GROQ_API_KEY != "your-groq-api-key-here":
            nudge = await self._groq_evaluate(transcript, now)

        # Fallback: always run rule-based nudges if Groq didn't produce one
        if nudge is None:
            nudge = self._fallback_evaluate(utts, now)

        # Dedup: don't repeat the exact same nudge message back-to-back
        if nudge and nudge.message == self._last_nudge_message:
            return None

        if nudge:
            self._last_nudge_time = now
            self._last_nudge_message = nudge.message
            self._nudge_history.append(nudge)

        return nudge

    async def _groq_evaluate(self, transcript: str, now: float) -> Optional[Nudge]:
        """Call Groq API (OpenAI-compatible) with conversation context to get a contextual nudge."""
        try:
            resp = await self._http_client.post(
                GROQ_URL,
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": GROQ_MODEL,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": f"Recent conversation (with emotion labels):\n{transcript}",
                        },
                    ],
                    "temperature": 0.7,
                    "max_tokens": 1024,
                    "response_format": {"type": "json_object"},
                },
            )

            if resp.status_code != 200:
                logger.warning(
                    "Groq API error %s: %s", resp.status_code, resp.text[:200]
                )
                return None

            data = resp.json()
            text = data["choices"][0]["message"]["content"].strip()
            logger.info("Groq raw response: %s", text[:300])

            # Strip markdown code fences if present
            if text.startswith("```"):
                text = text.split("\n", 1)[-1]
                if text.endswith("```"):
                    text = text[:-3]
                text = text.strip()

            # Try direct parse, then regex extraction as fallback
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                # Extract JSON object with nested quotes
                match = re.search(r'\{.*?"message"\s*:\s*".*?".*?\}', text, re.DOTALL)
                if match:
                    try:
                        parsed = json.loads(match.group())
                    except json.JSONDecodeError:
                        logger.warning(
                            "Regex-extracted JSON still invalid: %s",
                            match.group()[:200],
                        )
                        return None
                else:
                    logger.warning(
                        "Could not extract JSON from Groq response: %s", text[:300]
                    )
                    return None
            category = parsed.get("category", "tip")
            if category not in ("tip", "boost", "warning", "insight"):
                category = "tip"

            detected_emotion = parsed.get("detected_emotion", "Neutral")
            # Validate it's one of our known emotions
            from conversation_buffer import EMOTION_SCORES

            if detected_emotion not in EMOTION_SCORES:
                detected_emotion = "Neutral"

            return Nudge(
                category=category,
                message=parsed["message"],
                confidence=float(parsed.get("confidence", 0.7)),
                timestamp=now,
                detected_emotion=detected_emotion,
            )

        except Exception as e:
            logger.warning("Groq nudge generation failed: %s", e)
            return None

    def _fallback_evaluate(self, utts, now: float) -> Optional[Nudge]:
        """Rule-based fallback — produces contextual nudges based on conversation content and emotion."""
        last = utts[-1]
        text_lower = last.text.lower()

        # Check for questions being asked
        is_question = any(
            q in last.text for q in ["?", "what", "how", "why", "where", "when", "who"]
        )

        # Check for personal/fun topics
        personal_topics = [
            "hobby",
            "weekend",
            "weekday",
            "weeknight",
            "work",
            "job",
            "career",
            "travel",
            "vacation",
            "food",
            "restaurant",
            "movie",
            "music",
            "book",
            "sport",
            "game",
            "family",
            "friend",
            "pet",
        ]
        has_personal_topic = any(topic in text_lower for topic in personal_topics)

        # Check for emotions/feelings expressed in words
        feelings = [
            "love",
            "like",
            "enjoy",
            "hate",
            "hated",
            "prefer",
            "favorite",
            "best",
            "worst",
            "amazing",
            "awesome",
            "terrible",
            "boring",
            "fun",
            "excited",
            "happy",
            "sad",
            "tired",
            "stressed",
        ]
        expressed_feeling = any(f in text_lower for f in feelings)

        # Check for suggestions/offers
        suggestions = ["should", "could", "would", "try", "maybe", "perhaps", "let's"]
        making_suggestion = any(s in text_lower for s in suggestions)

        # Get emotion trend from recent utterances
        last_emotions = (
            [u.emotion for u in utts[-3:]]
            if len(utts) >= 3
            else [u.emotion for u in utts]
        )
        negative_count = sum(1 for e in last_emotions if e in NEGATIVE_EMOTIONS)
        has_negative_streak = len(last_emotions) >= 2 and negative_count >= 2

        # --- Emotion-specific rules (leveraging Modulate's granular emotions) ---

        # Bored — they're disengaged, change topic
        if last.emotion == "Bored":
            return Nudge(
                category="warning",
                message="They seem bored. Switch to something more exciting — ask about their dream trip or a wild experience.",
                confidence=0.85,
                timestamp=now,
            )

        # Excited — ride the wave
        if last.emotion == "Excited":
            return Nudge(
                category="boost",
                message=f"They're excited about '{last.text[:40]}...' Match their energy and dig deeper!",
                confidence=0.85,
                timestamp=now,
            )

        # Interested — good sign, keep going
        if last.emotion == "Interested":
            return Nudge(
                category="boost",
                message=f"They're genuinely interested! Ask a follow-up about '{last.text[:40]}...'",
                confidence=0.80,
                timestamp=now,
            )

        # Frustrated or Angry — tread carefully
        if last.emotion in ("Frustrated", "Angry"):
            return Nudge(
                category="warning",
                message="They sound frustrated. Acknowledge it — 'That sounds really tough' — then gently shift topics.",
                confidence=0.85,
                timestamp=now,
            )

        # Sad — show empathy
        if last.emotion == "Sad":
            return Nudge(
                category="warning",
                message="Sensitive moment. Show genuine empathy, then ask what helps them feel better.",
                confidence=0.80,
                timestamp=now,
            )

        # Anxious or Stressed — help them relax
        if last.emotion in ("Anxious", "Stressed"):
            return Nudge(
                category="tip",
                message="They seem tense. Keep things light and reassuring. Share something relatable to put them at ease.",
                confidence=0.75,
                timestamp=now,
            )

        # Amused — great, keep the humor going
        if last.emotion == "Amused":
            return Nudge(
                category="boost",
                message="They're laughing! Keep the playful energy. Tell a related funny story or callback.",
                confidence=0.80,
                timestamp=now,
            )

        # Tired — be considerate
        if last.emotion == "Tired":
            return Nudge(
                category="insight",
                message="They seem low-energy. Keep it easy and warm. No heavy topics right now.",
                confidence=0.70,
                timestamp=now,
            )

        # Negative streak - recovery mode
        if has_negative_streak:
            emotions_str = ", ".join(last_emotions[-2:])
            return Nudge(
                category="warning",
                message=f"Mood trending down ({emotions_str}). Try lightening things up — ask about something they genuinely enjoy.",
                confidence=0.85,
                timestamp=now,
            )

        # They're asking a question
        if is_question:
            if "you" in text_lower:
                return Nudge(
                    category="boost",
                    message="They're asking about YOU! Give a genuine answer, then flip it back: 'What about you?'",
                    confidence=0.80,
                    timestamp=now,
                )
            else:
                return Nudge(
                    category="tip",
                    message=f"They asked: '{last.text[:40]}...' Answer thoughtfully, then ask their opinion on it.",
                    confidence=0.75,
                    timestamp=now,
                )

        # They shared something personal with emotion
        if expressed_feeling and has_personal_topic:
            return Nudge(
                category="boost",
                message=f"Great! They opened up about '{last.text[:45]}...' Match their energy and share your own take.",
                confidence=0.80,
                timestamp=now,
            )

        # They mentioned a specific topic
        if has_personal_topic:
            return Nudge(
                category="tip",
                message=f"Topic identified: '{last.text[:40]}...' Ask what specifically they enjoy about it.",
                confidence=0.70,
                timestamp=now,
            )

        # They're making a suggestion
        if making_suggestion:
            return Nudge(
                category="tip",
                message="They suggested something. Show enthusiasm or offer an alternative that includes both of you.",
                confidence=0.75,
                timestamp=now,
            )

        # Positive emotion (generic)
        if last.emotion in POSITIVE_EMOTIONS:
            return Nudge(
                category="boost",
                message=f"Good energy ({last.emotion})! Build on: '{last.text[:40]}...' Ask for more details or a story.",
                confidence=0.75,
                timestamp=now,
            )

        # Negative emotion (generic)
        if last.emotion in NEGATIVE_EMOTIONS:
            return Nudge(
                category="warning",
                message=f"They're feeling {last.emotion.lower()}. Acknowledge their feelings, then gently pivot to something positive.",
                confidence=0.70,
                timestamp=now,
            )

        # Short response - they're not engaged
        if len(last.text.split()) <= 3:
            return Nudge(
                category="insight",
                message="Brief reply. Try a more specific or playful question to draw them out.",
                confidence=0.65,
                timestamp=now,
            )

        # Long response - they're engaged
        if len(last.text.split()) >= 10:
            return Nudge(
                category="boost",
                message="They're sharing! Pick one detail from what they said and ask about it specifically.",
                confidence=0.70,
                timestamp=now,
            )

        # Default - try to identify any topic
        return Nudge(
            category="tip",
            message=f"Based on: '{last.text[:40]}...' Ask what sparked their interest in this topic.",
            confidence=0.60,
            timestamp=now,
        )

    @property
    def history(self) -> List[Nudge]:
        return list(self._nudge_history)
