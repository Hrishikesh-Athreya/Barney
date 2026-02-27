# Date Wingman

A real-time conversational AI wingman that listens to your date, analyzes emotion, and delivers discreet behavioral nudges through a futuristic AR heads-up display.

## Architecture

```
Browser Mic → WebSocket → FastAPI → Modulate Velma-2 (STT + emotion)
                                         ↓
                              ConversationBuffer (60s rolling window)
                                         ↓
                              WingmanEngine (LLM + rule-based nudges)
                                         ↓
                              WebSocket → Browser HUD
```

**Modular & Headless**: The backend is fully decoupled — `ConversationBuffer` and `WingmanEngine` are standalone Python classes with no web dependencies. This means the reasoning pipeline can be deployed to edge hardware (smart glasses, wearables) with zero refactoring.

## Setup

1. **Install dependencies**:
   ```bash
   cd backend
   pip install -r requirements.txt
   ```

2. **Set your API keys**:
   ```bash
   cp .env.example .env
   # Edit .env and add your MODULATE_API_KEY, ANAM_API_KEY, GOOGLE_API_KEY
   ```

3. **Run the server**:
   ```bash
   cd backend
   uvicorn main:app --reload --host 0.0.0.0 --port 8000
   ```

4. **Open the app**: Navigate to `http://localhost:8000` and pick a scenario.

## How It Works

- **ConversationBuffer**: Maintains a rolling 60-second window of utterances with emotion labels and scores
- **WingmanEngine**: Evaluates the buffer using Gemini LLM (with rule-based fallback):
  - Detects specific emotions (Bored, Excited, Frustrated, etc.) for targeted advice
  - Sustained negative emotion streak → suggest topic pivot
  - Positive emotion spike → encourage follow-up
  - Emotion-specific nudges (e.g., Bored → change topic, Anxious → reassure)
  - Short responses → flag disengagement
  - Speaker diarization identifies who is speaking

## Tech Stack

- **Backend**: Python, FastAPI, WebSockets
- **STT**: Modulate Velma-2 Streaming API (emotion + speaker diarization)
- **LLM**: Google Gemini 2.5 Flash (nudge generation)
- **Avatar**: Anam AI (video persona for date simulation)
- **Frontend**: Vanilla JS, CSS (frosted glass AR HUD aesthetic)
