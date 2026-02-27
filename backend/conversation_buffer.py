"""
ConversationBuffer: A rolling 60-second window of transcript utterances with emotion data.
Designed as a headless, modular component that can be deployed independently
(e.g., on wearable hardware like smart glasses).

Emotion data comes from Modulate's Velma-2 STT API, which provides 26 granular
emotion labels per utterance (e.g., Happy, Sad, Bored, Excited).
"""

import time
from dataclasses import dataclass, field
from typing import List, Optional


BUFFER_WINDOW_SECONDS = 60

# Mapping from Modulate's 26 emotion labels to a numeric score (-1.0 to 1.0)
# and a simplified category (positive / negative / neutral).
EMOTION_SCORES = {
    # Strong positive
    "Excited": 0.9,
    "Happy": 0.8,
    "Proud": 0.8,
    "Affectionate": 0.8,
    "Amused": 0.7,
    "Confident": 0.6,
    # Mild positive
    "Interested": 0.5,
    "Hopeful": 0.5,
    "Relieved": 0.4,
    "Calm": 0.3,
    # Neutral
    "Neutral": 0.0,
    "Surprised": 0.1,
    # Mild negative
    "Confused": -0.3,
    "Tired": -0.3,
    "Bored": -0.4,
    "Concerned": -0.4,
    "Disappointed": -0.5,
    "Anxious": -0.5,
    "Stressed": -0.5,
    # Strong negative
    "Frustrated": -0.6,
    "Afraid": -0.6,
    "Ashamed": -0.6,
    "Sad": -0.7,
    "Disgusted": -0.7,
    "Angry": -0.8,
    "Contemptuous": -0.8,
}

POSITIVE_EMOTIONS = {e for e, s in EMOTION_SCORES.items() if s > 0.2}
NEGATIVE_EMOTIONS = {e for e, s in EMOTION_SCORES.items() if s < -0.2}
NEUTRAL_EMOTIONS = {e for e, s in EMOTION_SCORES.items() if -0.2 <= s <= 0.2}


def emotion_to_score(emotion: str) -> float:
    """Convert a Modulate emotion label to a numeric score (-1.0 to 1.0)."""
    return EMOTION_SCORES.get(emotion, 0.0)


def emotion_to_category(emotion: str) -> str:
    """Convert a Modulate emotion label to a simplified category."""
    if emotion in POSITIVE_EMOTIONS:
        return "positive"
    if emotion in NEGATIVE_EMOTIONS:
        return "negative"
    return "neutral"


@dataclass
class Utterance:
    text: str
    emotion: str  # Modulate emotion label, e.g. "Happy", "Bored", "Neutral"
    emotion_score: float  # derived numeric score, -1.0 to 1.0
    speaker: int = 0  # speaker ID from diarization (1-indexed, 0 = unknown)
    timestamp: float = field(default_factory=time.time)


class ConversationBuffer:
    """Maintains a rolling window of recent utterances with emotion data."""

    def __init__(self, window_seconds: int = BUFFER_WINDOW_SECONDS):
        self.window_seconds = window_seconds
        self._utterances: List[Utterance] = []

    def add(
        self,
        text: str,
        emotion: str = "Neutral",
        emotion_score: float = 0.0,
        speaker: int = 0,
    ) -> None:
        """Add a new utterance to the buffer."""
        self._utterances.append(
            Utterance(
                text=text.strip(),
                emotion=emotion,
                emotion_score=emotion_score,
                speaker=speaker,
            )
        )
        self._prune()

    def _prune(self) -> None:
        """Remove utterances older than the rolling window."""
        cutoff = time.time() - self.window_seconds
        self._utterances = [u for u in self._utterances if u.timestamp >= cutoff]

    @property
    def utterances(self) -> List[Utterance]:
        self._prune()
        return list(self._utterances)

    @property
    def recent_emotions(self) -> List[str]:
        """Return list of emotion labels for recent utterances."""
        return [u.emotion for u in self.utterances]

    @property
    def average_emotion_score(self) -> float:
        """Compute the average emotion score across the buffer."""
        utts = self.utterances
        if not utts:
            return 0.0
        return sum(u.emotion_score for u in utts) / len(utts)

    @property
    def last_n_emotions(self) -> List[str]:
        """Return the last 3 emotion labels."""
        return self.recent_emotions[-3:]

    @property
    def full_context(self) -> str:
        """Return the full transcript text from the buffer as a single string."""
        return " ".join(u.text for u in self.utterances if u.text)

    def clear(self) -> None:
        self._utterances.clear()

    def __len__(self) -> int:
        return len(self.utterances)
