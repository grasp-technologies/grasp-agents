"""
Live speech-to-speech sessions (experimental).

A live session holds one open, bidirectional connection to a speech model: the
caller streams microphone audio in and reads the model's speech, interruption
notices and finished turns out. The Amazon Nova Sonic session lives in
:mod:`grasp_agents.live.nova_sonic` and needs the ``nova-sonic`` extra. See
``docs/live.md``.
"""

from .events import (
    LiveAudio,
    LiveAudioEvent,
    LiveEvent,
    LiveInterruptedEvent,
    LiveTurn,
    LiveTurnCompletedEvent,
)

__all__ = [
    "LiveAudio",
    "LiveAudioEvent",
    "LiveEvent",
    "LiveInterruptedEvent",
    "LiveTurn",
    "LiveTurnCompletedEvent",
]
