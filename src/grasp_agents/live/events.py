"""Events a live speech session streams to its caller."""

from typing import Literal

from pydantic import BaseModel

from grasp_agents.types.events import Event


class LiveAudio(BaseModel):
    """A chunk of the model's speech: 16-bit mono PCM."""

    pcm: bytes
    sample_rate: int


class LiveTurn(BaseModel):
    """
    One exchange of a live conversation: what the user said and what the model
    actually spoke, cut short where the user interrupted it.
    """

    user_text: str
    assistant_text: str


class LiveAudioEvent(Event[LiveAudio], frozen=True):
    type: Literal["live.audio"] = "live.audio"


class LiveInterruptedEvent(Event[None], frozen=True):
    """
    The user started speaking over the model, which stopped. Speech already
    received but not yet played should be dropped.
    """

    type: Literal["live.interrupted"] = "live.interrupted"
    data: None = None


class LiveTurnCompletedEvent(Event[LiveTurn], frozen=True):
    type: Literal["live.turn_completed"] = "live.turn_completed"


type LiveEvent = LiveAudioEvent | LiveInterruptedEvent | LiveTurnCompletedEvent
