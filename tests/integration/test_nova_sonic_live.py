"""Live Amazon Nova Sonic round trip on AWS Bedrock (credentials in env)."""

import asyncio
import os

import pytest

pytest.importorskip("aws_sdk_bedrock_runtime")

from grasp_agents.live import LiveAudioEvent, LiveTurnCompletedEvent
from grasp_agents.live.nova_sonic import NovaSonicSession

pytestmark = pytest.mark.integration

# 32 ms of silence at 16 kHz, 16-bit mono: what an open, quiet microphone sends.
_SILENCE = bytes(1024)


@pytest.mark.asyncio
async def test_nova_sonic_answers_a_question_in_speech() -> None:
    if not (
        os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
        or os.environ.get("AWS_ACCESS_KEY_ID")
    ):
        pytest.skip("Neither AWS_BEARER_TOKEN_BEDROCK nor AWS_ACCESS_KEY_ID is set")
    region = os.environ.get("AWS_REGION") or "us-east-1"

    async with NovaSonicSession(
        system_prompt="Answer in one short sentence.", region=region
    ) as session:

        async def stream_silence() -> None:
            while True:
                await session.send_audio(_SILENCE)
                await asyncio.sleep(0.032)

        microphone = asyncio.create_task(stream_silence())
        await session.send_text("What is two plus two?")
        audio_bytes = 0
        turn: LiveTurnCompletedEvent | None = None
        try:
            async with asyncio.timeout(60):
                async for event in session.events():
                    if isinstance(event, LiveAudioEvent):
                        audio_bytes += len(event.data.pcm)
                    elif isinstance(event, LiveTurnCompletedEvent):
                        turn = event
                        break
        finally:
            microphone.cancel()

    assert audio_bytes > 0
    assert turn is not None
    assert turn.data.assistant_text
