"""``NovaSonicSession`` over a scripted Bedrock bidirectional stream."""

import asyncio
import base64
import json
from typing import Any, Self

import pytest

pytest.importorskip("aws_sdk_bedrock_runtime")

from aws_sdk_bedrock_runtime.aio import AsyncBedrockRuntimeClient
from aws_sdk_bedrock_runtime.models import (
    BidirectionalOutputPayloadPart,
    InvokeModelWithBidirectionalStreamInput,
    InvokeModelWithBidirectionalStreamOperationInput,
    InvokeModelWithBidirectionalStreamOperationOutput,
    InvokeModelWithBidirectionalStreamOutput,
    InvokeModelWithBidirectionalStreamOutputChunk,
)
from smithy_core.aio.eventstream import AsyncDuplexEventStream
from smithy_core.shapes import ShapeID
from smithy_http.aio.crt import AWSCRTHTTPClient

from grasp_agents.live import (
    LiveAudioEvent,
    LiveEvent,
    LiveInterruptedEvent,
    LiveTurn,
    LiveTurnCompletedEvent,
)
from grasp_agents.live.nova_sonic import NovaSonicSession, _make_client


class _Publisher:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send(self, event: InvokeModelWithBidirectionalStreamInput) -> None:
        assert event.value.bytes_ is not None
        self.sent.append(json.loads(event.value.bytes_)["event"])

    async def close(self) -> None:
        pass

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        pass


class _Receiver:
    def __init__(self, events: list[dict[str, Any]]) -> None:
        self._chunks = [
            InvokeModelWithBidirectionalStreamOutputChunk(
                value=BidirectionalOutputPayloadPart(
                    bytes_=json.dumps({"event": event}).encode()
                )
            )
            for event in events
        ]

    async def receive(self) -> InvokeModelWithBidirectionalStreamOutput | None:
        return self._chunks.pop(0) if self._chunks else None

    async def close(self) -> None:
        pass

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> InvokeModelWithBidirectionalStreamOutput:
        chunk = await self.receive()
        if chunk is None:
            raise StopAsyncIteration
        return chunk

    async def __enter__(self) -> Self:
        return self

    async def __exit__(self, *_: object) -> None:
        pass


class _ScriptedClient(AsyncBedrockRuntimeClient):
    def __init__(self, output: list[dict[str, Any]]) -> None:
        super().__init__()
        self.publisher = _Publisher()
        self._output = output

    async def invoke_model_with_bidirectional_stream(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        input: InvokeModelWithBidirectionalStreamOperationInput,
        plugins: Any = None,
    ) -> AsyncDuplexEventStream[Any, Any, Any]:
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        future.set_result(
            (
                InvokeModelWithBidirectionalStreamOperationOutput(),
                _Receiver(self._output),
            )
        )
        return AsyncDuplexEventStream(input_stream=self.publisher, output_future=future)


def _text_block(
    content_id: str, role: str, stage: str, text: str, stop_reason: str
) -> list[dict[str, Any]]:
    fields = json.dumps({"generationStage": stage})
    return [
        {
            "contentStart": {
                "contentId": content_id,
                "type": "TEXT",
                "role": role,
                "additionalModelFields": fields,
            }
        },
        {"textOutput": {"contentId": content_id, "content": text}},
        {
            "contentEnd": {
                "contentId": content_id,
                "type": "TEXT",
                "stopReason": stop_reason,
            }
        },
    ]


def _audio(pcm: bytes) -> dict[str, Any]:
    return {"audioOutput": {"content": base64.b64encode(pcm).decode()}}


async def _collect(output: list[dict[str, Any]]) -> list[LiveEvent]:
    async with NovaSonicSession(
        system_prompt="Be brief.", client=_ScriptedClient(output)
    ) as session:
        return [event async for event in session.events()]


@pytest.mark.asyncio
async def test_opens_with_system_prompt_history_and_audio_input() -> None:
    client = _ScriptedClient([])
    session = NovaSonicSession(
        system_prompt="Be brief.",
        history=[LiveTurn(user_text="Hi", assistant_text="Hello!")],
        endpointing_sensitivity="HIGH",
        client=client,
    )
    await session.start()
    await session.send_audio(b"\x01\x02")
    await session.aclose()

    sent = client.publisher.sent
    kinds = [next(iter(event)) for event in sent]
    assert kinds[:2] == ["sessionStart", "promptStart"]
    session_start = sent[0]["sessionStart"]
    assert session_start["turnDetectionConfiguration"] == {
        "endpointingSensitivity": "HIGH"
    }
    text_blocks = [
        (sent[i]["contentStart"]["role"], sent[i + 1]["textInput"]["content"])
        for i, kind in enumerate(kinds)
        if kind == "contentStart" and sent[i]["contentStart"]["type"] == "TEXT"
    ]
    assert text_blocks == [
        ("SYSTEM", "Be brief."),
        ("USER", "Hi"),
        ("ASSISTANT", "Hello!"),
    ]
    audio_start = sent[-5]["contentStart"]
    assert (audio_start["type"], audio_start["role"]) == ("AUDIO", "USER")
    assert base64.b64decode(sent[-4]["audioInput"]["content"]) == b"\x01\x02"
    assert kinds[-3:] == ["contentEnd", "promptEnd", "sessionEnd"]


@pytest.mark.asyncio
async def test_speech_and_final_transcripts_make_a_turn() -> None:
    events = await _collect(
        [
            *_text_block("u1", "USER", "FINAL", "What is a prime", "END_TURN"),
            *_text_block("u2", "USER", "FINAL", "number?", "END_TURN"),
            *_text_block("a1", "ASSISTANT", "SPECULATIVE", "A guess.", "PARTIAL_TURN"),
            _audio(b"\x00\x01"),
            *_text_block(
                "a2", "ASSISTANT", "FINAL", "A number with two", "PARTIAL_TURN"
            ),
            *_text_block("a3", "ASSISTANT", "FINAL", "divisors.", "END_TURN"),
        ]
    )

    assert len(events) == 2
    audio, turn = events
    assert isinstance(audio, LiveAudioEvent)
    assert audio.data.pcm == b"\x00\x01"
    assert audio.data.sample_rate == 24_000
    assert isinstance(turn, LiveTurnCompletedEvent)
    assert turn.data == LiveTurn(
        user_text="What is a prime number?",
        assistant_text="A number with two divisors.",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "interruption",
    [
        _text_block("a2", "ASSISTANT", "FINAL", "A number", "INTERRUPTED"),
        [
            *_text_block("a2", "ASSISTANT", "FINAL", "A number", "PARTIAL_TURN"),
            *_text_block(
                "a3", "ASSISTANT", "FINAL", '{ "interrupted" : true }', "END_TURN"
            ),
        ],
    ],
    ids=["stop-reason", "text-marker"],
)
async def test_interruption_is_signalled_and_keeps_the_spoken_text(
    interruption: list[dict[str, Any]],
) -> None:
    events = await _collect(
        [
            *_text_block("u1", "USER", "FINAL", "What is a prime?", "END_TURN"),
            _audio(b"\x00\x01"),
            *interruption,
        ]
    )

    assert [type(event) for event in events] == [
        LiveAudioEvent,
        LiveInterruptedEvent,
        LiveTurnCompletedEvent,
    ]
    turn = events[-1]
    assert isinstance(turn, LiveTurnCompletedEvent)
    assert turn.data == LiveTurn(
        user_text="What is a prime?", assistant_text="A number"
    )


class TestSignIn:
    @pytest.mark.asyncio
    async def test_an_api_key_signs_with_the_bearer_scheme_alone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test-api-key")
        client = await _make_client("eu-north-1")
        config = await client._ensure_setup()

        assert config.token == "test-api-key"
        assert list(config.auth_schemes or {}) == [ShapeID("smithy.api#httpBearerAuth")]
        assert config.region == "eu-north-1"
        assert isinstance(config.transport, AWSCRTHTTPClient)
        await client.close()

    @pytest.mark.asyncio
    async def test_without_an_api_key_the_session_signs_with_sigv4(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        client = await _make_client("us-east-1")
        config = await client._ensure_setup()

        assert config.token is None
        assert ShapeID("aws.auth#sigv4") in (config.auth_schemes or {})
        assert isinstance(config.transport, AWSCRTHTTPClient)
        await client.close()
