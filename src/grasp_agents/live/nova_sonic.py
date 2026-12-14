"""Speech-to-speech sessions with Amazon Nova Sonic on AWS Bedrock."""

import base64
import contextlib
import json
import logging
import os
from collections.abc import AsyncIterator, Sequence
from types import TracebackType
from typing import Any, Literal, Self
from uuid import uuid4

from .events import (
    LiveAudio,
    LiveAudioEvent,
    LiveEvent,
    LiveInterruptedEvent,
    LiveTurn,
    LiveTurnCompletedEvent,
)

try:
    from aws_sdk_bedrock_runtime.aio import (
        AsyncBedrockRuntimeClient,
        AsyncBedrockRuntimeConfig,
    )
    from aws_sdk_bedrock_runtime.models import (
        BidirectionalInputPayloadPart,
        InvokeModelWithBidirectionalStreamInput,
        InvokeModelWithBidirectionalStreamInputChunk,
        InvokeModelWithBidirectionalStreamOperationInput,
        InvokeModelWithBidirectionalStreamOperationOutput,
        InvokeModelWithBidirectionalStreamOutput,
        InvokeModelWithBidirectionalStreamOutputChunk,
    )
    from smithy_core.aio.eventstream import AsyncDuplexEventStream
    from smithy_core.shapes import ShapeID
    from smithy_http.aio.auth.bearer import AsyncBearerAuthScheme
    from smithy_http.aio.crt import AWSCRTHTTPClient
except ImportError as _err:
    msg = (
        "Nova Sonic sessions require the AWS Bedrock runtime SDK. "
        "Install with: pip install grasp-agents[nova-sonic]"
    )
    raise ImportError(msg) from _err

logger = logging.getLogger(__name__)

NOVA_SONIC_MODEL_ID = "amazon.nova-2-sonic-v1:0"
INPUT_SAMPLE_RATE = 16_000
OUTPUT_SAMPLE_RATE = 24_000

_BEARER_AUTH = ShapeID("smithy.api#httpBearerAuth")

# The event reference documents a barge-in as a TEXT contentEnd whose
# stopReason is INTERRUPTED; AWS's own Nova 2 Sonic sample instead watches for
# this text output. Both are handled.
_INTERRUPTED_MARKER = '{ "interrupted" : true }'

type _Stream = AsyncDuplexEventStream[
    InvokeModelWithBidirectionalStreamInput,
    InvokeModelWithBidirectionalStreamOutput,
    InvokeModelWithBidirectionalStreamOperationOutput,
]


class NovaSonicSession:
    """
    One live conversation with Nova Sonic. Audio in is 16 kHz and audio out
    24 kHz, both 16-bit mono PCM. Turn detection and barge-in are the model's
    own; ``endpointing_sensitivity`` sets how quickly it decides the user has
    finished. Bedrock closes the connection after 8 minutes, which ends
    :meth:`events`.

    Without ``client``, the session signs in with the Bedrock API key in
    ``AWS_BEARER_TOKEN_BEDROCK`` when it is set, and otherwise with the AWS
    credential chain (environment keys, shared config and credentials files).
    """

    def __init__(
        self,
        *,
        system_prompt: str,
        history: Sequence[LiveTurn] = (),
        voice_id: str = "matthew",
        region: str = "us-east-1",
        model_id: str = NOVA_SONIC_MODEL_ID,
        endpointing_sensitivity: Literal["HIGH", "MEDIUM", "LOW"] = "MEDIUM",
        max_tokens: int = 1024,
        client: AsyncBedrockRuntimeClient | None = None,
    ) -> None:
        self._system_prompt = system_prompt
        self._history = list(history)
        self._voice_id = voice_id
        self._model_id = model_id
        self._endpointing_sensitivity = endpointing_sensitivity
        self._max_tokens = max_tokens
        self._region = region
        self._client = client
        self._prompt_name = str(uuid4())
        self._audio_content_name = str(uuid4())
        self._parser = _OutputParser()
        self._stream: _Stream | None = None

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def start(self) -> None:
        """Open the stream and send the system prompt and history."""
        if self._client is None:
            self._client = await _make_client(self._region)
        self._stream = await self._client.invoke_model_with_bidirectional_stream(
            InvokeModelWithBidirectionalStreamOperationInput(model_id=self._model_id)
        )
        await self._send(
            {
                "sessionStart": {
                    "inferenceConfiguration": {
                        "maxTokens": self._max_tokens,
                        "topP": 0.9,
                        "temperature": 0.7,
                    },
                    "turnDetectionConfiguration": {
                        "endpointingSensitivity": self._endpointing_sensitivity
                    },
                }
            }
        )
        await self._send(
            {
                "promptStart": {
                    "promptName": self._prompt_name,
                    "textOutputConfiguration": {"mediaType": "text/plain"},
                    "audioOutputConfiguration": {
                        "mediaType": "audio/lpcm",
                        "sampleRateHertz": OUTPUT_SAMPLE_RATE,
                        "sampleSizeBits": 16,
                        "channelCount": 1,
                        "voiceId": self._voice_id,
                        "encoding": "base64",
                        "audioType": "SPEECH",
                    },
                }
            }
        )
        await self._send_text("SYSTEM", self._system_prompt)
        for turn in self._history:
            await self._send_text("USER", turn.user_text)
            await self._send_text("ASSISTANT", turn.assistant_text)
        await self._send(
            {
                "contentStart": {
                    "promptName": self._prompt_name,
                    "contentName": self._audio_content_name,
                    "type": "AUDIO",
                    "interactive": True,
                    "role": "USER",
                    "audioInputConfiguration": {
                        "mediaType": "audio/lpcm",
                        "sampleRateHertz": INPUT_SAMPLE_RATE,
                        "sampleSizeBits": 16,
                        "channelCount": 1,
                        "audioType": "SPEECH",
                        "encoding": "base64",
                    },
                }
            }
        )
        logger.info("Nova Sonic session opened (%d history turns)", len(self._history))

    async def send_text(self, text: str) -> None:
        """Send a typed user message; the model answers it in speech."""
        await self._send_text("USER", text, interactive=True)

    async def send_audio(self, pcm: bytes) -> None:
        """Send a chunk of the user's microphone audio (16 kHz 16-bit mono PCM)."""
        await self._send(
            {
                "audioInput": {
                    "promptName": self._prompt_name,
                    "contentName": self._audio_content_name,
                    "content": base64.b64encode(pcm).decode(),
                }
            }
        )

    async def events(self) -> AsyncIterator[LiveEvent]:
        """
        The model's speech, interruptions and completed turns, until the
        stream closes. Stream errors propagate as the Bedrock SDK raises them:
        its service exceptions (``ThrottlingException``,
        ``ModelStreamErrorException`` and the like), or ``OSError`` for a broken
        connection.
        """
        _, output = await self._require_stream().await_output()
        async for chunk in output:
            # The SDK raises the error variants itself; only chunks carry events.
            if (
                not isinstance(chunk, InvokeModelWithBidirectionalStreamOutputChunk)
                or chunk.value.bytes_ is None
            ):
                continue
            payload: dict[str, Any] = json.loads(chunk.value.bytes_)
            for event in self._parser.parse(payload.get("event", {})):
                yield event

    async def aclose(self) -> None:
        if self._stream is None:
            return
        stream, self._stream = self._stream, None
        end_events: list[dict[str, Any]] = [
            {
                "contentEnd": {
                    "promptName": self._prompt_name,
                    "contentName": self._audio_content_name,
                }
            },
            {"promptEnd": {"promptName": self._prompt_name}},
            {"sessionEnd": {}},
        ]
        # After Bedrock ended the stream (the 8-minute limit) these sends fail;
        # the stream still has to be closed.
        with contextlib.suppress(Exception):
            for event in end_events:
                await stream.input_stream.send(_to_chunk(event))
        await stream.close()
        usage = self._parser.usage
        logger.info(
            "Nova Sonic session closed (input tokens: %s, output tokens: %s)",
            usage.get("totalInputTokens"),
            usage.get("totalOutputTokens"),
        )

    async def _send_text(
        self,
        role: Literal["SYSTEM", "USER", "ASSISTANT"],
        text: str,
        *,
        interactive: bool = False,
    ) -> None:
        content_name = str(uuid4())
        await self._send(
            {
                "contentStart": {
                    "promptName": self._prompt_name,
                    "contentName": content_name,
                    "type": "TEXT",
                    "interactive": interactive,
                    "role": role,
                    "textInputConfiguration": {"mediaType": "text/plain"},
                }
            }
        )
        await self._send(
            {
                "textInput": {
                    "promptName": self._prompt_name,
                    "contentName": content_name,
                    "content": text,
                }
            }
        )
        await self._send(
            {
                "contentEnd": {
                    "promptName": self._prompt_name,
                    "contentName": content_name,
                }
            }
        )

    async def _send(self, event: dict[str, Any]) -> None:
        await self._require_stream().input_stream.send(_to_chunk(event))

    def _require_stream(self) -> _Stream:
        if self._stream is None:
            raise RuntimeError("The Nova Sonic session is not open; call start()")
        return self._stream


class _OutputParser:
    """
    Turns Nova Sonic output events into live events. A turn is assembled from
    FINAL transcripts only: the user's speech, joined until the model answers,
    and the model's text as actually spoken.
    """

    def __init__(self) -> None:
        # contentId → (role, generation stage) of each open text block
        self._text_blocks: dict[str, tuple[str, str]] = {}
        self._user_parts: list[str] = []
        self._assistant_parts: list[str] = []
        self.usage: dict[str, Any] = {}

    def parse(self, event: dict[str, Any]) -> list[LiveEvent]:
        if "audioOutput" in event:
            pcm = base64.b64decode(event["audioOutput"]["content"])
            return [
                LiveAudioEvent(data=LiveAudio(pcm=pcm, sample_rate=OUTPUT_SAMPLE_RATE))
            ]
        if "contentStart" in event:
            self._open_block(event["contentStart"])
        elif "textOutput" in event:
            return self._add_text(event["textOutput"])
        elif "contentEnd" in event:
            return self._close_block(event["contentEnd"])
        elif "usageEvent" in event:
            self.usage = event["usageEvent"]
        return []

    def _open_block(self, content: dict[str, Any]) -> None:
        if content.get("type") != "TEXT":
            return
        fields = json.loads(content.get("additionalModelFields") or "{}")
        stage = fields.get("generationStage", "FINAL")
        self._text_blocks[content["contentId"]] = (content.get("role", ""), stage)

    def _add_text(self, text: dict[str, Any]) -> list[LiveEvent]:
        content: str = text["content"]
        if _INTERRUPTED_MARKER in content:
            return [LiveInterruptedEvent()]
        role, stage = self._text_blocks.get(text.get("contentId", ""), ("", ""))
        if stage == "FINAL" and role == "USER":
            self._user_parts.append(content.strip())
        elif stage == "FINAL" and role == "ASSISTANT":
            self._assistant_parts.append(content.strip())
        return []

    def _close_block(self, content: dict[str, Any]) -> list[LiveEvent]:
        events: list[LiveEvent] = []
        stop_reason = content.get("stopReason")
        if stop_reason == "INTERRUPTED":
            events.append(LiveInterruptedEvent())
        role, stage = self._text_blocks.pop(content.get("contentId", ""), ("", ""))
        turn_ended = stop_reason in {"END_TURN", "INTERRUPTED"}
        if (
            role == "ASSISTANT"
            and stage == "FINAL"
            and turn_ended
            and self._assistant_parts
        ):
            events.append(
                LiveTurnCompletedEvent(
                    data=LiveTurn(
                        user_text=" ".join(self._user_parts),
                        assistant_text=" ".join(self._assistant_parts),
                    )
                )
            )
            self._user_parts = []
            self._assistant_parts = []
        return events


async def _make_client(region: str) -> AsyncBedrockRuntimeClient:
    api_key = os.environ.get("AWS_BEARER_TOKEN_BEDROCK") or None
    # The SDK's default transport has no HTTP/2, which the stream needs.
    config = await AsyncBedrockRuntimeConfig.resolve(
        region=region, transport=AWSCRTHTTPClient(), token=api_key
    )
    if api_key:
        # The SDK tries SigV4 before the token and never falls back, so the
        # token's scheme has to be the only one.
        config.auth_schemes = {_BEARER_AUTH: AsyncBearerAuthScheme()}
    return AsyncBedrockRuntimeClient(config=config)


def _to_chunk(event: dict[str, Any]) -> InvokeModelWithBidirectionalStreamInputChunk:
    payload = json.dumps({"event": event}).encode()
    return InvokeModelWithBidirectionalStreamInputChunk(
        value=BidirectionalInputPayloadPart(bytes_=payload)
    )
