# Live speech sessions (experimental)

`grasp_agents.live` holds one open, bidirectional connection to a
speech-to-speech model. The caller streams microphone audio in and reads the
model's speech, interruption notices and finished turns out. It is not an
agent: there is no agent loop, no tools and no checkpoint of its own. The
package is experimental and not exported from the root package; its API may
change.

The one provider is Amazon Nova Sonic on AWS Bedrock
(`live/nova_sonic.py` → `NovaSonicSession`), installed with the `nova-sonic`
extra:

```bash
pip install "grasp_agents[nova-sonic]"
```

## A session

```python
import asyncio

from grasp_agents.live import LiveAudioEvent, LiveInterruptedEvent, LiveTurn, LiveTurnCompletedEvent
from grasp_agents.live.nova_sonic import NovaSonicSession

async with NovaSonicSession(
    system_prompt="You are a friendly tutor. Keep answers short.",
    history=[LiveTurn(user_text="Hi", assistant_text="Hello! What shall we study?")],
) as session:

    async def pump_microphone() -> None:
        async for pcm in microphone_chunks():  # 16 kHz, 16-bit mono PCM
            await session.send_audio(pcm)

    mic = asyncio.create_task(pump_microphone())
    async for event in session.events():
        if isinstance(event, LiveAudioEvent):
            speaker.play(event.data.pcm)  # 24 kHz, 16-bit mono PCM
        elif isinstance(event, LiveInterruptedEvent):
            speaker.clear()  # the user spoke over the model
        elif isinstance(event, LiveTurnCompletedEvent):
            save(event.data.user_text, event.data.assistant_text)
    mic.cancel()
```

- `start()` (or `async with`) opens the stream and sends the system prompt,
  then `history` as alternating user and assistant text, then opens the audio
  input.
- `send_audio(pcm)` sends microphone audio; `send_text(text)` sends a typed
  user message, which the model answers in speech.
- `events()` yields until the stream closes:
  - `LiveAudioEvent`: a chunk of the model's speech (`LiveAudio`: PCM bytes and
    sample rate).
  - `LiveInterruptedEvent`: the user started speaking and the model stopped.
    Drop any speech received but not yet played.
  - `LiveTurnCompletedEvent`: a finished exchange (`LiveTurn`). `user_text` is
    the user's speech since the model last answered; `assistant_text` is what
    the model actually spoke, cut short where it was interrupted.
- `aclose()` (or leaving `async with`) ends the prompt and session and closes
  the stream.

Turn detection and barge-in are the model's own. `endpointing_sensitivity`
(`"HIGH"`, `"MEDIUM"`, `"LOW"`) sets how long a pause ends the user's turn.
`voice_id` picks the voice, `region` the Bedrock region, `model_id` the model
(default `amazon.nova-2-sonic-v1:0`).

To record a live turn in an agent's history, so a later text run continues
the same conversation, use `LLMAgent.record_exchange` (see
[Rollback](rollback.md) and [Context window](context-window.md)).

## Credentials

Without `client`, `NovaSonicSession` builds its own client when it starts:

- With a Bedrock API key in `AWS_BEARER_TOKEN_BEDROCK`, it sends that key as a
  bearer token, and SigV4 is not tried.
- Without one, it signs with SigV4 through the AWS credential chain:
  `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_SESSION_TOKEN`, then the
  shared config and credentials files.

Either way the client uses the AWS CRT HTTP client, since the stream needs
HTTP/2. Pass a configured `AsyncBedrockRuntimeClient` as `client` for
anything else.

## Contracts

- Audio in is 16 kHz, 16-bit, mono PCM; audio out is 24 kHz, 16-bit, mono PCM.
- A turn is built from the model's FINAL transcripts only; speculative
  previews never reach `LiveTurn`.
- `events()` ends when the stream closes. Stream errors propagate as the
  Bedrock SDK raises them: its service exceptions (`ThrottlingException`,
  `ModelStreamErrorException` and the like), or `OSError` for a broken
  connection.
- `history` must alternate user and assistant text, starting with the user;
  `LiveTurn` pairs keep it that way.
- One consumer reads `events()`; `send_audio` / `send_text` may run
  concurrently from another task.

## Limitations

- Bedrock closes a Nova Sonic connection after 8 minutes, which ends
  `events()`. Reconnecting (a new session seeded with the turns so far as
  `history`) is left to the caller.
- No tool use, and no usage tracking through `SessionContext.usage_tracker`:
  token totals are only logged when the session closes.
- The bidirectional stream needs HTTP/2 to the Bedrock runtime endpoint;
  proxies that only tunnel HTTP/1.1 cannot carry it.
- AWS's Python SDK for this stream is pre-1.0 and changes its API between
  minor versions, so the extra pins one minor version.
- One provider: Amazon Nova Sonic.
