"""
A connection that drops mid-reply is retried, whatever the SDK raises for it.

Each provider talks to a local server, so its own SDK and HTTP client run: which
exception they let through is the part that differs between providers.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable

import pytest
import pytest_asyncio

from grasp_agents.llm.cloud_llm import APIProvider, CloudLLM
from grasp_agents.llm.resilience import RetryPolicy
from grasp_agents.llm_providers.anthropic.anthropic_llm import AnthropicLLM
from grasp_agents.llm_providers.gemini.gemini_llm import GeminiLLM
from grasp_agents.llm_providers.litellm.lite_llm import LiteLLM
from grasp_agents.llm_providers.openai_completions.completions_llm import OpenAILLM
from grasp_agents.llm_providers.openai_responses.responses_llm import (
    OpenAIResponsesLLM,
)
from grasp_agents.types.items import InputMessageItem
from grasp_agents.types.llm_errors import LlmErrorTuple

_USER_MSG = [InputMessageItem.from_text("hi")]

_PARTIAL_REPLY = (
    b"HTTP/1.1 200 OK\r\n"
    b"Content-Type: text/event-stream\r\n"
    b"Transfer-Encoding: chunked\r\n\r\n"
    b"7\r\ndata: {\r\n"
)


class DroppingServer:
    """Starts every reply, then closes the connection before it ends."""

    def __init__(self) -> None:
        self.url = ""
        self.request_count = 0

    async def handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self.request_count += 1
        await reader.readuntil(b"\r\n\r\n")
        writer.write(_PARTIAL_REPLY)
        await writer.drain()
        writer.close()


@pytest_asyncio.fixture
async def dropping_server(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[DroppingServer]:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    dropping = DroppingServer()
    async with await asyncio.start_server(dropping.handle, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        dropping.url = f"http://127.0.0.1:{port}"
        yield dropping


async def _ask(llm: CloudLLM, *, streamed: bool) -> None:
    if not streamed:
        await llm.generate_response(_USER_MSG)
        return
    async for _ in llm.generate_response_stream(_USER_MSG):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [True, False], ids=["streamed", "whole"])
@pytest.mark.parametrize(
    ("llm_class", "model_name"),
    [
        (AnthropicLLM, "claude-haiku-4-5"),
        (GeminiLLM, "gemini-2.5-flash"),
        (LiteLLM, "openai/gpt-4o-mini"),
        (OpenAILLM, "gpt-4o-mini"),
        (OpenAIResponsesLLM, "gpt-4o-mini"),
    ],
)
async def test_dropped_connection_is_retried(
    dropping_server: DroppingServer,
    llm_class: Callable[..., CloudLLM],
    model_name: str,
    streamed: bool,
) -> None:
    llm = llm_class(
        model_name=model_name,
        api_provider=APIProvider(
            name="local", base_url=dropping_server.url, api_key="dummy"
        ),
        retry_policy=RetryPolicy(api_retries=1, initial_delay=0.01, max_delay=0.01),
    )

    async with asyncio.timeout(30):
        with pytest.raises(LlmErrorTuple):
            await _ask(llm, streamed=streamed)

    assert dropping_server.request_count == 2
