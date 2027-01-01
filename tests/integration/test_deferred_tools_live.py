"""
Loading deferred tools during a run, against the real endpoints.

GPT and Claude load tools through their own API (OpenAI's Responses API, Bedrock
runtime and Mantle). Through Chat Completions and on Gemini, loaded tools are added
to the request's tools. Each model has to find the tools on the list, load them, and
call them with the right arguments.

Needs OPENAI_API_KEY, GEMINI_API_KEY and Bedrock credentials; a case without its
credentials is skipped. Run with:
uv run --no-sync pytest tests/integration/test_deferred_tools_live.py -m integration
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from grasp_agents import LLMAgent
from grasp_agents.llm.cloud_llm import APIProvider
from grasp_agents.llm_providers import GeminiLLM, OpenAILLM, OpenAIResponsesLLM
from grasp_agents.tools import ToolGroup
from grasp_agents.types.items import (
    FunctionToolCallItem,
    FunctionToolOutputItem,
    list_loaded_tools,
)
from tests._helpers import AddTool, MultiplyTool
from tests.integration.test_bedrock_live import _llm as _bedrock_llm
from tests.integration.test_bedrock_live import (
    bedrock_region as bedrock_region,  # ruff: ignore[useless-import-alias]
)

if TYPE_CHECKING:
    from grasp_agents.llm.cloud_llm import CloudLLM


def _make_llm(name: str, request: pytest.FixtureRequest) -> CloudLLM:
    def _provider(vendor: str, key_fixture: str) -> APIProvider:
        api_key = request.getfixturevalue(key_fixture)
        return APIProvider(name=vendor, base_url=None, api_key=api_key)

    if name == "openai-responses":
        return OpenAIResponsesLLM(
            model_name="gpt-6-luna", api_provider=_provider("openai", "openai_api_key")
        )
    if name == "gemini":
        return GeminiLLM(
            model_name="gemini-3.5-flash-lite",
            api_provider=_provider("google", "google_api_key"),
        )
    region = request.getfixturevalue("bedrock_region")
    if name == "gpt-completions":
        return OpenAILLM(
            model_name="global.openai.gpt-6-luna",
            platform="bedrock",
            platform_config={"aws_region": region},
            llm_settings={"reasoning_effort": "none"},
        )
    return _bedrock_llm(name, region)


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("name", "native"),
    [
        ("openai-responses", True),
        ("gpt-runtime", True),
        ("gpt-mantle", True),
        ("claude-runtime", True),
        ("claude-mantle", True),
        ("gpt-completions", False),
        ("gemini", False),
    ],
)
async def test_a_model_loads_the_tools_it_needs_and_uses_them(
    name: str, native: bool, stream: bool, request: pytest.FixtureRequest
) -> None:
    llm = _make_llm(name, request)
    assert llm.loads_deferred_tools is native
    math = ToolGroup(
        name="math",
        description="Exact arithmetic on integers.",
        tools=[AddTool(), MultiplyTool()],
    )
    agent = LLMAgent[str, str, Any](
        name="calculator",
        llm=llm,
        stream_llm=stream,
        sys_prompt="You calculate with your tools only, never in your head.",
        deferred_tools=[math],
        max_turns=8,
    )

    out = await agent.run("What is 1729 * 4104, plus 12?")

    calls = {
        m.call_id: m for m in agent.transcript if isinstance(m, FunctionToolCallItem)
    }
    results = {
        calls[m.call_id].name: m.text
        for m in agent.transcript
        if isinstance(m, FunctionToolOutputItem)
    }
    assert results["multiply"] == "7095816"
    assert results["add"] == "7095828"
    assert set(list_loaded_tools(agent.transcript)) == {"add", "multiply"}
    assert "7095828" in out.payloads[0].replace(",", "")
