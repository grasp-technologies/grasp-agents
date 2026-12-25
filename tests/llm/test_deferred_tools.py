"""
``deferred_tools`` in an LLM request: which tools are callable, who loads them,
and how calls to tools that are not loaded pass validation.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest

from grasp_agents.llm.cloud_llm import APIProvider, CloudLLM
from grasp_agents.llm.fallback_llm import FallbackLLM
from grasp_agents.llm.llm import LLM
from grasp_agents.llm.resilience import RetryPolicy
from grasp_agents.llm_providers import (
    AnthropicLLM,
    GeminiLLM,
    LiteLLM,
    OpenAILLM,
    OpenAIResponsesLLM,
)
from grasp_agents.tools.base import BaseTool
from grasp_agents.types.errors import LLMToolCallValidationError
from grasp_agents.types.items import (
    FunctionToolOutputItem,
    InputItem,
    InputMessageItem,
)
from grasp_agents.types.llm_errors import LlmInternalServerError
from grasp_agents.types.response import Response
from tests._helpers import (
    AddTool,
    MockLLM,
    MultiplyTool,
    _text_response,
    _tool_call_response,
)

ADD, MULTIPLY = AddTool(), MultiplyTool()

ASK = InputMessageItem.from_text("2 + 3?", role="user")
LOAD = FunctionToolOutputItem(call_id="c0", output="ok", loaded_tools=["add"])


@dataclass(frozen=True)
class _ToolsLLM(MockLLM):
    """Records the names of the tools and deferred tools of each request."""

    native: bool = False
    fails: bool = False
    requests: list[tuple[list[str], list[str] | None]] = field(
        default_factory=list[tuple[list[str], list[str] | None]]
    )

    @property
    def loads_deferred_tools(self) -> bool:
        return self.native

    async def _generate_response_once(
        self,
        input: Sequence[Any],
        *,
        tools: Mapping[str, BaseTool[Any, Any, Any]] | None = None,
        deferred_tools: Mapping[str, BaseTool[Any, Any, Any]] | None = None,
        **kwargs: Any,
    ) -> Response:
        names = None if deferred_tools is None else list(deferred_tools)
        self.requests.append((list(tools or {}), names))
        if self.fails:
            request = httpx.Request("POST", "https://llm.example.com")
            raise LlmInternalServerError(
                "down", response=httpx.Response(500, request=request), body=None
            )
        return await super()._generate_response_once(input, tools=tools, **kwargs)


async def _ask(llm: LLM, *items: InputItem, stream: bool = False) -> Response | None:
    params: dict[str, Any] = {
        "tools": {"multiply": MULTIPLY},
        "deferred_tools": {"add": ADD},
    }
    if not stream:
        return await llm.generate_response([ASK, *items], **params)
    async for _ in llm.generate_response_stream([ASK, *items], **params):
        pass
    return None


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_loaded_tools_join_the_tools_by_default(stream: bool) -> None:
    llm = _ToolsLLM(responses_queue=[_text_response("a"), _text_response("b")])

    await _ask(llm, stream=stream)
    await _ask(llm, LOAD, stream=stream)

    assert llm.requests == [(["multiply"], None), (["multiply", "add"], None)]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_an_llm_that_loads_tools_gets_them_apart(stream: bool) -> None:
    llm = _ToolsLLM(native=True, responses_queue=[_text_response("a")])

    await _ask(llm, LOAD, stream=stream)

    assert llm.requests == [(["multiply"], ["add"])]


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [False, True])
async def test_only_calls_to_callable_tools_are_validated(native: bool) -> None:
    bad_call = _tool_call_response("add", '{"x": 1}', "c1")
    llm = _ToolsLLM(native=native, responses_queue=[bad_call, bad_call])

    response = await _ask(llm)
    assert response is not None
    assert [c.name for c in response.tool_call_items] == ["add"]

    with pytest.raises(LLMToolCallValidationError, match="add"):
        await _ask(llm, LOAD)


@dataclass(frozen=True)
class _OwnValidationLLM(MockLLM):
    """Overrides the validation methods without taking ``deferred_tools``."""

    def _validate_response(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        response: Response,
        *,
        tools: Mapping[str, BaseTool[Any, Any, Any]] | None = None,
        output_schema: Any | None = None,
    ) -> None:
        super()._validate_response(response, tools=tools, output_schema=output_schema)

    def _validate_tool_calls(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, response: Response, tools: Mapping[str, BaseTool[Any, Any, Any]]
    ) -> None:
        super()._validate_tool_calls(response, tools)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_validation_overrides_need_not_know_of_deferred_tools(
    stream: bool,
) -> None:
    llm = _OwnValidationLLM(
        responses_queue=[_tool_call_response("add", '{"a": 2, "b": 3}', "c1")]
    )
    params: dict[str, Any] = {"tools": {"add": ADD}}

    if stream:
        async for _ in llm.generate_response_stream([ASK], **params):
            pass
    else:
        await llm.generate_response([ASK], **params)

    assert llm.call_count == 1


@pytest.mark.asyncio
async def test_each_member_of_a_fallback_loads_tools_its_own_way() -> None:
    primary = _ToolsLLM(
        native=True, fails=True, retry_policy=RetryPolicy(api_retries=0)
    )
    fallback = _ToolsLLM(responses_queue=[_text_response("a")])

    await _ask(FallbackLLM(primary=primary, fallbacks=(fallback,)), LOAD)

    assert primary.requests == [(["multiply"], ["add"])]
    assert fallback.requests == [(["multiply", "add"], None)]


OTHER = APIProvider(name="other", base_url="https://llm.example.com/v1", api_key="k")


@pytest.mark.parametrize(
    ("llm_type", "kwargs", "expected"),
    [
        (OpenAIResponsesLLM, {}, True),
        (OpenAIResponsesLLM, {"platform": "bedrock"}, True),
        (OpenAIResponsesLLM, {"api_provider": OTHER}, False),
        (
            OpenAIResponsesLLM,
            {"api_provider": OTHER, "load_deferred_tools_via_provider": True},
            True,
        ),
        (AnthropicLLM, {}, True),
        (AnthropicLLM, {"load_deferred_tools_via_provider": False}, False),
        (OpenAILLM, {}, False),
        (GeminiLLM, {}, False),
        (LiteLLM, {}, False),
    ],
)
def test_which_llms_load_tools_themselves(
    llm_type: type[CloudLLM],
    kwargs: dict[str, Any],
    expected: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(name, "k")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "k")
    monkeypatch.setenv("AWS_REGION", "us-east-1")

    llm = llm_type(model_name="gpt-6-luna", **kwargs)

    assert llm.loads_deferred_tools is expected


def test_loading_through_an_api_that_cannot_is_refused() -> None:
    with pytest.raises(ValueError, match="load_deferred_tools_via_provider"):
        LiteLLM(model_name="gpt-6-luna", load_deferred_tools_via_provider=True)
