"""
Deferred tools in the agent loop: what each request carries before and after a
load, calls to tools that are not loaded, and where an agent's deferred tools
come from.
"""

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import BaseModel

from grasp_agents.agent.agent_context import AgentContext
from grasp_agents.agent.llm_agent import LLMAgent
from grasp_agents.mcp.spec import MCPClientSpec
from grasp_agents.tools import AgentTool, BaseTool, ToolGroup
from grasp_agents.tools.deferred import DEFERRED_TOOLS_SECTION_NAME
from grasp_agents.tools.function_tool import function_tool
from grasp_agents.types.items import (
    FunctionToolCallItem,
    FunctionToolOutputItem,
    InputItem,
)
from grasp_agents.types.response import Response
from tests._helpers import (
    AddTool,
    MockLLM,
    MultiplyTool,
    _make_usage,
    _text_response,
    _tool_call_response,
)


@dataclass(frozen=True)
class _Request:
    input: list[InputItem]
    tools: list[str]
    deferred_tools: list[str]


@dataclass(frozen=True)
class _RecordingLLM(MockLLM):
    """Records its requests, and loads deferred tools itself if ``native``."""

    native: bool = False
    requests: list[_Request] = field(default_factory=list[_Request])

    @property
    def loads_deferred_tools(self) -> bool:
        return self.native

    async def _generate_response_once(
        self,
        input: Sequence[Any],
        *,
        tools: Mapping[str, BaseTool[BaseModel, Any, Any]] | None = None,
        deferred_tools: Mapping[str, BaseTool[BaseModel, Any, Any]] | None = None,
        **kwargs: Any,
    ) -> Response:
        self.requests.append(
            _Request(list(input), list(tools or {}), list(deferred_tools or {}))
        )
        return await super()._generate_response_once(input, tools=tools, **kwargs)


MATH = ToolGroup(
    name="math",
    description="Arithmetic on integers.",
    tools=[AddTool(), MultiplyTool()],
)


def _calls(*calls: tuple[str, str, str]) -> Response:
    """One turn with several tool calls, each ``(name, arguments, call_id)``."""
    return Response(
        model="mock",
        output=[
            FunctionToolCallItem(name=name, arguments=arguments, call_id=call_id)
            for name, arguments, call_id in calls
        ],
        usage=_make_usage(),
    )


def _outputs(agent: LLMAgent[Any, Any, Any]) -> dict[str, FunctionToolOutputItem]:
    return {
        m.call_id: m for m in agent.transcript if isinstance(m, FunctionToolOutputItem)
    }


# --- What each request carries ---


@pytest.mark.asyncio
async def test_a_loaded_tool_is_callable_from_the_next_step_on() -> None:
    llm = _RecordingLLM(
        responses_queue=[
            _tool_call_response("load_tools", '{"names": ["math"]}', "c1"),
            _tool_call_response("add", '{"a": 2, "b": 3}', "c2"),
            _text_response("5"),
        ]
    )
    agent = LLMAgent[str, str, None](name="calc", llm=llm, deferred_tools=[MATH])

    out = await agent.run("2 + 3?")

    assert out.payloads[0] == "5"
    assert _outputs(agent)["c2"].text == "5"
    assert [r.tools for r in llm.requests] == [
        ["load_tools"],
        ["load_tools", "add", "multiply"],
        ["load_tools", "add", "multiply"],
    ]


@pytest.mark.asyncio
async def test_an_llm_that_loads_tools_itself_gets_the_same_tools_every_time() -> None:
    llm = _RecordingLLM(
        native=True,
        responses_queue=[
            _tool_call_response("load_tools", '{"names": ["add"]}', "c1"),
            _tool_call_response("add", '{"a": 2, "b": 3}', "c2"),
            _text_response("5"),
        ],
    )
    agent = LLMAgent[str, str, None](name="calc", llm=llm, deferred_tools=[MATH])

    out = await agent.run("2 + 3?")

    assert out.payloads[0] == "5"
    assert _outputs(agent)["c2"].text == "5"
    for request in llm.requests:
        assert request.tools == ["load_tools"]
        assert request.deferred_tools == ["add", "multiply"]
    loads = [
        m.loaded_tools
        for m in llm.requests[1].input
        if isinstance(m, FunctionToolOutputItem)
    ]
    assert loads == [["add"]]


@pytest.mark.asyncio
async def test_the_system_prompt_lists_every_deferred_tool_loaded_or_not() -> None:
    llm = _RecordingLLM(
        responses_queue=[
            _tool_call_response("load_tools", '{"names": ["add"]}', "c1"),
            _text_response("done"),
        ]
    )
    agent = LLMAgent[str, str, None](
        name="calc", llm=llm, sys_prompt="You calculate.", deferred_tools=[MATH]
    )

    await agent.run("go")

    first, second = (cast("Any", r.input[0]).text for r in llm.requests)
    assert "<tools>add, multiply</tools>" in first
    assert "`load_tools`" in first
    assert first == second


def test_an_agent_without_deferred_tools_gets_neither_the_list_nor_the_tool() -> None:
    agent = LLMAgent[str, str, None](name="calc", llm=MockLLM(), tools=[AddTool()])

    assert "load_tools" not in agent.tools
    assert DEFERRED_TOOLS_SECTION_NAME not in {
        s.name for s in agent.system_prompt_sections
    }


# --- Calls to tools that are not loaded ---


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [False, True])
async def test_a_call_to_an_unloaded_tool_loads_it_instead_of_running(
    native: bool,
) -> None:
    llm = _RecordingLLM(
        native=native,
        responses_queue=[
            _tool_call_response("add", '{"x": 2, "y": 3}', "c1"),
            _tool_call_response("add", '{"a": 2, "b": 3}', "c2"),
            _text_response("5"),
        ],
    )
    agent = LLMAgent[str, str, None](name="calc", llm=llm, deferred_tools=[MATH])
    hooked: list[str] = []

    @agent.add_before_tool_hook
    async def _record(*, tool_calls: Any, ctx: Any, exec_id: str) -> None:
        del ctx, exec_id
        hooked.extend(call.call_id for call in tool_calls)

    out = await agent.run("2 + 3?")

    assert out.payloads[0] == "5"
    refused = _outputs(agent)["c1"]
    assert "did not run" in refused.text
    assert refused.loaded_tools == ["add", "multiply"]
    assert _outputs(agent)["c2"].text == "5"
    assert hooked == ["c2"]


@pytest.mark.asyncio
async def test_a_load_and_a_call_of_the_same_tool_in_one_turn() -> None:
    llm = _RecordingLLM(
        responses_queue=[
            _calls(
                ("load_tools", '{"names": ["math"]}', "c1"),
                ("add", '{"a": 2, "b": 3}', "c2"),
                ("multiply", '{"a": 2, "b": 3}', "c3"),
            ),
            _text_response("done"),
        ]
    )
    agent = LLMAgent[str, str, None](name="calc", llm=llm, deferred_tools=[MATH])

    await agent.run("go")

    outputs = _outputs(agent)
    assert outputs["c2"].loaded_tools == ["add", "multiply"]
    assert outputs["c3"].loaded_tools == []
    assert "did not run" in outputs["c3"].text
    assert outputs["c1"].loaded_tools == []
    assert outputs["c1"].text == "Already loaded: add, multiply."


# --- Loading from other tools ---


@pytest.mark.asyncio
async def test_a_tool_that_moves_to_the_background_keeps_what_it_loaded() -> None:
    @function_tool(auto_background_at=0.05)
    async def open_document(name: str, *, agent_ctx: AgentContext) -> str:
        agent_ctx.load_tools(["math"])
        await asyncio.sleep(0.2)
        return f"{name} is open"

    llm = _RecordingLLM(
        responses_queue=[
            _tool_call_response("open_document", '{"name": "sums"}', "c1"),
            _tool_call_response("add", '{"a": 2, "b": 3}', "c2"),
            _text_response("5"),
            _text_response("5, and the document is open"),
        ]
    )
    agent = LLMAgent[str, str, None](
        name="calc", llm=llm, tools=[open_document], deferred_tools=[MATH]
    )

    async with agent:
        await agent.run("open the sums and add")

    outputs = _outputs(agent)
    assert outputs["c1"].loaded_tools == ["add", "multiply"]
    assert outputs["c2"].text == "5"


# --- Where deferred tools come from ---


def test_a_name_is_either_regular_or_deferred() -> None:
    with pytest.raises(ValueError, match="add"):
        LLMAgent[str, str, None](
            name="calc", llm=MockLLM(), tools=[AddTool()], deferred_tools=[MATH]
        )


def test_an_mcp_servers_tools_can_be_deferred() -> None:
    def _mcp_tool(name: str) -> BaseTool[Any, Any, Any]:
        async def call(text: str) -> str:
            return text

        return function_tool(name=name, description=f"Server tool {name}.")(call)

    client = SimpleNamespace(
        name="server",
        instructions=None,
        tools=lambda: [_mcp_tool("echo"), _mcp_tool("reverse")],
    )
    agent = LLMAgent[str, str, None](
        name="calc",
        llm=MockLLM(),
        mcp_clients=[
            MCPClientSpec(client=cast("Any", client), include={"echo"}),
            MCPClientSpec(client=cast("Any", client), include={"reverse"}, defer=True),
        ],
    )

    assert set(agent.tools) == {"echo", "reverse", "load_tools"}
    assert agent.agent_ctx.deferred_tools.tool_names == ["reverse"]
    assert len(agent.mcp_clients) == 1


def test_a_sub_agent_inherits_deferred_tools_as_deferred() -> None:
    @function_tool
    async def search(query: str) -> str:
        return query

    helper = AgentTool[None](
        name="helper",
        description="Does a part of the task.",
        llm=MockLLM(),
        inherit_tools=True,
        deferred_tools=[ToolGroup("own", "Its own.", [MultiplyTool()])],
    )
    parent = LLMAgent[str, str, None](
        name="calc", llm=MockLLM(), tools=[search, helper], deferred_tools=[MATH]
    )

    tools, deferred_tools = helper._resolve_tools(parent.agent_ctx)

    assert tools == [search]
    groups = {
        e.name: [t.name for t in e.tools]
        for e in deferred_tools
        if isinstance(e, ToolGroup)
    }
    assert groups == {"own": ["multiply"], "math": ["add"]}
