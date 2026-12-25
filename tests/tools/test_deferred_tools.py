"""
Deferred tools: the catalog, the list in the system prompt, and ``load_tools``.
"""

from typing import Any

import pytest

from grasp_agents.agent.agent_context import AgentContext
from grasp_agents.tools import DeferredToolCatalog, ToolGroup, load_tools
from grasp_agents.tools.deferred import (
    LISTED_DESCRIPTION_CHARS,
    render_deferred_tools_block,
)
from grasp_agents.tools.function_tool import function_tool
from grasp_agents.types.items import FunctionToolOutputItem
from tests._helpers import AddTool, MultiplyTool, _make_agent_ctx


@function_tool(description="Say hello.\n\nA second paragraph for the caller only.")
async def greet(name: str) -> str:
    return f"Hello, {name}"


MATH = ToolGroup(
    name="math",
    description="Arithmetic on integers.",
    tools=[AddTool(), MultiplyTool()],
)


def _make_ctx(*entries: Any) -> AgentContext:
    catalog = DeferredToolCatalog(entries)
    return _make_agent_ctx(
        tools={t.name: t for t in catalog.tools}, deferred_tools=catalog
    )


def _call_ctx(agent_ctx: AgentContext, call_id: str = "c1") -> AgentContext:
    return agent_ctx.for_tool_call(call_id)


async def _load(agent_ctx: AgentContext, *names: str) -> str:
    args = load_tools.in_type.model_validate({"names": list(names)})
    result = await load_tools._run(args, agent_ctx=agent_ctx)
    assert isinstance(result, str)
    return result


# --- Catalog ---


def test_a_name_loads_a_tool_or_a_whole_group() -> None:
    catalog = DeferredToolCatalog([greet, MATH])

    assert catalog.entry_names == ["greet", "math"]
    assert catalog.tool_names == ["greet", "add", "multiply"]
    assert catalog.resolve("math") == ["add", "multiply"]
    assert catalog.resolve("add") == ["add"]
    assert catalog.find_entry("add") == "math"
    assert catalog.find_entry("greet") == "greet"
    assert "math" in catalog
    assert "subtract" not in catalog


def test_a_group_cannot_take_the_name_of_a_deferred_tool() -> None:
    with pytest.raises(ValueError, match="'greet' is taken"):
        DeferredToolCatalog([greet, ToolGroup("greet", "Greetings.", [AddTool()])])


def test_filtering_drops_empty_groups() -> None:
    catalog = DeferredToolCatalog([greet, MATH])

    kept = catalog.filter_entries(lambda tool: tool.name == "add")

    assert len(kept) == 1
    assert isinstance(kept[0], ToolGroup)
    assert [t.name for t in kept[0].tools] == ["add"]
    assert catalog.filter_entries(lambda tool: tool.name == "greet") == [greet]


# --- The list in the system prompt ---


def test_the_list_shows_purposes_without_parameters() -> None:
    block = render_deferred_tools_block(DeferredToolCatalog([greet, MATH]))

    assert block == (
        "<deferred_tools>\n"
        "  <tool>\n"
        "    <name>greet</name>\n"
        "    <description>Say hello.</description>\n"
        "  </tool>\n"
        "  <group>\n"
        "    <name>math</name>\n"
        "    <description>Arithmetic on integers.</description>\n"
        "    <tools>add, multiply</tools>\n"
        "  </group>\n"
        "</deferred_tools>"
    )


def test_the_list_shortens_long_descriptions_and_escapes_markup() -> None:
    group = ToolGroup("big", "<b> " + "word " * 200, [AddTool()])

    block = render_deferred_tools_block(DeferredToolCatalog([group]))

    description = block.split("<description>")[1].split("</description>")[0]
    assert description.startswith("&lt;b&gt; word")
    assert description.endswith("word…")
    assert len(description) <= LISTED_DESCRIPTION_CHARS + len("&lt;b&gt;") - len("<b>")


# --- load_tools ---


@pytest.mark.asyncio
async def test_load_tools_reports_what_each_name_did() -> None:
    agent_ctx = _make_ctx(greet, MATH)
    agent_ctx.cw.add_messages(
        [
            FunctionToolOutputItem(
                call_id="c0", output="Loaded: greet.", loaded_tools=["greet"]
            )
        ]
    )

    result = await _load(_call_ctx(agent_ctx), "math", "greet", "subtract")

    assert result == (
        "Loaded: add, multiply. You can call them now. Already loaded: greet. "
        "Not on the <deferred_tools> list: subtract."
    )
    assert agent_ctx.take_pending_loads("c1") == ["add", "multiply"]


@pytest.mark.asyncio
async def test_load_tools_fails_when_no_name_is_on_the_list() -> None:
    agent_ctx = _make_ctx(greet, MATH)

    with pytest.raises(ValueError, match=r"subtract\. Pick from: greet, math"):
        await _load(_call_ctx(agent_ctx), "subtract")

    assert agent_ctx.take_pending_loads("c1") == []


# --- Loading from a tool of your own ---


def test_a_tool_can_load_what_the_model_needs_next() -> None:
    agent_ctx = _make_ctx(greet, MATH)
    call_ctx = _call_ctx(agent_ctx)

    assert call_ctx.load_tools(["math", "add"]) == ["add", "multiply"]
    assert not agent_ctx.is_loaded("add")

    loaded = agent_ctx.take_pending_loads("c1")
    agent_ctx.cw.add_messages(
        [FunctionToolOutputItem(call_id="c1", output="ok", loaded_tools=loaded)]
    )

    assert agent_ctx.is_loaded("add")
    assert not agent_ctx.is_loaded("greet")
    assert _call_ctx(agent_ctx, "c2").load_tools(["math"]) == []


def test_loading_needs_a_tool_call_and_known_names() -> None:
    agent_ctx = _make_ctx(greet)

    with pytest.raises(RuntimeError, match="from within a tool call"):
        agent_ctx.load_tools(["greet"])
    with pytest.raises(ValueError, match="Not deferred tools or groups: add"):
        _call_ctx(agent_ctx).load_tools(["greet", "add"])
    assert agent_ctx.take_pending_loads("c1") == []


def test_a_call_whose_result_is_recorded_can_no_longer_load() -> None:
    agent_ctx = _make_ctx(greet)
    call_ctx = _call_ctx(agent_ctx)
    agent_ctx.cw.add_messages(
        [FunctionToolOutputItem(call_id="c1", output="Runs in the background.")]
    )

    with pytest.raises(RuntimeError, match="runs in the background"):
        call_ctx.load_tools(["greet"])


# --- What a request carries ---


def test_a_loaded_tool_stays_deferred_while_the_view_shows_its_load() -> None:
    agent_ctx = _make_ctx(greet, MATH)
    agent_ctx.cw.add_messages(
        [FunctionToolOutputItem(call_id="c1", output="ok", loaded_tools=["add"])]
    )

    tools, deferred_tools = agent_ctx.split_tools(agent_ctx.transcript)
    assert list(tools) == []
    assert list(deferred_tools) == ["greet", "add", "multiply"]

    tools, deferred_tools = agent_ctx.split_tools([])
    assert list(tools) == ["add"]
    assert list(deferred_tools) == ["greet", "multiply"]
