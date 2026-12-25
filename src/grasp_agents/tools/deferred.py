"""
Deferred tools: tools the model knows by name and purpose, and loads when a
task needs them.

``LLMAgent(deferred_tools=[...])`` takes tools and :class:`ToolGroup` s. The
system prompt lists them (:func:`make_deferred_tools_section`) without their
parameters, and the agent gets :func:`load_tools` to load them by name. A tool
of your own can load them too, with
:meth:`~grasp_agents.agent.agent_context.AgentContext.load_tools`, and so can a
skill that names them in its frontmatter.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Annotated, Any
from xml.sax.saxutils import escape

from pydantic import Field

from grasp_agents.context.prompt_builder import SystemPromptSection

from .base import BaseTool
from .function_tool import function_tool

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from grasp_agents.agent.agent_context import AgentContext
    from grasp_agents.session_context import SessionContext

DEFERRED_TOOLS_SECTION_NAME = "deferred_tools"

# A deferred tool is listed with the first paragraph of its description, cut to
# this many characters.
LISTED_DESCRIPTION_CHARS = 300

DEFERRED_TOOLS_INSTRUCTIONS = """\
# Deferred tools

You have more tools than the ones you can call right now. The \
`<deferred_tools>` list below names the others and says what they are for; their \
parameters are left out until you load them.

- When a task needs one, call `load_tools` with its name first, or with a \
group's name to load the whole group. You can call the loaded tools from your \
next step on, for the rest of the conversation.
- Load everything the task needs in one call, and nothing it doesn't.
- Before you say that you can't do something, check whether a tool on the list \
does it."""

LOAD_TOOLS_DESCRIPTION = (
    "Load tools from the <deferred_tools> list, so that you can call them from "
    "your next step on. Pass the names of tools, or of groups to load all of "
    "their tools."
)


@dataclass(frozen=True)
class ToolGroup:
    """Deferred tools that are listed together and can be loaded by one name."""

    name: str
    description: str
    tools: Sequence[BaseTool[Any, Any, Any]]


type DeferredTool = BaseTool[Any, Any, Any] | ToolGroup
"""What ``LLMAgent(deferred_tools=...)`` takes: a tool, or a group of them."""


class DeferredToolCatalog:
    """The deferred tools of one agent, by the names that load them."""

    def __init__(self, entries: Sequence[DeferredTool] = ()) -> None:
        self.entries = tuple(entries)
        self.tools: list[BaseTool[Any, Any, Any]] = [
            tool
            for entry in self.entries
            for tool in (entry.tools if isinstance(entry, ToolGroup) else [entry])
        ]
        self._loads: dict[str, list[str]] = {t.name: [t.name] for t in self.tools}
        for entry in self.entries:
            if not isinstance(entry, ToolGroup):
                continue
            if entry.name in self._loads:
                raise ValueError(
                    f"The name of tool group {entry.name!r} is taken: groups and "
                    "deferred tools share one namespace."
                )
            self._loads[entry.name] = [t.name for t in entry.tools]

    def __contains__(self, name: str) -> bool:
        return name in self._loads

    @property
    def tool_names(self) -> list[str]:
        return [t.name for t in self.tools]

    @property
    def entry_names(self) -> list[str]:
        return [e.name for e in self.entries]

    def resolve(self, name: str) -> list[str]:
        """The names of the tools ``name`` loads: a group's tools, or itself."""
        return self._loads[name]

    def filter_entries(
        self, keep: Callable[[BaseTool[Any, Any, Any]], bool]
    ) -> list[DeferredTool]:
        """The entries narrowed to the tools to ``keep``, without empty groups."""
        kept: list[DeferredTool] = []
        for entry in self.entries:
            if isinstance(entry, ToolGroup):
                tools = [t for t in entry.tools if keep(t)]
                if tools:
                    kept.append(replace(entry, tools=tools))
            elif keep(entry):
                kept.append(entry)
        return kept

    def find_entry(self, tool_name: str) -> str:
        """The name of the group ``tool_name`` belongs to, or its own."""
        for entry in self.entries:
            if isinstance(entry, ToolGroup) and tool_name in self._loads[entry.name]:
                return entry.name
        return tool_name


def _summarize_description(description: str) -> str:
    text = " ".join(description.strip().split("\n\n", 1)[0].split())
    if len(text) <= LISTED_DESCRIPTION_CHARS:
        return text
    return text[: LISTED_DESCRIPTION_CHARS - 1].rstrip() + "…"


def render_deferred_tools_block(catalog: DeferredToolCatalog) -> str:
    """Render the ``<deferred_tools>`` list the system prompt shows."""
    lines = ["<deferred_tools>"]
    for entry in catalog.entries:
        is_group = isinstance(entry, ToolGroup)
        kind = "group" if is_group else "tool"
        purpose = escape(_summarize_description(entry.description))
        lines += [
            f"  <{kind}>",
            f"    <name>{escape(entry.name)}</name>",
            f"    <description>{purpose}</description>",
        ]
        if is_group:
            names = ", ".join(t.name for t in entry.tools)
            lines.append(f"    <tools>{escape(names)}</tools>")
        lines.append(f"  </{kind}>")
    lines.append("</deferred_tools>")
    return "\n".join(lines)


def make_deferred_tools_section() -> SystemPromptSection:
    """
    Build the section that lists an agent's deferred tools and tells the model
    how to load them. It lists all of them, loaded or not, so its text is
    constant and cache-stable.
    """

    def compute(
        *,
        ctx: SessionContext[Any] | None = None,
        exec_id: str | None = None,
        agent_ctx: AgentContext | None = None,
        **_: Any,
    ) -> str | None:
        del ctx, exec_id
        if agent_ctx is None or not agent_ctx.deferred_tools.entries:
            return None
        block = render_deferred_tools_block(agent_ctx.deferred_tools)
        return f"{DEFERRED_TOOLS_INSTRUCTIONS}\n\n{block}"

    return SystemPromptSection(name=DEFERRED_TOOLS_SECTION_NAME, compute=compute)


@function_tool(name="load_tools", description=LOAD_TOOLS_DESCRIPTION)
async def load_tools(  # ruff: ignore[unused-async]
    names: Annotated[
        list[str],
        Field(description="Names of tools or groups from the <deferred_tools> list."),
    ],
    *,
    agent_ctx: AgentContext,
) -> str:
    catalog = agent_ctx.deferred_tools
    unknown = [name for name in names if name not in catalog]
    known = [name for name in names if name in catalog]
    if not known:
        raise ValueError(
            f"Not on the <deferred_tools> list: {', '.join(unknown) or 'no name given'}"
            f". Pick from: {', '.join(catalog.entry_names)}."
        )
    loaded = agent_ctx.load_tools(known)
    already = [
        tool
        for tool in dict.fromkeys(t for name in known for t in catalog.resolve(name))
        if tool not in loaded
    ]
    notes = [
        f"Loaded: {', '.join(loaded)}. You can call them now." if loaded else "",
        f"Already loaded: {', '.join(already)}." if already else "",
        f"Not on the <deferred_tools> list: {', '.join(unknown)}." if unknown else "",
    ]
    return " ".join(note for note in notes if note)
