# Deferred tools

An agent with many tools pays for all of their definitions on every request, and chooses worse among them. Deferred tools are the ones the model knows only by name and purpose: the system prompt lists them without their parameters, and the model loads the ones a task needs. This page covers how to defer tools, what loads them, what each provider receives, and how long a load lasts.

## Key types

| Name | Module | Role |
|---|---|---|
| `LLMAgent(deferred_tools=[...])` | `agent/llm_agent.py` | The agent's deferred tools: tools, and groups of them |
| `ToolGroup(name, description, tools)` | `tools/deferred.py` | Tools that are listed together and loaded by one name |
| `load_tools` | `tools/deferred.py` | The agent-facing tool that loads by name; attached automatically |
| `AgentContext.load_tools(names)` | `agent/agent_context.py` | Load tools from inside a tool of your own |
| `metadata.grasp.tools` | `SKILL.md` frontmatter | The tools a skill works with, loaded with the skill |
| `MCPClientSpec(client, defer=True)` | `mcp/spec.py` | Defer the tools of an MCP server |
| `FunctionToolOutputItem.loaded_tools` | `types/items.py` | The record of a load, on the result of the call that made it |
| `load_deferred_tools_via_provider` | `llm/cloud_llm.py` | Who loads: the provider's API, or the framework |

## Deferring tools

```python
from grasp_agents import LLMAgent
from grasp_agents.tools import ToolGroup

agent = LLMAgent[str, str, None](
    name="assistant",
    llm=llm,
    tools=[search],                      # always callable
    deferred_tools=[
        ToolGroup(
            name="calendar",
            description="Read and change the user's calendar.",
            tools=[list_events, create_event, move_event],
        ),
        convert_currency,                # a single tool needs no group
    ],
)
```

The agent gets a `deferred_tools` system-prompt section and the `load_tools(names)` tool. The section says how to load, and lists each entry with the first paragraph of its description, cut to 300 characters; a group also lists its tools' names. The list is the same whether a tool is loaded or not, so the system prompt stays cache-stable.

Group tools that are used together: the model then loads a workflow's tools in one call. A group's name and the deferred tools' names share one namespace, and a name in it may not belong to a regular tool. `agent.tools` holds every tool, the deferred ones included.

## What loads a tool

- **The model**, with `load_tools`. It can call the loaded tools from its next step on.
- **A skill.** `load_skill` loads the deferred tools and groups that the skill's frontmatter names under `metadata.grasp.tools` (see [Skills](skills.md)). A body that reaches the model without `load_skill` ends with a line that names the tools to load.
- **A tool of your own**, for a tool that knows what the model needs next:

  ```python
  @function_tool
  async def open_calendar(name: str, *, agent_ctx: AgentContext) -> str:
      """Open one of the user's calendars."""
      agent_ctx.load_tools(["calendar"])
      return f"{name} is open."
  ```

- **A call to a tool that is not loaded.** The model wrote its arguments without knowing the parameters, so the call does not run and reaches no before-tool hook. Its result loads the tool, with its group, and asks the model to call it again.

A sub-agent built with `AgentTool(inherit_tools=True)` inherits its parent's deferred tools as deferred ones, whether the parent loaded them or not.

## How long a load lasts

A load is recorded on the result of the tool call that made it, and nowhere else. The transcript log is therefore the only record of which tools are loaded:

- A resumed session keeps its loaded tools.
- A step rollback, or a transcript reset, undoes the loads it removes.
- Compaction folds results out of the model's view but not out of the log, so loaded tools stay callable. A tool whose load is no longer in the view is sent as a regular tool.

## What the provider receives

| LLM | A loaded tool is sent as |
|---|---|
| `OpenAIResponsesLLM` on OpenAI's API, Bedrock and Bedrock Mantle | an `additional_tools` input item after the result that loaded it |
| `AnthropicLLM` on Anthropic's API, Bedrock, Bedrock Mantle and Vertex | a `tool_reference` in that result. Every deferred tool is declared with `defer_loading` from the first request on, and the API keeps it from the model until it is loaded |
| any other LLM, platform or `api_provider` | one of the request's regular tools |

The first two leave the start of the request as it was, so the provider's prompt cache keeps serving it. Adding a tool to the request's tools changes its start: the request after each load is billed without the cache.

`load_deferred_tools_via_provider` on the LLM overrides the choice. Set it to `True` for an `api_provider` that supports the mechanism, and to `False` for a model that doesn't, such as Claude models older than 4.5. In a `FallbackLLM`, each member loads tools its own way.

Outside an agent, pass both maps to `LLM.generate_response(input, tools=..., deferred_tools=...)`. A tool counts as loaded when an item of `input` names it in `loaded_tools`.

## Contracts

1. The transcript log is the only record of which tools are loaded (`list_loaded_tools`, `AgentContext.is_loaded`).
2. A call to a deferred tool that is not loaded never runs (`AgentLoop._handle_run_tools`). The LLM layer returns such a call without validating its arguments (`LLM._validate_tool_calls`).
3. A load takes effect with the result of its call: a tool cannot load for another call, or outside one (`AgentContext.load_tools`).
4. The section lists the same entries for the agent's whole life (`make_deferred_tools_section`).

## Limitations

- A call that already runs in the background cannot load tools: its result is in the transcript. Load before the call's `auto_background_at` deadline.
- A tool cannot be unloaded, except by a rollback or a transcript reset.
- The deferred tools are fixed when the agent is constructed. A tool added to `agent.tools` later is a regular one.
- A `tool_choice` can name a deferred tool only once it is loaded.

## See also

- [Skills](skills.md), [Agent loop](agent-loop.md#tool-execution), [LLM layer](llm.md#prompt-caching), [MCP](mcp.md).
- Code: `tools/deferred.py`, `agent/agent_context.py`, `llm/llm.py`.
