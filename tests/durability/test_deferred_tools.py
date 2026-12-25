"""
Loaded tools follow the message log: a resumed session keeps them, and a rollback
or a transcript reset undoes a load.
"""

import pytest

from grasp_agents.agent.llm_agent import LLMAgent
from grasp_agents.durability import InMemoryCheckpointStore
from grasp_agents.session_context import SessionContext
from grasp_agents.types.response import Response
from tests._helpers import AddTool, MockLLM, _text_response, _tool_call_response


def _make_agent(
    store: InMemoryCheckpointStore, *responses: Response
) -> LLMAgent[str, str, None]:
    return LLMAgent[str, str, None](
        name="calc",
        ctx=SessionContext(checkpoint_store=store, session_key="s1"),
        llm=MockLLM(responses_queue=list(responses)),
        deferred_tools=[AddTool()],
    )


LOAD = _tool_call_response("load_tools", '{"names": ["add"]}', "c1")
ADD = _tool_call_response("add", '{"a": 2, "b": 3}', "c2")


@pytest.mark.asyncio
async def test_a_resumed_session_can_still_call_the_loaded_tools() -> None:
    store = InMemoryCheckpointStore()
    await _make_agent(store, LOAD, _text_response("ready")).run("get ready")

    resumed = _make_agent(store, ADD, _text_response("5"))
    out = await resumed.run("2 + 3?")

    assert out.payloads[0] == "5"
    assert "5" in [getattr(m, "text", None) for m in resumed.transcript]
    assert resumed.agent_ctx.is_loaded("add")


@pytest.mark.asyncio
async def test_a_rollback_undoes_the_loads_after_its_step() -> None:
    store = InMemoryCheckpointStore()
    agent = _make_agent(store, _text_response("hi"), LOAD, _text_response("ready"))
    await agent.run("hello", step=0)
    await agent.run("get ready", step=1)
    assert agent.agent_ctx.is_loaded("add")

    await agent.rollback_to_step(1)

    assert not agent.agent_ctx.is_loaded("add")


@pytest.mark.asyncio
async def test_a_transcript_reset_unloads_the_tools() -> None:
    agent = _make_agent(InMemoryCheckpointStore(), LOAD, _text_response("ready"))
    await agent.run("get ready")

    agent.reset_transcript()

    assert not agent.agent_ctx.is_loaded("add")
