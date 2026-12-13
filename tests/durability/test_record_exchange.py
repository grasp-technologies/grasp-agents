"""
``LLMAgent.record_exchange``: a turn that took place outside the agent,
recorded as a completed, rollback-able step.
"""

from collections.abc import Sequence

import pytest

from grasp_agents.durability import InMemoryCheckpointStore
from grasp_agents.durability.checkpoints import AgentCheckpointLocation
from grasp_agents.types.items import InputItem, InputMessageItem, OutputMessageItem
from tests._helpers import _text_response
from tests.durability.test_sessions import _make_agent, load_agent_checkpoint

_KEY = "s1/agent/test_agent"


def _texts(items: Sequence[InputItem]) -> list[str]:
    return [
        item.text
        for item in items
        if isinstance(item, (InputMessageItem, OutputMessageItem))
    ]


class _HeadSaveFailsStore(InMemoryCheckpointStore):
    """Writes message logs but fails head saves once ``armed``."""

    armed = False

    async def save(self, key: str, data: bytes) -> None:
        if self.armed:
            raise OSError("Simulated I/O error on head save")
        await super().save(key, data)


@pytest.mark.asyncio
async def test_recorded_exchange_is_a_completed_step_the_next_run_sees() -> None:
    store = InMemoryCheckpointStore()
    agent, _ = _make_agent([_text_response("a0")], session_key="s1", store=store)
    await agent.run("q0", step=0)

    await agent.record_exchange("q1", "a1", step=1)

    head = await load_agent_checkpoint(store, _KEY)
    assert head is not None
    assert head.current.step == 1
    assert head.location is AgentCheckpointLocation.AFTER_FINAL_ANSWER
    assert head.output == "a1"
    assert _texts(head.messages) == ["q0", "a0", "q1", "a1"]

    # A cold instance resumes the session with the exchange in its history.
    cold, _ = _make_agent([_text_response("a2")], session_key="s1", store=store)
    result = await cold.run("q2", step=2)
    assert result.payloads[0] == "a2"
    assert _texts(cold.transcript.messages) == ["q0", "a0", "q1", "a1", "q2", "a2"]


@pytest.mark.asyncio
async def test_recording_the_head_step_again_is_a_no_op() -> None:
    store = InMemoryCheckpointStore()
    agent, _ = _make_agent([_text_response("a0")], session_key="s1", store=store)
    await agent.run("q0", step=0)
    await agent.record_exchange("q1", "a1", step=1)

    redelivered, _ = _make_agent([], session_key="s1", store=store)
    await redelivered.record_exchange("q1", "a1", step=1)

    head = await load_agent_checkpoint(store, _KEY)
    assert head is not None
    assert _texts(head.messages) == ["q0", "a0", "q1", "a1"]
    assert _texts(redelivered.transcript.messages) == ["q0", "a0", "q1", "a1"]


@pytest.mark.asyncio
async def test_rollback_works_across_a_recorded_exchange() -> None:
    store = InMemoryCheckpointStore()
    agent, _ = _make_agent(
        [_text_response("a0"), _text_response("a2")], session_key="s1", store=store
    )
    await agent.run("q0", step=0)
    await agent.record_exchange("q1", "a1", step=1)
    await agent.run("q2", step=2)
    assert agent.rollback_steps == [0, 1, 2]

    await agent.rollback_to_step(2)
    assert _texts(agent.transcript.messages) == ["q0", "a0", "q1", "a1"]

    await agent.rollback_to_step(1)
    assert _texts(agent.transcript.messages) == ["q0", "a0"]
    assert agent.rollback_steps == [0]


@pytest.mark.asyncio
async def test_failed_save_stores_no_partial_step() -> None:
    store = _HeadSaveFailsStore()
    agent, _ = _make_agent([_text_response("a0")], session_key="s1", store=store)
    await agent.run("q0", step=0)

    store.armed = True
    with pytest.raises(OSError, match="head save"):
        await agent.record_exchange("q1", "a1", step=1)
    store.armed = False

    cold, _ = _make_agent([], session_key="s1", store=store)
    await cold.record_exchange("q1", "a1", step=1)
    head = await load_agent_checkpoint(store, _KEY)
    assert head is not None
    assert _texts(head.messages) == ["q0", "a0", "q1", "a1"]
