"""An output parser may be async: the agent awaits it before emitting the output."""

import asyncio

import pytest
from pydantic import BaseModel

from grasp_agents import LLMAgent, SessionContext
from grasp_agents.durability import InMemoryCheckpointStore
from grasp_agents.types.response import Response
from tests._helpers import MockLLM, _text_response


class _Doc(BaseModel):
    title: str
    body: str


async def _load_doc(title: str) -> _Doc:
    await asyncio.sleep(0)
    return _Doc(title=title, body=f"body of {title}")


async def _parse(
    final_answer: str, *, in_args: str | None = None, exec_id: str
) -> _Doc:
    del in_args, exec_id
    return await _load_doc(final_answer)


class _DocAgent(LLMAgent[str, _Doc, None]):
    async def parse_output_impl(
        self, final_answer: str, *, in_args: str | None = None, exec_id: str
    ) -> _Doc:
        return await _parse(final_answer, in_args=in_args, exec_id=exec_id)


def _agent(
    responses: list[Response], ctx: SessionContext[None] | None = None
) -> LLMAgent[str, _Doc, None]:
    agent = LLMAgent[str, _Doc, None](
        name="loader", ctx=ctx, llm=MockLLM(responses_queue=responses)
    )
    agent.add_output_parser(_parse)
    return agent


@pytest.mark.asyncio
async def test_registered_async_parser_is_awaited() -> None:
    out = await _agent([_text_response("intro")]).run("which doc?")

    assert out.payloads == [_Doc(title="intro", body="body of intro")]


@pytest.mark.asyncio
async def test_async_parse_output_impl_override_is_awaited() -> None:
    agent = _DocAgent(
        name="loader", llm=MockLLM(responses_queue=[_text_response("intro")])
    )

    out = await agent.run("which doc?")

    assert out.payloads == [_Doc(title="intro", body="body of intro")]


@pytest.mark.asyncio
async def test_replayed_answer_of_a_completed_step_goes_through_async_parser() -> None:
    store = InMemoryCheckpointStore()

    def ctx() -> SessionContext[None]:
        return SessionContext[None](session_key="s1", checkpoint_store=store)

    await _agent([_text_response("intro")], ctx()).run("which doc?", step=0)
    # A cold instance redelivered the completed step replays its cached answer.
    out = await _agent([], ctx()).run("which doc?", step=0)

    assert out.payloads == [_Doc(title="intro", body="body of intro")]
