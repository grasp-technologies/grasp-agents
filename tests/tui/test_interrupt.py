"""Headless test: Esc interrupts an in-flight interactive turn."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

pytest.importorskip("textual")

from grasp_agents.types.content import OutputMessageText
from grasp_agents.types.events import (
    Event,
    LLMStreamEvent,
    OutputMessageItemEvent,
    TurnInfo,
    TurnStartEvent,
)
from grasp_agents.types.items import OutputMessageItem
from grasp_agents.types.llm_events import OutputMessageTextPartTextDelta
from grasp_agents.ui.app import GraspAgentsApp, PromptArea, SelectableStatic


def _msg(text: str) -> OutputMessageItemEvent:
    return OutputMessageItemEvent(
        data=OutputMessageItem(
            content=[OutputMessageText(text=text)], status="completed"
        ),
        source="ops",
    )


async def _slow_agent(text: str):
    """Stream a line, then park forever — until the turn is interrupted."""
    yield TurnStartEvent(data=TurnInfo(turn=0), source="ops")
    yield _msg("working…")
    await asyncio.sleep(30)
    yield _msg("done")  # never reached: the run is cancelled while parked above


async def _wait(pilot, predicate, *, ticks: int = 30) -> None:
    for _ in range(ticks):
        await pilot.pause()
        if predicate():
            return


@pytest.mark.asyncio
async def test_escape_interrupts_running_turn() -> None:
    app = GraspAgentsApp(on_submit=_slow_agent, main_agent="ops")
    async with app.run_test() as pilot:
        await pilot.pause()
        app.query_one("#prompt", PromptArea).text = "go"
        await pilot.press("enter")
        await _wait(pilot, lambda: app._ga_running and "ops" in app._ga_panes)
        assert app._ga_running is True
        prompt = app.query_one("#prompt", PromptArea)
        assert prompt.disabled is True  # disabled while the turn runs

        await pilot.press("escape")
        await _wait(pilot, lambda: not app._ga_running)

        assert app._ga_running is False  # the turn was cancelled
        assert prompt.disabled is False  # ...and the prompt re-enabled
        # Static keeps its renderable in the name-mangled __content.
        notes = [
            str(getattr(w, "_Static__content", ""))
            for w in app._ga_panes["ops"].query(SelectableStatic)
        ]
        assert any("interrupt" in n.lower() for n in notes), notes


@pytest.mark.asyncio
async def test_escape_is_a_noop_when_idle() -> None:
    # No turn running: Esc must not raise or wedge the app.
    app = GraspAgentsApp(on_submit=_slow_agent, main_agent="ops")
    async with app.run_test() as pilot:
        await pilot.pause()
        assert app._ga_running is False
        await pilot.press("escape")
        await pilot.pause()
        assert app._ga_running is False
        assert app.query_one("#prompt", PromptArea).disabled is False


@pytest.mark.asyncio
async def test_escape_stops_background_stream_and_message_resumes_it() -> None:
    """
    Mailbox mode: Esc cancels the events stream (closing it, so the team's
    in-flight turns cancel); the next submission restarts a factory stream.
    """
    starts: list[int] = []
    closed: list[int] = []

    async def stream():
        starts.append(1)
        try:
            yield TurnStartEvent(data=TurnInfo(turn=0), source="lead")
            while True:  # parked until cancelled; nothing to signal  # ruff: ignore[async-busy-wait]
                await asyncio.sleep(0.02)
        finally:
            closed.append(1)

    async def on_post(text: str) -> None:
        pass

    app = GraspAgentsApp(events=stream, on_post=on_post, main_agent="lead")
    async with app.run_test() as pilot:
        await _wait(pilot, lambda: starts == [1] and "lead" in app._ga_panes)

        await pilot.press("escape")
        await _wait(pilot, lambda: closed == [1])
        assert closed == [1]  # stream closed -> the run it drives is cancelled
        assert starts == [1]  # not restarted on its own

        prompt = app.query_one("#prompt", PromptArea)
        assert prompt.disabled is False
        prompt.text = "resume please"
        await pilot.press("enter")
        await _wait(pilot, lambda: len(starts) == 2)
        assert len(starts) == 2  # a fresh stream serves the new message


@pytest.mark.asyncio
async def test_on_interrupt_stops_the_turn_and_keeps_the_stream() -> None:
    """
    Esc asks the host to stop the turn: the events stream goes on, and the text
    streamed before the stop is not continued by the next answer.
    """
    events: asyncio.Queue[Event[Any]] = asyncio.Queue()
    closed: list[int] = []
    stops: list[bool] = []

    async def stream():
        try:
            while True:
                yield await events.get()
        finally:
            closed.append(1)

    async def on_post(text: str) -> None:
        pass

    async def on_interrupt() -> bool:
        stops.append(not stops)
        return stops[-1]

    def delta(text: str) -> LLMStreamEvent:
        return LLMStreamEvent(
            data=OutputMessageTextPartTextDelta(
                content_index=0,
                delta=text,
                item_id="msg",
                logprobs=[],
                output_index=0,
                sequence_number=0,
            ),
            source="lead",
        )

    app = GraspAgentsApp(
        events=stream, on_post=on_post, on_interrupt=on_interrupt, main_agent="lead"
    )

    def shown() -> list[str]:
        return [
            str(getattr(w, "_Static__content", ""))
            for w in app._ga_panes["lead"].query(SelectableStatic)
        ]

    async with app.run_test() as pilot:
        events.put_nowait(TurnStartEvent(data=TurnInfo(turn=0), source="lead"))
        events.put_nowait(delta("half an ans"))
        await _wait(pilot, lambda: "lead" in app._ga_panes and "half an ans" in shown())

        await pilot.press("escape")
        await _wait(pilot, lambda: any("interrupted" in text for text in shown()))
        assert app._ga_status["lead"] == "idle"

        events.put_nowait(delta("a new answer"))
        await _wait(pilot, lambda: "a new answer" in shown())
        assert "half an ans" in shown()

        # Nothing is running: the host says so, and no note appears.
        await pilot.press("escape")
        await _wait(pilot, lambda: len(stops) == 2)
        await pilot.pause()
        assert sum("interrupted" in text for text in shown()) == 1
        assert closed == []
