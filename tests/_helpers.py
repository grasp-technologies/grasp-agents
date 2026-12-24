"""
Shared, importable test utilities: a queue-driven mock ``LLM``, ``Response``
builders, and simple ``BaseTool`` subclasses.

Pytest *fixtures* (``tools``, ``parallel_tools``, API keys) live in
``conftest.py``; this module holds the plain building blocks that tests
import explicitly. The leading-underscore builder names match the originals so
call sites are unchanged when a local copy is replaced by an import.
"""

from __future__ import annotations

import asyncio
import ctypes
import functools
import http.server
import json
import os
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
import tempfile
import time
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

import pytest
from pydantic import BaseModel, Field

from grasp_agents.agent.agent_context import AgentContext
from grasp_agents.agent.agent_loop import AgentLoop
from grasp_agents.agent.llm_agent import LLMAgent
from grasp_agents.file_backend.local import LocalFileBackend
from grasp_agents.llm.llm import LLM
from grasp_agents.sandbox import build_srt_settings, srt_argv
from grasp_agents.sandbox.environment import ExecutionEnvironment, SnapshotCapable
from grasp_agents.sandbox.policy import SandboxPolicy
from grasp_agents.session_context import SessionContext
from grasp_agents.tools.base import BaseTool
from grasp_agents.types.content import OutputMessageText
from grasp_agents.types.items import (
    FunctionToolCallItem,
    InputItem,
    OutputMessageItem,
)
from grasp_agents.types.llm_events import (
    LlmEvent,
    OutputItemAdded,
    OutputItemDone,
    ResponseCompleted,
    ResponseCreated,
)
from grasp_agents.types.response import (
    InputTokensDetails,
    OutputTokensDetails,
    Response,
    ResponseUsage,
)


def _make_usage() -> ResponseUsage:
    return ResponseUsage(
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
        input_tokens_details=InputTokensDetails(cached_tokens=0),
        output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
    )


def _text_response(text: str) -> Response:
    return Response(
        model="mock",
        output=[
            OutputMessageItem(
                content=[OutputMessageText(text=text)],
                status="completed",
            )
        ],
        usage=_make_usage(),
    )


def _tool_call_response(name: str, arguments: str, call_id: str) -> Response:
    return Response(
        model="mock",
        output=[
            FunctionToolCallItem(call_id=call_id, name=name, arguments=arguments),
        ],
        usage=_make_usage(),
    )


@dataclass(frozen=True)
class MockLLM(LLM):
    """LLM stub that pops queued ``Response`` objects and counts calls."""

    model_name: str = "mock"
    responses_queue: list[Response] = field(default_factory=list)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_call_count", 0)

    @property
    def call_count(self) -> int:
        return self._call_count  # type: ignore[attr-defined]

    async def _generate_response_once(
        self,
        input: Sequence[Any],
        *,
        tools: Mapping[str, BaseTool[BaseModel, Any, Any]] | None = None,
        output_schema: Any | None = None,
        tool_choice: Any | None = None,
        **extra_llm_settings: Any,
    ) -> Response:
        count = self._call_count  # type: ignore[attr-defined]
        object.__setattr__(self, "_call_count", count + 1)
        assert self.responses_queue, "MockLLM: no more responses"
        return self.responses_queue.pop(0)

    async def _generate_response_stream_once(
        self,
        input: Sequence[Any],
        *,
        tools: Mapping[str, BaseTool[BaseModel, Any, Any]] | None = None,
        output_schema: Any | None = None,
        tool_choice: Any | None = None,
        **extra_llm_settings: Any,
    ) -> AsyncIterator[LlmEvent]:
        response = await self._generate_response_once(
            input,
            tools=tools,
            output_schema=output_schema,
            tool_choice=tool_choice,
            **extra_llm_settings,
        )
        seq = 1
        yield ResponseCreated(response=response, sequence_number=seq)  # type: ignore[arg-type]
        for idx, item in enumerate(response.output):
            seq += 1
            yield OutputItemAdded(item=item, output_index=idx, sequence_number=seq)
            seq += 1
            yield OutputItemDone(item=item, output_index=idx, sequence_number=seq)
        seq += 1
        yield ResponseCompleted(response=response, sequence_number=seq)  # type: ignore[arg-type]


# --- Simple tools (back the ``tools`` / ``parallel_tools`` fixtures) ---


class AddInput(BaseModel):
    a: int = Field(description="First integer")
    b: int = Field(description="Second integer")


class AddTool(BaseTool[AddInput, int, Any]):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            name="add",
            description="Add two integers and return their sum.",
            **kwargs,
        )

    async def _run(
        self,
        inp: AddInput,
        *,
        ctx: Any = None,
        exec_id: str | None = None,
        progress_callback: Any = None,
        path: Any = None,
        agent_ctx: Any = None,
    ) -> int:
        return inp.a + inp.b


class MultiplyInput(BaseModel):
    a: int = Field(description="First integer")
    b: int = Field(description="Second integer")


class MultiplyTool(BaseTool[MultiplyInput, int, Any]):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            name="multiply",
            description="Multiply two integers and return their product.",
            **kwargs,
        )

    async def _run(
        self,
        inp: MultiplyInput,
        *,
        ctx: Any = None,
        exec_id: str | None = None,
        progress_callback: Any = None,
        path: Any = None,
        agent_ctx: Any = None,
    ) -> int:
        return inp.a * inp.b


# --- Fake environments (SessionContext.environment stand-ins) ---


class FakeSnapshotEnv(ExecutionEnvironment, SnapshotCapable):
    """SnapshotCapable environment over a local backend, recording calls."""

    def __init__(self, root: Path) -> None:
        self._policy = SandboxPolicy(allowed_roots=(root,))
        self._backend = LocalFileBackend(allowed_roots=[root])
        self.snapshots: list[str] = []
        self.restored: list[str] = []

    @property
    def policy(self) -> SandboxPolicy:
        return self._policy

    @property
    def file_backend(self) -> LocalFileBackend:
        return self._backend

    @property
    def exec_backend(self) -> None:
        return None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def snapshot(self) -> str:
        ref = f"snap-{len(self.snapshots) + 1}"
        self.snapshots.append(ref)
        return ref

    async def restore(self, ref: str) -> None:
        self.restored.append(ref)


@dataclass(frozen=True)
class FailFirstLLM(MockLLM):
    """Raises on the first generation, then serves the queue."""

    failures: list[str] = field(default_factory=lambda: ["boom"])

    async def _generate_response_once(self, *args: Any, **kwargs: Any) -> Any:
        if self.failures:
            raise RuntimeError(self.failures.pop())
        return await super()._generate_response_once(*args, **kwargs)


# --- Confinement for tests that execute code ---


def process_is_sandboxed() -> bool:
    """Whether the OS already confines this process (macOS ``sandbox_check``)."""
    if sys.platform != "darwin":
        return False
    sandbox_check = ctypes.CDLL("/usr/lib/libSystem.B.dylib").sandbox_check
    sandbox_check.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    sandbox_check.restype = ctypes.c_int
    return sandbox_check(os.getpid(), None, 0) == 1


@functools.cache
def srt_can_run() -> bool:
    """
    Whether ``srt`` can apply its confinement and run a command here — false
    inside another sandbox, where its Seatbelt/bwrap layer cannot nest.
    """
    srt = shutil.which("srt")
    if srt is None:
        return False
    with tempfile.TemporaryDirectory() as d:
        settings = build_srt_settings(SandboxPolicy(allowed_roots=(Path(d),)))
        settings_file = Path(d) / "s.json"
        settings_file.write_text(json.dumps(settings))
        argv = list(srt_argv(srt, str(settings_file), "true"))
        try:
            proc = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
                argv, capture_output=True, timeout=30, check=False
            )
        except Exception:
            return False
        return proc.returncode == 0


def exec_confinement() -> Literal["none", "srt"]:
    """
    How a test confines code it executes but does not fully control (model-
    written, a demo notebook's): ``"none"`` when this process is already
    sandboxed — the outer sandbox contains it, and ``srt`` cannot nest there —
    else ``"srt"``. Skips the test when neither applies, so that code never
    runs unconfined.
    """
    if process_is_sandboxed():
        return "none"
    if srt_can_run():
        return "srt"
    pytest.skip("executes code: needs an outer sandbox or a working srt")


def confine_notebook(cells: Iterable[Any]) -> None:
    """
    Run a demo notebook's ``confinement="srt"`` environments under
    :func:`exec_confinement` instead. Fails when no cell confines with ``srt``,
    so a notebook that stops confining its code is noticed.
    """
    confinement = exec_confinement()
    confined = [
        cell
        for cell in cells
        if cell.cell_type == "code" and 'confinement="srt"' in cell.source
    ]
    assert confined, 'the notebook has no confinement="srt" environment'
    for cell in confined:
        cell.source = cell.source.replace(
            'confinement="srt"', f'confinement="{confinement}"'
        )


# --- AgentContext construction (tool tests need agent-scope state, no loop) ---


def _make_agent_ctx(
    *,
    agent_name: str = "test",
    tools: Mapping[str, BaseTool[Any, Any, Any]] | None = None,
    messages: Sequence[InputItem] | None = None,
    **create_kwargs: Any,
) -> AgentContext:
    """
    A fresh ``AgentContext`` for a stub model (capabilities resolve by name),
    its transcript seeded with ``messages``.
    """
    agent_ctx = AgentContext.create(
        model_name="mock",
        tools=dict(tools or {}),
        agent_name=agent_name,
        **create_kwargs,
    )
    if messages:
        agent_ctx.cw.add_messages(messages)
    return agent_ctx


# --- AgentLoop construction (loop tests drive the loop directly) ---


def _make_agent_loop(
    *,
    agent_name: str,
    llm: LLM,
    ctx: SessionContext[None],
    messages: Sequence[InputItem] | None = None,
    tools: Sequence[BaseTool[Any, Any, Any]] | None = None,
    path: list[str] | None = None,
    max_background: int = 16,
    **loop_kwargs: Any,
) -> AgentLoop[None]:
    """
    An ``AgentLoop`` over a fresh ``AgentContext`` built from flat parts, its
    transcript seeded with ``messages`` (read it back as ``loop.cw.transcript``).
    """
    agent_ctx = AgentContext.create(
        model_name=llm.model_name,
        capabilities=llm.capabilities,
        tools={t.name: t for t in (tools or [])},
        agent_name=agent_name,
        path=path,
        max_background=max_background,
    )
    if messages:
        agent_ctx.cw.add_messages(messages)
    return AgentLoop[None](
        llm=llm,
        agent_ctx=agent_ctx,
        ctx=ctx,
        path=path,
        **loop_kwargs,
    )


# --- Team-test building blocks (AgentTeam / MemberHost harnesses) ---


def _agent(
    name: str,
    responses: list[Response],
    *,
    ctx: SessionContext[None] | None = None,
) -> LLMAgent[Any, Any, None]:
    """A bare team member: a MockLLM agent serving ``responses`` in order."""
    return LLMAgent[Any, Any, None](
        name=name, llm=MockLLM(responses_queue=responses), ctx=ctx
    )


def _send(to: str, message: str, call_id: str) -> Response:
    """A MockLLM turn that calls the team's ``SendMessage`` tool."""
    return _tool_call_response(
        "SendMessage", f'{{"to": "{to}", "message": "{message}"}}', call_id
    )


async def _until(pred: Callable[[], bool]) -> None:
    """Poll ``pred`` until true, bounded to ~3s so a test can't hang."""
    for _ in range(300):
        if pred():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not met within timeout")


async def max_loop_gap[T](awaitable: Awaitable[T]) -> tuple[T, float]:
    """
    Await ``awaitable`` while a ticker runs every 10ms; return its result and
    the longest gap between ticks, i.e. how long the event loop was blocked.
    """
    gaps: list[float] = []

    async def tick() -> None:
        last = time.monotonic()
        while True:
            await asyncio.sleep(0.01)
            now = time.monotonic()
            gaps.append(now - last)
            last = now

    ticker = asyncio.create_task(tick())
    await asyncio.sleep(0.02)
    try:
        result = await awaitable
        # Let the ticker record a gap the awaitable caused before it returned.
        await asyncio.sleep(0.02)
    finally:
        ticker.cancel()
    return result, max(gaps)


class TraceCollector(http.server.BaseHTTPRequestHandler):
    received: ClassVar[list[str]] = []
    received_bodies: ClassVar[list[bytes]] = []

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers.get("content-length") or 0))
        self.received.append(self.path)
        self.received_bodies.append(body)
        self.send_response(200)
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        return
