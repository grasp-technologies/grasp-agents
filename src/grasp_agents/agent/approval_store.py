"""
Tool-call approval with a pending queue, scoped allowlists, and
async resolve.

Use this when approvals need to:

* be **scoped** (``once`` / ``session`` / ``always``) so repeat calls
  of the same tool skip re-prompting;
* be **asynchronous** — a UI, HTTP handler, or chat bot resolves
  pending requests later from different code paths;
* optionally **persist** the ``always`` allowlist across process
  restarts via a JSON file at ``persist_path``.

The agent task awaits an :class:`asyncio.Future`; external code
completes it by calling :meth:`ApprovalStore.resolve`. The requesting
task must stay alive between submit and resolve — if the process
dies, pending approvals are lost.

Usage::

    store = LocalApprovalStore(persist_path=Path(".approvals.json"))

    # Poll or surface ``store.list_pending(session_key)`` from your UI
    # and resolve each one via ``store.resolve(...)``.

    ctx = SessionContext(
        approval_store=store,
        session_key="user-42",
    )
    agent = LLMAgent(..., ctx=ctx)
    agent.add_before_tool_hook(
        build_store_approval(tool_names={"delete_file", "send_email"})
    )
    await agent.run(...)
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from .tool_decision import RejectToolContent, ToolCallDecision

if TYPE_CHECKING:
    from collections.abc import Callable, Container, Mapping, Sequence
    from pathlib import Path

    from grasp_agents.hooks import BeforeToolHook
    from grasp_agents.session_context import SessionContext
    from grasp_agents.types.items import FunctionToolCallItem


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


class ApprovalScope(StrEnum):
    """How long an allow decision is remembered."""

    ONCE = "once"
    """Allow just this invocation. Nothing is remembered."""

    SESSION = "session"
    """Allow future calls with the same ``approval_key`` in this
    session (keyed by ``session_key`` in the store)."""

    ALWAYS = "always"
    """Allow permanently. Written to the persistent allowlist and,
    if the store has ``persist_path`` set, to disk."""


@dataclass(frozen=True, slots=True)
class ApprovalAllow:
    """
    Let the tool run. ``scope`` controls whether future calls with
    the same ``approval_key`` skip the prompt.
    """

    scope: ApprovalScope = ApprovalScope.ONCE


@dataclass(frozen=True, slots=True)
class ApprovalDeny:
    """
    Block the tool. ``reason`` becomes the
    :class:`~grasp_agents.agent.tool_decision.RejectToolContent`
    content shown to the LLM.
    """

    reason: str = "User denied tool call"


ApprovalDecision = ApprovalAllow | ApprovalDeny


@dataclass(frozen=True, slots=True)
class PendingApproval:
    """
    A tool call waiting for a human (or policy) decision.

    ``approval_key`` is the stable identifier the store uses for
    allowlist matching. Default: the tool name. For finer control
    (per-args, per-path), pass ``approval_key_fn`` to
    :func:`build_store_approval`.
    """

    session_key: str
    call_id: str
    tool_name: str
    arguments: str
    approval_key: str


if TYPE_CHECKING:
    ApprovalKeyFn = Callable[[FunctionToolCallItem], str | None]


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


@runtime_checkable
class ApprovalStore(Protocol):
    """
    Contract for pending-approval storage and allowlist management.
    Implementations may back pending state and allowlists with memory,
    a file, a database, or a shared queue. :func:`build_store_approval`
    depends only on this protocol.
    """

    async def submit_pending(
        self, pending: PendingApproval
    ) -> asyncio.Future[ApprovalDecision]:
        """Register a pending request; return a future to await the decision."""
        ...

    async def resolve(
        self,
        session_key: str,
        call_id: str,
        decision: ApprovalDecision,
    ) -> bool:
        """
        Complete the pending future with ``decision``.

        Returns ``True`` if a pending request was found and resolved,
        ``False`` if the ``(session_key, call_id)`` pair had no pending
        request (e.g. already resolved, never submitted, or timed out).

        When ``decision`` is :class:`ApprovalAllow` with
        ``scope=SESSION`` or ``ALWAYS`` the store also records the
        pending's ``approval_key`` in the matching allowlist.
        """
        ...

    async def list_pending(self, session_key: str) -> list[PendingApproval]:
        """Snapshot of unresolved requests for ``session_key``."""
        ...

    async def is_pre_approved(self, approval_key: str, *, session_key: str) -> bool:
        """True if ``approval_key`` is in the session or persistent allowlist."""
        ...

    async def add_persistent(self, approval_key: str) -> None:
        """Unconditionally add ``approval_key`` to the persistent allowlist."""
        ...

    async def add_session(self, session_key: str, approval_key: str) -> None:
        """Unconditionally add ``approval_key`` to ``session_key``'s allowlist."""
        ...

    async def clear_session(self, session_key: str) -> None:
        """Drop session allowlist + any pending requests for ``session_key``."""
        ...


class LocalApprovalStore:
    """
    Default, single-process :class:`ApprovalStore`.

    The pending-request queue lives in memory — an :class:`asyncio.Future` per
    request, lost if the process dies (the awaiting task must stay alive). The
    *decision* allowlists, by contrast, persist to a local JSON file when
    ``persist_path`` is set: both ``always`` (global) and ``session`` (per
    ``session_key``) survive process restart and store reconstruction, so a
    session resumed in a new process keeps its earlier approvals.
    """

    def __init__(self, *, persist_path: Path | None = None) -> None:
        self._persist_path = persist_path
        self._lock = asyncio.Lock()
        self._pending: dict[str, dict[str, PendingApproval]] = {}
        self._futures: dict[tuple[str, str], asyncio.Future[ApprovalDecision]] = {}
        self._session_allowlist: dict[str, set[str]] = {}
        self._persistent_allowlist: set[str] = set()
        self._load_persistent()

    # --- Persistence (best-effort) ---

    def _load_persistent(self) -> None:
        """
        Populate the ``always`` and ``session`` allowlists from ``persist_path``.

        Silently ignores malformed files — the allowlists are a user
        preference cache, not load-bearing state.
        """
        if self._persist_path is None or not self._persist_path.is_file():
            return
        try:
            raw = json.loads(self._persist_path.read_text())
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(raw, dict):
            return
        keys: Any = raw.get("always_approved")  # type: ignore[misc]
        if isinstance(keys, list):
            self._persistent_allowlist = {str(k) for k in keys}  # type: ignore[misc]
        sessions: Any = raw.get("sessions")  # type: ignore[misc]
        if isinstance(sessions, dict):
            self._session_allowlist = {
                str(key): {str(k) for k in vals}  # type: ignore[misc]
                for key, vals in sessions.items()  # type: ignore[misc]
                if isinstance(vals, list)
            }

    def _save_persistent(self) -> None:
        if self._persist_path is None:
            return
        self._persist_path.parent.mkdir(parents=True, exist_ok=True)
        self._persist_path.write_text(
            json.dumps(
                {
                    "always_approved": sorted(self._persistent_allowlist),
                    "sessions": {
                        key: sorted(keys)
                        for key, keys in sorted(self._session_allowlist.items())
                    },
                },
                indent=2,
            )
        )

    # --- ApprovalStore methods ---

    async def submit_pending(
        self, pending: PendingApproval
    ) -> asyncio.Future[ApprovalDecision]:
        loop = asyncio.get_running_loop()
        async with self._lock:
            self._pending.setdefault(pending.session_key, {})[pending.call_id] = pending
            fut: asyncio.Future[ApprovalDecision] = loop.create_future()
            self._futures[pending.session_key, pending.call_id] = fut
        return fut

    async def resolve(
        self,
        session_key: str,
        call_id: str,
        decision: ApprovalDecision,
    ) -> bool:
        async with self._lock:
            fut = self._futures.pop((session_key, call_id), None)
            pending = self._pending.get(session_key, {}).pop(call_id, None)
            if not self._pending.get(session_key):
                self._pending.pop(session_key, None)
            if isinstance(decision, ApprovalAllow) and pending is not None:
                if decision.scope is ApprovalScope.SESSION:
                    self._session_allowlist.setdefault(session_key, set()).add(
                        pending.approval_key
                    )
                    self._save_persistent()
                elif decision.scope is ApprovalScope.ALWAYS:
                    self._persistent_allowlist.add(pending.approval_key)
                    self._save_persistent()
        if fut is None:
            return False
        if not fut.done():
            fut.set_result(decision)
        return True

    async def list_pending(self, session_key: str) -> list[PendingApproval]:
        async with self._lock:
            return list(self._pending.get(session_key, {}).values())

    async def is_pre_approved(self, approval_key: str, *, session_key: str) -> bool:
        async with self._lock:
            if approval_key in self._persistent_allowlist:
                return True
            return approval_key in self._session_allowlist.get(session_key, set())

    async def add_persistent(self, approval_key: str) -> None:
        async with self._lock:
            self._persistent_allowlist.add(approval_key)
            self._save_persistent()

    async def add_session(self, session_key: str, approval_key: str) -> None:
        async with self._lock:
            self._session_allowlist.setdefault(session_key, set()).add(approval_key)
            self._save_persistent()

    async def clear_session(self, session_key: str) -> None:
        async with self._lock:
            self._session_allowlist.pop(session_key, None)
            pending_map = self._pending.pop(session_key, {})
            for call_id in pending_map:
                fut = self._futures.pop((session_key, call_id), None)
                if fut is not None and not fut.done():
                    fut.cancel()
            self._save_persistent()


# Deprecated alias: the store persists its allowlists to a local file, so the
# old "in-memory" name was misleading. Kept for backwards compatibility.
InMemoryApprovalStore = LocalApprovalStore


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_store_approval(
    *,
    tool_names: Container[str] | None = None,
    approval_key_fn: ApprovalKeyFn | None = None,
    timeout: float | None = None,
) -> BeforeToolHook[Any]:
    """
    Build a :class:`BeforeToolHook` that consults the
    :class:`ApprovalStore` on the active
    :class:`~grasp_agents.session_context.SessionContext`.

    Set ``ctx.approval_store`` to enable the gate; if it is ``None``
    the hook is a no-op and all calls run. ``ctx.session_key`` scopes
    the ``session`` allowlist so different users don't share each
    other's decisions.

    Each matched call goes through the approval flow:
    pre-approval check (skip if the key is already allowed), submit a
    :class:`PendingApproval`, await the resulting future. All requests
    in a batch are submitted up front so a UI can present them
    together; awaits are sequential.

    ``tool_names`` restricts gating to named tools (all when ``None``).
    ``approval_key_fn`` controls the allowlist key (defaults to the
    tool name; use ``lambda c: f"{c.name}:{c.arguments}"`` for
    per-arguments matching). A call it returns ``None`` for runs
    without approval. ``timeout`` (seconds, per-call) denies
    the call automatically if no decision arrives; ``None`` waits
    forever.
    """
    key_fn: ApprovalKeyFn = approval_key_fn or (lambda call: call.name)

    async def hook(
        *,
        tool_calls: Sequence[FunctionToolCallItem],
        ctx: SessionContext[Any],
        exec_id: str,  # ruff: ignore[unused-function-argument] — BeforeToolHook protocol signature
    ) -> Mapping[str, ToolCallDecision] | None:
        store = ctx.approval_store
        if store is None:
            return None
        session_key = ctx.session_key

        decisions: dict[str, ToolCallDecision] = {}
        pending_futures: list[
            tuple[FunctionToolCallItem, asyncio.Future[ApprovalDecision]]
        ] = []

        for call in tool_calls:
            if tool_names is not None and call.name not in tool_names:
                continue
            approval_key = key_fn(call)
            if approval_key is None:
                continue
            if await store.is_pre_approved(approval_key, session_key=session_key):
                continue
            pending = PendingApproval(
                session_key=session_key,
                call_id=call.call_id,
                tool_name=call.name,
                arguments=call.arguments,
                approval_key=approval_key,
            )
            fut = await store.submit_pending(pending)
            pending_futures.append((call, fut))

        for call, fut in pending_futures:
            try:
                if timeout is not None:
                    decision = await asyncio.wait_for(fut, timeout=timeout)
                else:
                    decision = await fut
            except TimeoutError:
                # Clear the store's pending entry — nothing will consume a
                # late decision, and a late ``resolve()`` should report
                # ``False`` rather than silently succeeding without effect.
                await store.resolve(
                    session_key,
                    call.call_id,
                    ApprovalDeny(reason=f"Approval timed out after {timeout}s."),
                )
                decisions[call.call_id] = RejectToolContent(
                    content=(f"Approval for '{call.name}' timed out after {timeout}s.")
                )
                continue
            except asyncio.CancelledError:
                # The run was cancelled while parked at the approval gate —
                # propagate the cancellation; converting it into a denial
                # would keep the cancelled run going. Clear the batch's
                # remaining entries first: their waiters are gone (a no-op
                # for entries already resolved).
                for late_call, _ in pending_futures:
                    await store.resolve(
                        session_key,
                        late_call.call_id,
                        ApprovalDeny(reason="Run cancelled."),
                    )
                raise
            if isinstance(decision, ApprovalDeny):
                decisions[call.call_id] = RejectToolContent(content=decision.reason)
            # ApprovalAllow → AllowTool default → no entry needed

        return decisions or None

    return hook
