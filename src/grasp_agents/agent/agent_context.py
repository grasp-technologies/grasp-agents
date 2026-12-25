"""
Per-agent, session-scoped state, passed explicitly to tools.

Where :class:`~grasp_agents.session_context.SessionContext` is the session-scoped
DI container shared by every processor in a session, :class:`AgentContext` is the
*agent*-scoped counterpart: one per agent, living until ``agent.aclose()`` and
carrying the mutable state a single agent's tools operate against — the
file-edit ledger, the persistent shell session, the background-task manager, the
context-window manager (which owns the agent's transcript log), and the agent's
sibling tools (the transcript and tools are read by sub-agent tools as their
*parent's*).

Each tool call receives it (as ``agent_ctx``) as a per-call copy
(:meth:`AgentContext.for_tool_call`) sharing the same state, so tools stay
stateless: a single tool instance can be shared across agents without the state
of one clobbering another.

``bg_tasks`` and ``inbox`` are the agent's two *side channels* — separate queues
whose messages are written into the transcript between turns (task notes through
:meth:`AgentContext.deliver_task_notes`), sharing one mirrored lifecycle: a
monotonic per-item seq (task ``launch_seq`` / mail consumption ``seq``) whose
high-waters are checkpointed and ``seed_*``-ed back on resume; record flips and
mailbox acks deferred until the absorbing turn is checkpointed (``flush_flips`` /
``flush_acks``); and rollback keyed on ``seq >`` the boundary's high-water —
tasks launched past it are *cancelled*, task notes truncated by the cut are
*redelivered*, consumed mail is *voided* (senders notified, never re-delivered).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from logging import getLogger
from typing import TYPE_CHECKING, Any

from grasp_agents.durability.checkpoints import AgentContextState
from grasp_agents.tools.deferred import DeferredToolCatalog
from grasp_agents.types.items import (
    FunctionToolCallItem,
    FunctionToolOutputItem,
    list_loaded_tools,
)

from .context_window import ContextWindowManager
from .deferred_effects import DeferredEffect, DeferredEffects

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from grasp_agents.inbox import AgentInbox
    from grasp_agents.llm.model_info import ModelCapabilities
    from grasp_agents.session_context import SessionContext
    from grasp_agents.skills.types import SkillFilter
    from grasp_agents.tools.base import BaseTool
    from grasp_agents.tools.bash_common import ShellState
    from grasp_agents.tools.bash_session import BashSessionHolder
    from grasp_agents.tools.file_edit.session_state import FileEditSessionState
    from grasp_agents.tools.notebook_exec import KernelHolder
    from grasp_agents.types.items import InputItem, InputMessageItem

    from .background_tasks import BackgroundTaskManager, TaskNote
    from .llm_agent_transcript import LLMAgentTranscript

logger = getLogger(__name__)


@dataclass
class AgentContext:
    """The agent-scope state one :class:`AgentLoop` exposes to its tools."""

    # Owns the transcript log and the model-facing view derived from it (summary
    # folds, token budget, compaction); every transcript write goes through it.
    cw: ContextWindowManager

    tools: dict[str, BaseTool[Any, Any, Any]]

    file_edit_state: FileEditSessionState

    bg_tasks: BackgroundTaskManager[Any]

    session_holder: BashSessionHolder

    # Fresh-``Bash`` cwd carried across calls (``cd`` sticks between turns).
    shell_state: ShellState

    # Persistent Jupyter kernel for ``RunCell`` (the notebook's kernel) — one per
    # loop, like the shell.
    nb_kernel_holder: KernelHolder

    # Separate persistent kernel for ``RunPython`` — its own Python session, not
    # shared with the notebook kernel. ``None`` (the default) → each call opens a
    # throwaway kernel; ``AgentLoop`` wires a persistent one per loop.
    ipy_kernel_holder: KernelHolder | None = None

    # The agent's peer-message inbox — the sibling delivery substrate to
    # ``bg_tasks`` (a separate queue, never merged). ``None`` (the default) keeps
    # the agent non-resident: ordinary single-answer runs. A multi-agent host
    # attaches one to make the agent run resident — its loop then consumes peer
    # messages from this inbox between turns and runs until cancelled.
    inbox: AgentInbox | None = None

    # Names of the tools the owning agent was *explicitly* given (its ``tools=``
    # arg), as opposed to framework-auto-attached capability tools (skills /
    # memory / MCP / final-answer). A sub-agent (``AgentTool``) inherits only
    # these — capability tools come from the child's own feature flags.
    explicit_tool_names: frozenset[str] = frozenset()

    # The tools among ``tools`` that the model has to load before it can call them.
    deferred_tools: DeferredToolCatalog = field(default_factory=DeferredToolCatalog)

    # Per-agent view over the session-shared skill catalog (``ctx.skills``). The
    # skills prompt section and the ``load_skill`` / ``list_skills`` tools read it
    # so this agent sees only its allowed skills. ``None`` = the full catalog.
    skill_filter: SkillFilter | None = None

    # The owning agent's name. ``BaseTool.run_stream`` stamps it as the
    # ``destination`` on a tool's stream events, so a UI routes their (possibly
    # backgrounded / bubbled) output to the right agent's pane.
    agent_name: str = ""

    # The tool call this context copy was handed to (see :meth:`for_tool_call`);
    # ``None`` outside a tool invocation. Scopes :meth:`defer_effect`.
    _tool_call_id: str | None = None

    # Tool effects deferred to the next checkpoint (:meth:`defer_effect`), shared
    # by every per-call copy.
    effects: DeferredEffects = field(default_factory=DeferredEffects)

    # Deferred tools loaded by calls whose result is not in the transcript yet,
    # by call id (:meth:`load_tools`), shared by every per-call copy.
    _pending_loads: dict[str, list[str]] = field(default_factory=dict[str, list[str]])

    @property
    def transcript(self) -> LLMAgentTranscript:
        """The agent's transcript log, read-only; writes go through :attr:`cw`."""
        return self.cw.transcript

    @property
    def tool_call_id(self) -> str | None:
        """The tool call this context was handed to; ``None`` outside one."""
        return self._tool_call_id

    def for_tool_call(self, call_id: str) -> AgentContext:
        """
        This context bound to one tool call — the same shared state with
        the call's id set. The loop and the task manager hand each tool
        invocation one, so a deferred effect knows the call it belongs to.
        """
        return replace(self, _tool_call_id=call_id)

    def defer_effect(self, effect: Callable[[], Awaitable[None]]) -> None:
        """
        Run ``effect`` inside the next checkpoint instead of now.

        For a tool whose result the model sees at once but whose durable side
        effect — a business row, an artifact — must exist exactly when the
        transcript records the call: the effect runs in the checkpoint that
        persists the tool result, inside the store's
        :meth:`~grasp_agents.durability.CheckpointStore.transaction`. When the
        store is transactional and the effect writes through that same
        transaction, the two commit atomically; otherwise the effect is
        at-least-once (a crash before the checkpoint lands replays its round).
        Either way an interrupted commit leaves the effect pending to run again
        at the next checkpoint, so effects must tolerate running twice. A failed
        run prunes its in-flight tool round and drops that round's pending
        effects with it; a rollback drops those of the tasks it cancels. An
        effect deferred outside a tool call is never dropped. The effect must be
        self-contained (a closure over what it writes); a failure aborts the
        checkpoint, and the effect stays pending until it succeeds or is
        discarded (:meth:`DeferredEffects.discard`).
        """
        self.effects.add(DeferredEffect(call_id=self._tool_call_id, run=effect))

    def load_tools(self, names: Sequence[str]) -> list[str]:
        """
        Load deferred tools for the model: it can call them from its next step
        on. ``names`` are deferred tools or groups of them.

        For a tool that knows what the model needs next, e.g. one that opens a
        document and loads the tools to work on it. Returns the names of the tools
        that were not loaded yet. The load is recorded on the result of the tool
        call this context was handed to, so it lasts as long as that result stays
        in the transcript log: it survives compaction and a resume, and a rollback
        or a transcript reset undoes it. Raises outside a tool call, for a name
        that is not deferred, and once the call runs in the background, where its
        result is already recorded.
        """
        call_id = self._tool_call_id
        if call_id is None:
            raise RuntimeError("Deferred tools are loaded from within a tool call.")
        if any(
            isinstance(m, FunctionToolOutputItem) and m.call_id == call_id
            for m in self.transcript
        ):
            raise RuntimeError(
                "A call that runs in the background can no longer load tools."
            )
        unknown = [name for name in names if name not in self.deferred_tools]
        if unknown:
            raise ValueError(f"Not deferred tools or groups: {', '.join(unknown)}")
        loaded = list_loaded_tools(self.transcript)
        added = [
            tool
            for tool in dict.fromkeys(
                tool for name in names for tool in self.deferred_tools.resolve(name)
            )
            if tool not in loaded
        ]
        if added:
            self._pending_loads.setdefault(call_id, []).extend(added)
        return added

    def take_pending_loads(self, call_id: str) -> list[str]:
        """The deferred tools the call loaded, handed over to be put on its result."""
        return self._pending_loads.pop(call_id, [])

    def is_loaded(self, tool_name: str) -> bool:
        """Whether the model can call the tool: a regular one, or a loaded one."""
        return tool_name not in self.deferred_tools.tool_names or tool_name in (
            list_loaded_tools(self.transcript)
        )

    def split_tools(
        self, view: Sequence[InputItem]
    ) -> tuple[dict[str, BaseTool[Any, Any, Any]], dict[str, BaseTool[Any, Any, Any]]]:
        """
        The ``tools`` and ``deferred_tools`` of a model request on ``view``.

        A loaded tool stays among the deferred ones for as long as ``view`` holds
        the result that loaded it, which keeps the provider's prompt cache valid.
        Once compaction folds that result away, it is a regular tool.
        """
        folded_away = set(list_loaded_tools(self.transcript)) - set(
            list_loaded_tools(view)
        )
        deferred = set(self.deferred_tools.tool_names) - folded_away
        return (
            {name: tool for name, tool in self.tools.items() if name not in deferred},
            {name: tool for name, tool in self.tools.items() if name in deferred},
        )

    def drop_orphaned_effects(self) -> None:
        """
        Drop pending effects whose tool call is no longer in the transcript —
        a pruned round, a cancelled task's launch, a reset conversation.
        """
        self.effects.retain(
            {m.call_id for m in self.transcript if isinstance(m, FunctionToolCallItem)}
        )

    @classmethod
    def create(
        cls,
        *,
        model_name: str,
        tools: dict[str, BaseTool[Any, Any, Any]],
        capabilities: ModelCapabilities | None = None,
        bg_tasks: BackgroundTaskManager[Any] | None = None,
        agent_name: str = "",
        file_edit_state: FileEditSessionState | None = None,
        ipy_exec_context_id: str | None = None,
        nb_exec_context_id: str | None = None,
        path: list[str] | None = None,
        max_background: int = 16,
        explicit_tool_names: frozenset[str] = frozenset(),
        deferred_tools: DeferredToolCatalog | None = None,
        skill_filter: SkillFilter | None = None,
    ) -> AgentContext:
        """
        Build an ``AgentContext`` with fresh agent-scope state.

        Creates the context-window manager for ``model_name`` (``capabilities``
        sizes its budget — pass the LLM's own so a composed model budgets
        conservatively; omitted, they are looked up by name), the session holders (the
        Bash session, the ``RunCell`` and ``RunPython`` kernels, the shell
        cwd), the background-task manager (unless one is supplied — ``path`` /
        ``max_background`` configure the built-in one), and an empty file-edit
        ledger — so callers pass only the agent-specific pieces (model, tool
        map) instead of hand-building each part. The tool-module imports are
        local to keep them off the agent core's import path.

        Pass ``ipy_exec_context_id`` / ``nb_exec_context_id`` when resuming a
        session to re-attach the ``RunPython`` / ``RunCell`` kernel to its
        persisted code-execution context (E2B) instead of starting fresh —
        read them from the holders' ``context_id`` before the sandbox was
        paused/snapshotted. See :class:`KernelHolder`.
        """
        from grasp_agents.tools.bash_common import (  # ruff: ignore[import-outside-top-level]
            ShellState,
        )
        from grasp_agents.tools.bash_session import (  # ruff: ignore[import-outside-top-level]
            BashSessionHolder,
        )
        from grasp_agents.tools.file_edit.session_state import (  # ruff: ignore[import-outside-top-level]
            FileEditSessionState as _FileEditSessionState,
        )
        from grasp_agents.tools.notebook_exec import (  # ruff: ignore[import-outside-top-level]
            KernelHolder,
        )

        from .background_tasks import (  # ruff: ignore[import-outside-top-level]
            BackgroundTaskManager as _BackgroundTaskManager,
        )

        cw = ContextWindowManager(model_name=model_name, capabilities=capabilities)

        if bg_tasks is None:
            bg_tasks = _BackgroundTaskManager[Any](
                tools=tools,
                path=path,
                max_background=max_background,
            )

        return cls(
            cw=cw,
            tools=tools,
            file_edit_state=file_edit_state or _FileEditSessionState(),
            bg_tasks=bg_tasks,
            agent_name=agent_name,
            explicit_tool_names=explicit_tool_names,
            deferred_tools=deferred_tools or DeferredToolCatalog(),
            session_holder=BashSessionHolder(),
            nb_kernel_holder=KernelHolder(context_id=nb_exec_context_id),
            ipy_kernel_holder=KernelHolder(context_id=ipy_exec_context_id),
            shell_state=ShellState(),
            skill_filter=skill_filter,
        )

    def snapshot(self) -> AgentContextState:
        """Capture the transcript-paired agent-context state."""
        read_file_state, dotfile_overrides = self.file_edit_state.export_state()
        return AgentContextState(
            read_file_state=read_file_state,
            dotfile_overrides=dotfile_overrides,
            shell_cwd=self.shell_state.cwd,
            deferred_delivered=self.bg_tasks.export_deferred_delivered(),
            deferred_cancelled=self.bg_tasks.export_deferred_cancelled(),
            task_launch_seq=self.bg_tasks.last_launch_seq,
            mail_consumption_seq=(
                self.inbox.last_consumption_seq if self.inbox is not None else 0
            ),
            ipy_exec_context_id=(
                self.ipy_kernel_holder.context_id if self.ipy_kernel_holder else None
            ),
            nb_exec_context_id=self.nb_kernel_holder.context_id,
        )

    def restore(
        self,
        state: AgentContextState,
        *,
        rebind_kernels: bool = False,
    ) -> None:
        """
        Reapply a :meth:`snapshot` snapshot. Call it only after the caller's
        transcript surgery (settle prune / rewind truncation / cold reload):
        the live transcript decides which deferred flips survive. In-memory
        tasks launched past the restored watermark are cancelled — their
        launching calls are no longer in the history the model sees.

        Live-flip keep-rules: a not-yet-flushed DELIVERED flip survives iff
        its note is still within the kept transcript
        (``note_transcript_pos <= len(transcript)``) — dropping a kept note's
        flip re-injects a duplicate on resume; keeping a cut note's buries
        the outcome as DELIVERED. CANCELLED flips ALL survive: a cancellation
        is a physical fact no boundary falsifies — and the snapshot's flips
        stop a killed task's resurrection when the monotone
        ``task_launch_seq`` defeats the resume orphan guard.

        ``rebind_kernels`` (step rollback paired with a restored filesystem
        snapshot) re-attaches the kernels' execution contexts inside the
        restored sandbox, and forgets the ones ``state`` has none for, so the
        next call opens a fresh kernel there; a failed-run settle leaves the
        live kernels alone.
        """
        self.file_edit_state.import_state(
            state.read_file_state, state.dotfile_overrides
        )

        self.shell_state.cwd = state.shell_cwd

        kept = len(self.cw.transcript)
        live_flips = {
            key: flip
            for key, flip in self.bg_tasks.export_deferred_delivered().items()
            if flip.get("note_transcript_pos", 0) <= kept
        }
        self.bg_tasks.restore_deferred_delivered(
            {**state.deferred_delivered, **live_flips}
        )
        self.bg_tasks.restore_deferred_cancelled(
            {
                **state.deferred_cancelled,
                **self.bg_tasks.export_deferred_cancelled(),
            }
        )
        self.bg_tasks.seed_launch_seq(state.task_launch_seq)

        # After the restore_deferred_* imports: cancelling defers CANCELLED
        # record updates, which the imports must not clobber.
        self.bg_tasks.cancel_launched_after(state.task_launch_seq)

        # Like the flips: the live transcript decides which effects survive.
        self.drop_orphaned_effects()

        # Leases are NOT dropped here: a settle keeps the absorbed-but-unacked
        # message in the transcript, and its lease is what stops the loop from
        # re-taking (duplicating) it. The callers that discard the message's
        # turn — cold reload and :meth:`rewind` — drop leases themselves.
        if self.inbox is not None:
            self.inbox.seed_consumption_seq(state.mail_consumption_seq)

        if rebind_kernels:
            if self.ipy_kernel_holder is not None:
                self.ipy_kernel_holder.rebind(state.ipy_exec_context_id)
            self.nb_kernel_holder.rebind(state.nb_exec_context_id)

    def deliver_task_notes(self, notes: Sequence[TaskNote]) -> None:
        """
        Write background-task notes into the transcript, in order, and report
        each note's position back to the task manager so the durable record
        flip it unlocks is stamped with where the note sits. The single point
        where the task side channel enters the conversation log.
        """
        for note in notes:
            note_pos = self.cw.add_messages([note.message])
            self.bg_tasks.record_delivery(note, note_pos=note_pos)

    async def rewind(
        self,
        state: AgentContextState,
        *,
        message_count: int,
        committed_mail_seq: int,
        ctx: SessionContext[Any],
        rebind_kernels: bool = False,
    ) -> list[InputMessageItem]:
        """
        The in-memory half of a step rollback: cut the transcript to
        ``message_count`` (repairing the folds / token anchor keyed to it),
        reapply ``state`` (:meth:`restore`), then reconcile the two side
        channels' durable halves — where :meth:`restore` is a pure in-memory
        reset, the channels also have effects the reset cannot express. A
        delivered task note that sat past the cut while its launching call
        survived just lost the only live copy of its outcome: re-inject it at
        the rewind point (returned for the caller to surface as resume
        notifications). Mail consumed past the boundary was absorbed by turns
        the truncation dropped: void it.

        ``committed_mail_seq`` is the pre-rollback *persisted* consumption
        high-water — the head's, captured before the boundary becomes the new
        head — bounding the seq range of mail to void.

        Runs only at quiescence (no live run); the persisted-head / filesystem
        crash protocol around it is the caller's.
        """
        self.cw.truncate_transcript(message_count)

        # Exported before the restore replaces it: a drained-but-unflushed
        # note's deferred flip is the only trace that the note (now truncated)
        # was delivered — ``redeliver_after`` overlays it onto the records.
        deferred_flips = self.bg_tasks.export_deferred_delivered()

        self.restore(state, rebind_kernels=rebind_kernels)

        notes = await self.bg_tasks.redeliver_after(
            message_count=message_count,
            task_launch_seq=state.task_launch_seq,
            ctx=ctx,
            pre_restore_deferred_delivered=deferred_flips,
        )
        self.deliver_task_notes(notes)

        # The mailbox half: mail consumed past the boundary is VOIDED, never
        # re-delivered — a rollback rewrites history, so the human supplies
        # new input while dropped peers get a resend note (never-consumed
        # messages stay pending). Leased (un-acked) takes are acked-and-
        # voided; leases are in-memory, so a crash mid-rollback degrades to
        # crash semantics — the re-driven rollback finds the messages still
        # pending and re-delivers instead of voiding.
        mailbox_hw = state.mail_consumption_seq
        leased = self.inbox.drop_leases() if self.inbox is not None else []
        if committed_mail_seq > mailbox_hw or leased:
            from grasp_agents.mailbox import (  # ruff: ignore[import-outside-top-level]
                void_mail_after,
            )

            transport = ctx.transport
            # Seed the counter: a cold rollback's fresh transport starts at
            # zero, and later takes must not re-mint seqs held by voided
            # records (max-only, so a live transport is unaffected).
            transport.seed_consumption_seq(self.agent_name, committed_mail_seq)
            await void_mail_after(transport, self.agent_name, mailbox_hw, leased=leased)

        return [note.message for note in notes]

    async def close(self, *, ctx: SessionContext[Any] | None = None) -> None:
        """
        Release everything this agent-scope context owns: cancel background
        tasks, close the process holders (shell + both kernels), and cascade
        teardown to tools that wrap sub-processors.

        Session teardown — reached via ``LLMAgent.aclose()``, never at run end
        (this state is session-scoped and survives run boundaries). ``ctx`` is
        the session context; it lets :meth:`BackgroundTaskManager.cancel_all`
        persist CANCELLED task records (the tool cascade needs no ctx — each
        wrapped processor closes with its own). Steps run in order —
        background tasks first, since one may be mid-command holding a
        session/kernel lock that would otherwise stall the holder closes for
        the full command timeout — and each is isolated so one failure can't
        leak the rest.
        """
        try:
            await self.bg_tasks.cancel_all(ctx=ctx)
        finally:
            try:
                await self._close_holders()
            finally:
                await self._close_tools()

    async def _close_holders(self) -> None:
        holders: tuple[BashSessionHolder | KernelHolder | None, ...] = (
            self.session_holder,
            self.nb_kernel_holder,
            self.ipy_kernel_holder,
        )
        for holder in holders:
            if holder is None:
                continue
            try:
                await holder.close()
            except Exception:
                logger.warning(
                    "Failed to close a session/kernel holder during "
                    "agent-context cleanup",
                    exc_info=True,
                )

    async def _close_tools(self) -> None:
        # Cascade teardown to tools that wrap sub-processors (AgentTool /
        # ProcessorTool close their template's session); plain tools no-op.
        for tool in self.tools.values():
            try:
                await tool.aclose()
            except Exception:
                logger.warning(
                    "Failed to close tool %r during agent-context cleanup",
                    tool.name,
                    exc_info=True,
                )
