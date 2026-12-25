from datetime import UTC, datetime
from enum import Enum, StrEnum
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from grasp_agents.durability.context_serialization import ContextKind
from grasp_agents.types.events import ProcPacketOutEvent, RunPacketOutEvent, StopReason
from grasp_agents.types.folds import FoldSpec
from grasp_agents.types.items import InputItem
from grasp_agents.types.packet import Packet
from grasp_agents.types.response import ResponseUsage

CURRENT_SCHEMA_VERSION: int = 19
"""
Version of the persisted checkpoint / task-record schema.

Bump when the shape of any ``ProcessorCheckpoint`` subclass or ``TaskRecord``
changes in a way that older code could not load. Add an entry to
``SCHEMA_VERSION_SUMMARIES`` describing what changed.
"""

MIN_SUPPORTED_SCHEMA_VERSION: int = 13
"""
Oldest persisted schema version this code can still load.

Records below this floor are rejected rather than partially loaded.
"""

SCHEMA_VERSION_SUMMARIES: dict[int, str] = {
    1: "Initial versioned schema for processor checkpoints and task records.",
    2: (
        "AgentCheckpoint gained the read-before-write ledger "
        "(read_file_state + dotfile_overrides) and fs_snapshot_ref. "
        "v1 records load fine (fields default); v1 code must not resume "
        "v2 sessions — it would silently skip the filesystem restore."
    ),
    3: (
        "AgentCheckpoint gained code_context_id (the RunPython kernel's code "
        "context, captured with fs_snapshot_ref so resume re-attaches the live "
        "kernel). v2 records load fine (field defaults None); v2 code resuming "
        "a v3 session would silently skip the re-attach (resume with a fresh "
        "kernel — variables lost)."
    ),
    4: (
        "TaskRecord gained output_path (the agent-readable .grasp/tasks log file "
        "holding a backgrounded task's full output) and started_at (so a restart "
        "can point the agent at the partial output + report how long it ran). v3 "
        "records load fine (fields default None)."
    ),
    5: (
        "AgentCheckpoint uses an append-only message log: the head blob stores only "
        "message_count (commit watermark) and session metadata; the transcript lives "
        "in a sibling JSONL file. Single-blob agent checkpoints from earlier versions "
        "are NOT loadable."
    ),
    6: (
        "AgentCheckpoint.exec_context_id holds a code-execution context for arbitrary "
        "in-memory sandbox state (E2B). v5 records load fine "
        "(field defaults None); v5 code resuming a v6 "
        "session loses the re-attach and resumes with a fresh kernel."
    ),
    7: (
        "AgentCheckpoint gained log_version: full-history rewrites of the "
        "message log go to a fresh version file so a crash mid-rewrite "
        "cannot pair the old head with a rewritten log. v6 records load fine "
        "(version defaults 0 = the unsuffixed log); v6 code resuming a v7 "
        "session that has rewritten (version >= 1) would read a stale or "
        "missing log."
    ),
    8: (
        "AgentCheckpoint has ipy_exec_context_id (the RunPython kernel's execution "
        "context) and nb_exec_context_id (the RunCell notebook kernel's), both "
        "captured with fs_snapshot_ref. v7 records load fine (both fields default "
        "None); v7 code resuming a v8 session skips kernel re-attaches and falls "
        "back to fresh kernels (the .ipynb stays the notebook's recoverable artifact)."
    ),
    9: (
        "Step rollback. AgentCheckpoint splits the position into ``current`` (the "
        "live StepWatermark — commit watermark + read-before-write ledger and "
        "kernel-context ids in a nested AgentContextState) and ``step_watermarks`` "
        "(a per-step list of rollback points, each the start of a delivery step). "
        "Drives LLMAgent.rollback_to_step. This is the new minimum supported "
        "version — v5-v8 flat-head records are rejected by the schema-version floor."
    ),
    10: (
        "AgentCheckpoint gained ``folds``: summarized spans of the message log "
        "(context compaction) carried in the head so a lossy summary survives "
        "resume without re-running the LLM. Additive — v9 records load fine "
        "(folds defaults empty); v9 code resuming a v10 session ignores the folds "
        "and re-derives the view from the full log."
    ),
    11: (
        "Agent-team durability + record cleanup (folded — none of v11's pieces "
        "shipped separately). Three changes over v10: (a) AgentCheckpointLocation "
        "gained AFTER_RESIDENT_TURN, a resident agent's per-message turn boundary "
        "(its analog of AFTER_FINAL_ANSWER, written only by resident runs); "
        "(b) PersistedRecord carries one audit pair ``created_at`` + ``updated_at`` "
        "(updated_at bumped on each status change), replacing the never-read "
        "``saved_at`` and the duplicated ``TaskRecord.started_at`` (== created_at) / "
        "``MessageRecord.created_at``; (c) MessageRecord nests the message directly "
        "(``message: TeamMessage``) instead of an opaque ``body: str`` plus "
        "redundant top-level ``message_id``/``sender``/``recipient``. v10 records "
        "load fine (new fields default, dropped ones ignored) EXCEPT an in-flight "
        "v10 mailbox inbox record (``body`` string) won't load under v11 — drain a "
        "mailbox before upgrading; acked ``processed/`` records are unaffected "
        "(dedup probes existence, not content)."
    ),
    12: (
        "Session-scoped state moved out of per-processor checkpoints into one "
        "SessionCheckpoint per session_key (kind ``session``): the serialized "
        "``SessionContext.state`` (``context_kind``/``context_data``), the shared "
        "filesystem's ``fs_snapshot_ref``, and ``session_metadata``. "
        "AgentCheckpoint dropped ``context_kind``/``context_data`` (per-step "
        "watermark refs remain for rollback); ProcessorCheckpoint dropped "
        "``session_metadata``. v9-v11 records load fine (dropped fields "
        "ignored), but their persisted ``ctx.state`` and cold-resume filesystem "
        "restore are NOT migrated — a session saved with "
        "``serialize_state=True`` or ``fs_snapshot_policy`` under v11 code resumes "
        "under v12 with caller-built state and the live filesystem."
    ),
    13: (
        "Message items dropped the ``*_parts`` mirror fields: parts live directly "
        "in the OpenResponses-named fields (``content``/``output``/``summary``), "
        "which the message log now persists. Older logs stored ONLY the mirror "
        "fields, so v13 code would load their messages as empty — hence the "
        "supported floor is also raised to v13. Not migrated: resave sessions."
    ),
    14: (
        "Side-channel rewind ordering. TaskRecord gained ``launch_seq`` (a "
        "monotonic per-agent launch counter) and TeamMessage gained ``seq`` (a "
        "per-recipient consumption ordinal, stamped when a resident absorbs "
        "the message and persisted via the acked mailbox record); "
        "AgentContextState carries their high-water values ``task_launch_seq`` / "
        "``mail_consumption_seq``. A settle / step rollback cancels tasks launched "
        "after the restored boundary; a step rollback also voids mailbox "
        "records consumed after it (senders are notified); resume dead-letters task "
        "records above the restored head's high-water (their launching call "
        "was never persisted). MessageRecord.status became its own "
        "MessageStatus (pending/delivered/voided; was TaskStatus, whose "
        "'pending' value is now 'running'). "
        "AgentCheckpointLocation.AFTER_MAX_TURNS was "
        "renamed to AFTER_FORCED_FINAL_ANSWER (it is also written on run "
        "timeout, not just turn exhaustion) and AFTER_RESIDENT_TURN to "
        "AFTER_RESIDENT_ANSWER (written once per message answered, not per "
        "turn). Otherwise additive — v13 records load fine (fields default "
        "0 = not guarded) EXCEPT a head parked at a renamed location (rerun "
        "or resave the session); v13 code resuming a v14 session skips the "
        "new guards."
    ),
    15: (
        "AgentCheckpoint gained ``stop_reason`` — how the run that saved this "
        "head ended (final_answer, max_turns, or timeout); None on mid-run, "
        "resident, and rollback heads. "
        "AgentCheckpointLocation.AFTER_FORCED_FINAL_ANSWER was collapsed into "
        "AFTER_FINAL_ANSWER: location now names only the loop save-point, and "
        "forced-ness moved to stop_reason. "
        "TaskRecord.delivered_msg_count was renamed to "
        "note_transcript_pos (the completion note's 1-based transcript position), "
        "and AgentContextState.deferred_killed to "
        "deferred_cancelled. v14 records load fine (stop_reason defaults "
        "None; a v14 DELIVERED task record loses its rewind horizon, so a "
        "rollback no longer re-injects its note; a v14 head's unflushed "
        "deferred flips are dropped) EXCEPT a head parked at "
        "after_forced_final_answer (rerun or resave the session)."
    ),
    16: (
        "TaskRecord.output_path was renamed to log_path: it is the task's "
        "streamed-output log, distinct from the .result file a large result is "
        "spilled to. v13-v15 records load fine (the old name is still read)."
    ),
    17: (
        "FoldSpec gained ``pinned`` (log indices of messages kept verbatim before "
        "the summary: user messages, and launch notes of background tasks still "
        "running), and a newer fold covering an older one supersedes it. "
        "AgentCheckpoint.usage now holds the latest response's usage, which "
        "anchors a resumed agent's context size. v13-v16 records load fine: their "
        "folds pin nothing and still apply, and their usage is empty."
    ),
    18: (
        "Reasoning, message and tool-call items gained ``platform``, the cloud "
        "platform that served a signed payload, beside its "
        "``native_provider_name``. Reasoning is replayed only to the same vendor "
        "on the same platform. v13-v17 records load fine: their items read as "
        "served by the vendor's own API."
    ),
    19: (
        "Tool results gained ``loaded_tools``, the deferred tools a call loaded: "
        "they stay callable for as long as the result is in the message log. "
        "v13-v18 records load fine: their results loaded nothing."
    ),
}
"""
One-line summary per schema version. The current version MUST have an entry.
Kept alongside ``CURRENT_SCHEMA_VERSION`` so that a mismatch on load can tell
the operator what they are missing.
"""


class CheckpointKind(StrEnum):
    """Key segment identifying the kind of record persisted at this key."""

    AGENT = "agent"
    WORKFLOW = "workflow"
    PARALLEL = "parallel"
    RUNNER = "runner"
    TEAM = "team"
    TASK = "task"
    SESSION = "session"
    MAILBOX = "mailbox"


class CheckpointSchemaError(Exception):
    """Raised when a persisted record uses a newer schema version than known."""


class AgentCheckpointLocation(Enum):
    """How a checkpoint head came to be — its loop save-point, or a rollback."""

    AFTER_INPUT = "after_input"

    AFTER_TOOL_RESULT = "after_tool_result"

    # The run ended with an answer — the model's own stop, or one
    # force-generated at budget/deadline exhaustion; the head's
    # ``stop_reason`` records which.
    AFTER_FINAL_ANSWER = "after_final_answer"

    # A resident agent's answer to one inbox message (its tool-loop turns in
    # between checkpoint as AFTER_TOOL_RESULT): the per-message analog of
    # AFTER_FINAL_ANSWER for an agent that never ends its run. Persists the
    # reply, releases the consumed inbox message, and (like AFTER_FINAL_ANSWER)
    # drives an fs-snapshot so a restored transcript and filesystem stay in
    # step.
    AFTER_RESIDENT_ANSWER = "after_resident_answer"

    # Not a loop save-point: the pre-rollback head re-marked by
    # rollback_to_step before its first durable side effect (``current.step``
    # carries the target). A resume finding this completes the rollback —
    # the filesystem/mailbox may already be rewound under the old transcript.
    # Committing the ROLLED_BACK head overwrites (atomically clears) it.
    ROLLING_BACK = "rolling_back"

    # Not a loop save-point: a synthetic head written by rollback_to_step,
    # parked at the start of the rolled-back-to step.
    ROLLED_BACK = "rolled_back"


class AgentContextState(BaseModel):
    """
    Serializable snapshot of the agent-context state paired with a transcript.

    Captured by :meth:`AgentContext.snapshot` and reapplied by
    :meth:`AgentContext.restore` — the agent-context analogue of an
    environment's snapshot/restore. Failed-run rollback reapplies the
    transactional subset (read-before-write ledger, shell cwd, deferred
    background-task flips); a step rollback also re-attaches the live kernels
    (``rebind_kernels=True``) when it is paired with a restored filesystem
    snapshot. Carried inside a :class:`StepWatermark` so a rollback restores
    all of it in one move.
    """

    model_config = ConfigDict(frozen=True)

    read_file_state: dict[str, float] = Field(default_factory=dict[str, float])
    dotfile_overrides: list[str] = Field(default_factory=list[str])
    shell_cwd: str | None = None

    # Deferred DELIVERED flips for task results the transcript holds but no
    # checkpoint has persisted yet (each value is a ``TaskDeliveredFlip``).
    deferred_delivered: dict[str, dict[str, Any]] = Field(
        default_factory=dict[str, dict[str, Any]]
    )

    # Deferred CANCELLED flips for tasks cancelled by a rewind, persisted so a
    # crash before their flush cannot resurrect the cancelled tasks on resume:
    # the same head that raises ``task_launch_seq`` past a cancelled launch
    # (which defeats the resume orphan guard) also carries the cancellation
    # itself. Each value is a ``TaskCancelledFlip``.
    deferred_cancelled: dict[str, dict[str, Any]] = Field(
        default_factory=dict[str, dict[str, Any]]
    )

    # High-water background-task launch seq at this boundary: every task
    # launched by then has ``launch_seq <= task_launch_seq``. A rewind to this
    # boundary cancels tasks above it (their launching calls left the
    # transcript); resume dead-letters task records above it.
    task_launch_seq: int = 0

    # High-water inbox consumption seq at this boundary: every message absorbed
    # by then has ``seq <= mail_consumption_seq``. A step rollback to this
    # boundary voids acked mailbox records above it (their turns left the
    # transcript) — never re-delivered; senders are notified instead.
    mail_consumption_seq: int = 0

    ipy_exec_context_id: str | None = None
    nb_exec_context_id: str | None = None


class StepWatermark(BaseModel):
    """
    A restorable session position — the coordinates needed to rewind here.

    The transcript length to truncate to (``message_count``), the loop turn,
    the delivery step, the provider cache key, the filesystem snapshot to
    restore, and the agent-context state to reapply. :class:`AgentCheckpoint`
    holds one of these as its current position and a list of them as the
    per-step rollback points. See :meth:`LLMAgent.rollback_to_step`.
    """

    message_count: int = 0
    # The message-log file ``message_count`` indexes. Meaningful only on a
    # head's ``current`` — stamped by the checkpoint serializers, never by
    # callers (rollback boundaries leave it defaulted).
    log_version: int = 0

    turn: int = 0
    step: int | None = None

    prompt_cache_key: str | None = None

    # Filesystem ref (restored via the environment's SnapshotCapable seam); the
    # rest of the session-resource state rides in ``agent_ctx_state``.
    fs_snapshot_ref: str | None = None

    agent_ctx_state: AgentContextState = Field(default_factory=AgentContextState)


class PersistedRecord(BaseModel):
    """Common base for any record persisted in the checkpoint store."""

    schema_version: int = Field(default=CURRENT_SCHEMA_VERSION)
    session_key: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def _check_schema_version(self) -> Self:
        if self.schema_version > CURRENT_SCHEMA_VERSION:
            known = ", ".join(
                f"{v}: {s}" for v, s in sorted(SCHEMA_VERSION_SUMMARIES.items())
            )
            raise CheckpointSchemaError(
                f"Persisted record schema version {self.schema_version} is "
                f"newer than this process understands "
                f"(current={CURRENT_SCHEMA_VERSION}). Known versions:\n{known}."
            )
        if self.schema_version < MIN_SUPPORTED_SCHEMA_VERSION:
            raise CheckpointSchemaError(
                f"Persisted record schema version {self.schema_version} is "
                f"older than the oldest this process can load "
                f"(minimum={MIN_SUPPORTED_SCHEMA_VERSION}): "
                f"{SCHEMA_VERSION_SUMMARIES[MIN_SUPPORTED_SCHEMA_VERSION]}"
            )
        return self


class SessionCheckpoint(PersistedRecord):
    """
    The session-scoped half of a persisted session — state shared by every
    processor bound to one :class:`~grasp_agents.session_context.SessionContext`.

    Exactly one per ``session_key`` (kind ``session``, no processor path):
    the optionally serialized ``SessionContext.state`` and the latest filesystem
    snapshot of the shared ``ctx.environment``. Owned by ``SessionContext``
    (``save_checkpoint`` / ``load_checkpoint``) — never by an individual
    processor, whose checkpoints carry only their own working state.
    """

    context_kind: ContextKind | None = None
    context_data: Any | None = None

    # The shared filesystem as of the last session save: the snapshot taken
    # at that checkpoint boundary, or ``None`` when none was taken there —
    # a cold resume then keeps the live filesystem rather than rewinding to
    # a ref that no longer describes the transcript.
    fs_snapshot_ref: str | None = None

    # Operator-facing session labels (``SessionContext.session_metadata``).
    # Write-only: persisted for external inspection, never restored.
    session_metadata: dict[str, Any] = Field(default_factory=dict)


class ProcessorCheckpoint(PersistedRecord):
    """Snapshot of a resumable processor's state at a turn boundary."""

    processor_name: str
    checkpoint_number: int = 0


class AgentCheckpoint(ProcessorCheckpoint):
    """
    Checkpoint for an agent session.

    ``current`` is where the session is *now* — any point in a step
    (``current.message_count`` is the commit watermark). ``step_watermarks``
    are the per-step rollback points: each marks the transcript position a
    delivery step is (re)delivered from, so :meth:`LLMAgent.rollback_to_step`
    rewinds to the *start* of a step (its input not yet present). Both kinds
    carry the read-before-write ledger and kernel-context ids (in their
    ``agent_ctx_state``). ``step_watermarks`` is empty for chat / untracked
    deliveries. ``output``, ``location``, and ``stop_reason`` describe the
    current head only — the step's cached answer, where in the loop it was
    saved, and how the run ended — so they live here rather than on the
    rewind coordinate.
    """

    # The transcript is persisted out-of-band as an append-only message log
    # (one ``InputItem`` per JSONL line), keyed alongside this head blob. It is
    # never written into the head: the head is overwritten every turn, so
    # embedding the growing transcript here would re-serialize it each time.
    # In memory this carries the full transcript; ``model_dump_json`` for the
    # head excludes it.
    messages: list[InputItem] = Field(default_factory=list[InputItem])

    # The latest response's reported usage. Its input tokens measure the log up
    # to that response, so a resumed agent estimates only the messages since.
    usage: ResponseUsage | None = None

    # The live position. ``current.message_count`` is the commit watermark —
    # how many leading log records this head acknowledges; the log is appended
    # before the head is saved, so a crash between the two can leave uncommitted
    # trailing records and on resume only the first ``message_count`` are
    # trusted (the rest dropped).
    current: StepWatermark = Field(default_factory=StepWatermark)

    # Per-step rollback points (the start of each delivery step). One entry per
    # delivery step, not per turn, so it stays small in the head blob.
    step_watermarks: list[StepWatermark] = Field(default_factory=list[StepWatermark])

    # Compaction folds: summarized spans of the message log, applied to the
    # model-facing view (never the log). Kept in the head — small, and a lossy
    # summary must survive resume without re-running the LLM.
    folds: list[FoldSpec] = Field(default_factory=list[FoldSpec])

    # The current step's cached final answer — the re-delivery short-circuit
    # reads it. ``None`` while a step is incomplete.
    output: str | None = None

    # Where in the agent loop this head was saved, or a rollback-protocol
    # marker.
    location: AgentCheckpointLocation = AgentCheckpointLocation.AFTER_INPUT

    # How the run that saved this head ended: the model's own final answer,
    # or one force-generated at turn-budget/deadline exhaustion. ``None`` on
    # mid-run, resident, and rollback heads.
    stop_reason: StopReason | None = None


class WorkflowCheckpoint(ProcessorCheckpoint):
    """
    Checkpoint for SequentialWorkflow / LoopedWorkflow.

    Stores the step cursor and intermediate packet so the workflow
    can skip completed steps on resume.
    """

    completed_step: int  # global step counter (iteration * N + idx for looped)
    packet: Packet[Any]


class ParallelCheckpoint(ProcessorCheckpoint):
    """
    Checkpoint for ParallelProcessor.

    Stores original inputs as a Packet and a completion map so the
    processor can skip completed copies on resume.
    """

    input_packet: Packet[Any]
    completed: dict[int, Packet[Any]]  # idx -> completed replica output


class RunnerCheckpoint(ProcessorCheckpoint):
    """
    Checkpoint for Runner.

    Stores pending events (events awaiting delivery OR currently being handled)
    and per-processor delivery-step counters so deliveries can be restored
    on resume. Per-processor session paths are fixed at construction time
    and don't need persisting.
    """

    pending_events: list[ProcPacketOutEvent]
    active_steps: dict[str, int] = Field(default_factory=dict)
    # The run's final (END-routed) result, set when the run completes — lets a
    # resume of a completed session return the result instead of failing.
    final_event: RunPacketOutEvent | None = None


class TeamCheckpoint(ProcessorCheckpoint):
    """
    Checkpoint for AgentTeam — the coordinator scalars the team alone owns.

    Deliberately tiny: the in-flight messages live in the durable mailbox
    transport and each member persists its own transcript, so this holds only
    what neither can express — the session-wide hop count and the run ordinal
    that identifies entry seeds. The terminal stop reason is re-derived on
    resume from the count (``activations >= max_hops``) and a fresh run, not
    frozen here — so a member error that stopped the run is retried, not
    permanently recorded.
    """

    activations: int = 0
    # Runs ended so far (quiescence / budget stop; cancellation and crash do
    # NOT count). The entry-seed identity axis: re-running an interrupted run
    # keeps the ordinal (an idempotent resume), while a genuinely new run's
    # input — identical content included — is delivered as a new seed.
    runs_ended: int = 0
