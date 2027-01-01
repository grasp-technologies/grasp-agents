"""
``LocalKernel`` — a local Jupyter kernel behind the :class:`KernelSession`
protocol, driven over ZMQ with :mod:`jupyter_client`.

It mirrors :class:`~grasp_agents.sandbox.local_session.LocalExecSession`: the
backend hands it the argv that launches the kernel (already wrapped by the
backend's confinement, exactly like ``_session_argv`` wraps ``/bin/sh``), and
the session owns the subprocess + its lifecycle. The kernel is launched
*manually* (``python -m ipykernel_launcher -f <connection_file>``) rather than
through ``KernelManager`` so the confinement wrapper applies to the kernel
process the same way it applies to a shell.

Transport is TCP loopback. The kernel's ZMQ channels need loopback, so the
confinement profile must permit it. Verified matrix (macOS):

* ``confinement="none"`` — works (the local-first default).
* ``confinement="srt"`` — works (the recommended confined env): the policy's
  egress allowlist + write confinement apply, and ``build_srt_settings`` sets
  ``allowLocalBinding`` so the kernel can bind its loopback ZMQ ports (loopback
  only — external egress stays allowlist-gated). srt manages its own writable
  temp dir for the sandboxed process, so no extra ``allowWrite`` entry is needed.
* ``confinement="seatbelt"`` with ``network=ALL`` — works (``network=ALL`` lets
  the kernel bind its loopback sockets; no egress allowlist, so prefer srt).

Output is bounded (stream text + image count) so a runaway cell cannot blow up
the context.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import time
from typing import TYPE_CHECKING, Any

from grasp_agents.sandbox.kernel import CellOutput, CellResult, KernelSession

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Mapping, Sequence
    from pathlib import Path

    from jupyter_client.asynchronous.client import AsyncKernelClient

# A cold first launch under a confined backend compiles the kernel's .pyc and
# warms the OS page cache, which can outlast a tight 60s ceiling (the next
# launch is then fast); 120s gives that first start headroom. Tunable per
# environment via ``local_environment(kernel_startup_timeout=...)``.
DEFAULT_KERNEL_STARTUP_TIMEOUT = 120.0
# How long to wait for the kernel's answer before looking whether it still runs.
_READINESS_CHECK_INTERVAL = 1.0
DEFAULT_KILL_GRACE = 5.0
# Bound the captured output of a single cell. Full outputs still land in the
# notebook; these caps protect the in-memory collection + the model context.
DEFAULT_MAX_STREAM_CHARS = 200_000
DEFAULT_MAX_IMAGES = 50

logger = logging.getLogger(__name__)


class KernelStartError(RuntimeError):
    """The kernel process failed to launch or never became ready."""


async def _recv_iopub(
    client: AsyncKernelClient, msg_id: str, deadline: float | None
) -> dict[str, Any] | None:
    """
    Next iopub message for ``msg_id``, or ``None`` once ``deadline`` passes.

    ``deadline`` is an absolute ``time.monotonic()`` value (``None`` waits
    indefinitely). Messages from other requests are skipped without resetting it.
    """
    while True:
        wait = max(0.0, deadline - time.monotonic()) if deadline is not None else None
        try:
            msg = await asyncio.wait_for(client.get_iopub_msg(), wait)
        except TimeoutError:
            return None
        if msg.get("parent_header", {}).get("msg_id") == msg_id:
            return msg


class LocalKernel(KernelSession):
    """A local ``jupyter_client`` kernel. See the module docstring for the contract."""

    def __init__(
        self,
        *,
        launch_argv: Callable[[str], Sequence[str]],
        cwd: Path,
        env: Mapping[str, str],
        backend: str = "local",
        setup_code: str = "",
        startup_timeout: float = DEFAULT_KERNEL_STARTUP_TIMEOUT,
        kill_grace: float = DEFAULT_KILL_GRACE,
        max_stream_chars: int = DEFAULT_MAX_STREAM_CHARS,
        max_images: int = DEFAULT_MAX_IMAGES,
    ) -> None:
        self._launch_argv = launch_argv
        self._cwd = cwd
        self._env = dict(env)
        self._backend = backend
        self._setup_code = setup_code
        self._startup_timeout = startup_timeout
        self._kill_grace = kill_grace
        self._max_stream_chars = max_stream_chars
        self._max_images = max_images

        self._proc: asyncio.subprocess.Process | None = None
        self._client: AsyncKernelClient | None = None
        self._connection_file: str | None = None
        self._lock = asyncio.Lock()
        self._closed = False
        self._was_reset = False

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def context_id(self) -> str | None:
        # A local kernel is a child process; its state cannot outlive it, so
        # there is no durable context to persist or re-attach to.
        return None

    # --- lifecycle ---------------------------------------------------------

    async def _ensure_started(self) -> None:
        if self._proc is not None and self._client is not None:
            if self._proc.returncode is None:
                return
            logger.warning(
                "local kernel died (rc=%s); restarting", self._proc.returncode
            )
            # Kernel died unexpectedly (crash / OOM-kill / external signal).
            # Reusing it would hang the next execute until the cell timeout, so
            # tear the corpse down and start a fresh one below. The crash already
            # lost the REPL state, so there is nothing to preserve — but flag
            # the reset so the tool layer can tell the model the namespace is
            # gone (see :meth:`KernelSession.take_reset`).
            # Null the client ref before awaiting _terminate so a cancellation
            # landing in teardown can't leave the dead client installed — its
            # ZMQ channels would then leak when the next start replaces it.
            self._was_reset = True
            client = self._client
            self._client = None
            with contextlib.suppress(Exception):
                client.stop_channels()
            await self._terminate()
            self._cleanup_connection_file()
        from jupyter_client.asynchronous.client import (  # ruff: ignore[import-outside-top-level]
            AsyncKernelClient,
        )
        from jupyter_client.connect import (
            write_connection_file,
        )

        connection_file, _ = write_connection_file(ip="127.0.0.1", transport="tcp")
        self._connection_file = connection_file
        argv = tuple(self._launch_argv(connection_file))

        # A cold first launch (esp. under a confined backend, right after
        # provisioning a venv) can be slow; log the launch→ready span so the
        # cost is visible rather than a silent wait.
        logger.info("starting local kernel (backend=%s)", self._backend)
        launch_t0 = time.monotonic()
        self._proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            cwd=self._cwd,
            env=self._env,
            start_new_session=True,
        )

        client = AsyncKernelClient(connection_file=connection_file)
        client.load_connection_file()
        client.start_channels()
        try:
            await self._wait_until_ready(client, self._proc)
        except Exception as exc:
            with contextlib.suppress(Exception):
                client.stop_channels()
            # Capture liveness before _terminate() nulls self._proc.
            died = self._proc.returncode is not None
            await self._terminate()
            self._cleanup_connection_file()
            self._closed = True
            detail = (
                "the kernel process exited during startup"
                if died
                else f"the kernel was not ready within {self._startup_timeout}s"
            )
            raise KernelStartError(
                f"Failed to start the local Jupyter kernel ({detail}). "
                "Ensure ipykernel is installed (grasp-agents[code-exec]); "
                "under a confined backend, loopback networking must be permitted."
            ) from exc
        logger.info(
            "local kernel ready in %.1fs (backend=%s)",
            time.monotonic() - launch_t0,
            self._backend,
        )
        self._client = client
        # Run caller-supplied setup once, in its own execution (empty by
        # default — the framework imposes nothing). A separate execution matters
        # for e.g. `%matplotlib inline`: running it in the same cell as a plot
        # doesn't reliably capture that cell's figure (intermittent blank plots).
        if self._setup_code:
            with contextlib.suppress(Exception):
                await self._run_setup(client, self._setup_code)

    async def _wait_until_ready(
        self, client: AsyncKernelClient, proc: asyncio.subprocess.Process
    ) -> None:
        """
        Wait for as long as ``proc`` runs and the startup timeout allows. The client
        alone gives a kernel up when it misses a heartbeat for about a second, which
        one that is still starting does.
        """
        deadline = time.monotonic() + self._startup_timeout
        while True:
            left = deadline - time.monotonic()
            try:
                await client.wait_for_ready(
                    timeout=min(left, _READINESS_CHECK_INTERVAL)
                )
            except RuntimeError:
                if proc.returncode is not None or time.monotonic() >= deadline:
                    raise
            else:
                return

    @staticmethod
    async def _run_setup(client: AsyncKernelClient, code: str) -> None:
        """Run setup code silently at startup, discarding output (best-effort)."""
        msg_id = client.execute(
            code,
            silent=True,
            store_history=False,
            allow_stdin=False,
            stop_on_error=False,
        )
        deadline = time.monotonic() + 10.0
        while True:
            msg = await _recv_iopub(client, msg_id, deadline)
            if msg is None:
                return
            if (
                msg.get("msg_type") == "status"
                and msg.get("content", {}).get("execution_state") == "idle"
            ):
                return

    async def execute(
        self, code: str, *, timeout: float | None = None
    ) -> AsyncIterator[CellOutput | CellResult]:
        async with self._lock:
            if self._closed:
                raise RuntimeError("kernel session is closed; open a new one")
            start = time.monotonic()
            await self._ensure_started()
            client = self._client
            assert client is not None

            msg_id = client.execute(
                code,
                silent=False,
                store_history=True,
                user_expressions={},
                allow_stdin=False,
                stop_on_error=False,
            )

            stream_chars = 0
            n_images = 0
            truncated = False
            interrupted = False
            execution_count: int | None = None
            deadline = start + timeout if timeout is not None else None

            while True:
                msg = await _recv_iopub(client, msg_id, deadline)
                if msg is None:  # deadline elapsed with no further output
                    if interrupted:
                        await self._terminate()
                        self._cleanup_connection_file()
                        self._closed = True
                        yield CellResult(
                            status="abort",
                            execution_count=execution_count,
                            runtime_ms=(time.monotonic() - start) * 1000.0,
                            timed_out=True,
                        )
                        return
                    interrupted = True
                    await self.interrupt()
                    deadline = time.monotonic() + self._kill_grace
                    continue

                msg_type = msg.get("msg_type")
                content = msg.get("content", {})

                if msg_type == "status":
                    if content.get("execution_state") == "idle":
                        break
                    continue
                if msg_type == "execute_input":
                    execution_count = content.get("execution_count", execution_count)
                    continue
                if msg_type == "stream":
                    text = str(content.get("text", ""))
                    remaining = self._max_stream_chars - stream_chars
                    if remaining <= 0:
                        truncated = True
                        continue
                    if len(text) > remaining:
                        text = text[:remaining]
                        truncated = True
                    stream_chars += len(text)
                    yield CellOutput(
                        output_type="stream",
                        name=str(content.get("name", "stdout")),
                        text=text,
                    )
                elif msg_type in {"execute_result", "display_data"}:
                    data = dict(content.get("data", {}))
                    if "image/png" in data:
                        if n_images >= self._max_images:
                            data.pop("image/png", None)
                            truncated = True
                        else:
                            n_images += 1
                    yield CellOutput(
                        output_type=msg_type,  # type: ignore[arg-type]
                        data=data,
                        execution_count=content.get("execution_count"),
                    )
                elif msg_type == "error":
                    yield CellOutput(
                        output_type="error",
                        ename=str(content.get("ename", "")),
                        evalue=str(content.get("evalue", "")),
                        traceback=tuple(str(t) for t in content.get("traceback", [])),
                    )

            status = await self._collect_shell_status(client, msg_id)
            if truncated:
                yield CellOutput(
                    output_type="stream",
                    name="stderr",
                    text="\n[output truncated]",
                )
            yield CellResult(
                status=status[0],
                execution_count=status[1] if status[1] is not None else execution_count,
                runtime_ms=(time.monotonic() - start) * 1000.0,
            )

    @staticmethod
    async def _collect_shell_status(
        client: AsyncKernelClient, msg_id: str
    ) -> tuple[Any, int | None]:
        """Drain the matching ``execute_reply`` for the final status + count."""
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                reply = await asyncio.wait_for(client.get_shell_msg(), timeout=1.0)
            except TimeoutError:
                break
            if reply.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            content = reply.get("content", {})
            return content.get("status", "ok"), content.get("execution_count")
        return "ok", None

    def take_reset(self) -> bool:
        was = self._was_reset
        self._was_reset = False
        return was

    async def interrupt(self) -> None:
        pgid = self._pgid()
        if pgid is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pgid, signal.SIGINT)

    async def restart(self) -> None:
        async with self._lock:
            await self._reset()

    async def close(self) -> None:
        async with self._lock:
            self._closed = True
            await self._reset()

    # --- internals ---------------------------------------------------------

    async def _reset(self) -> None:
        client = self._client
        self._client = None
        if client is not None:
            with contextlib.suppress(Exception):
                client.stop_channels()
        await self._terminate()
        self._cleanup_connection_file()

    def _pgid(self) -> int | None:
        if self._proc is None:
            return None
        try:
            return os.getpgid(self._proc.pid)
        except ProcessLookupError:
            return None

    async def _terminate(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None or proc.returncode is not None:
            return
        pgid = None
        try:
            pgid = os.getpgid(proc.pid)
        except ProcessLookupError:
            pass
        if pgid is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pgid, signal.SIGTERM)
        try:
            await asyncio.wait_for(proc.wait(), self._kill_grace)
        except TimeoutError:
            if pgid is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(pgid, signal.SIGKILL)
            await proc.wait()

    def _cleanup_connection_file(self) -> None:
        path = self._connection_file
        self._connection_file = None
        if path is not None:
            with contextlib.suppress(OSError):
                from pathlib import Path  # ruff: ignore[import-outside-top-level]

                Path(path).unlink()


__all__ = [
    "DEFAULT_KERNEL_STARTUP_TIMEOUT",
    "KernelStartError",
    "LocalKernel",
]
