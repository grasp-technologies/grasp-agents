"""
``SrtExecBackend`` — delegate confinement to the ``srt`` CLI when it is
installed.

``srt`` is a production-grade OS sandbox (macOS Seatbelt / Linux bwrap +
seccomp) with a host-side HTTP/SOCKS proxy for **domain-allowlisted network
egress** — the one capability our native :class:`SeatbeltExecBackend`
deliberately does not reproduce. This backend shells out to its CLI exactly the
way the local backend shells out to ``sandbox-exec``: it maps our
:class:`SandboxPolicy` to an srt settings file and runs ``srt --settings <file>
-c <command>`` (srt's ``-c`` mode runs the string via ``bash -c``).

**Boundary doc (the three questions):**

1. *What can this backend contain?* Whatever `srt` enforces: writes confined to
   the policy's roots, srt's automatic credential/system deny set, curated
   mach/sysctl/IOKit allowlists, move/symlink-bypass hardening, and —
   uniquely — **network egress restricted to an allowlist** (``network=ALLOWLIST``)
   via srt's proxy. Stronger than our native Seatbelt profile.
2. *What is outside the boundary / trusted?* srt's own documented limits
   (domain-fronting can bypass the allowlist; unix-socket grants can escalate;
   the Node runtime + the `srt` binary are trusted host code). Requires `srt`
   on ``PATH`` (a Node CLI) — an opt-in, like Docker.
3. *What did we configure and why?* A settings file generated from the shared
   :class:`SandboxPolicy`: ``filesystem.allowWrite`` = the policy roots,
   ``network.allowedDomains`` = the policy's allowlist. srt applies its own
   mandatory credential/system denies on top.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import sys
import tempfile
import weakref
from pathlib import Path
from typing import TYPE_CHECKING

from grasp_agents.sandbox.exec_backend import ExecChunk, ExecResult
from grasp_agents.sandbox.policy import NetworkPolicy

from .exec import LocalExecBackend
from .kernel import KernelStartError
from .supervisor import ExecSpec

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Mapping

    from grasp_agents.sandbox.policy import SandboxPolicy

    from .kernel import LocalKernel
    from .supervisor import ProcessSupervisor, SupervisorLimits


def _resolved(paths: tuple[Path, ...]) -> list[str]:
    return [str(Path(p).expanduser().resolve()) for p in paths]


def _roots_inside(roots: list[str], folders: list[str]) -> list[str]:
    return [
        root
        for root in roots
        if any(Path(folder) in Path(root).parents for folder in folders)
    ]


def build_srt_settings(policy: SandboxPolicy) -> dict[str, object]:
    """
    Map a :class:`SandboxPolicy` to an `srt` settings dict.

    ``allowed_roots`` become ``filesystem.allowWrite`` (realpath'd); reads are
    left broad (srt allows reads by default and applies its own credential
    denies). Network: ``NONE`` → empty allowlist (srt = no egress); ``ALLOWLIST``
    → the policy's domains. ``ALL`` / ``LOOPBACK`` are not expressible in srt's
    allowlist model and raise.

    ``network.allowLocalBinding`` is always on so a co-located Jupyter kernel can
    bind its loopback ZMQ ports (loopback only — external egress stays
    allowlist-gated by srt's proxy). srt manages its own writable temp dir for
    the sandboxed process, so no extra ``allowWrite`` entry is needed.

    A writable root inside an ``allow_read`` folder is listed in ``denyRead`` and
    ``allowRead`` too. On Linux, srt mounts the folder read-only over the root, and
    a deny for the root itself, which it applies later, makes it mount the root
    again, writable. The allow keeps the root readable where rules, not mounts,
    decide.
    """
    if policy.network in {NetworkPolicy.ALL, NetworkPolicy.LOOPBACK}:
        raise NotImplementedError(
            f"network={policy.network.value!r} is not expressible for the srt "
            "backend (srt is allowlist-oriented). Use NetworkPolicy.NONE, "
            "NetworkPolicy.ALLOWLIST with allowed_domains, or confinement='none' "
            "for unrestricted egress."
        )
    allowed_domains = (
        list(policy.allowed_domains)
        if policy.network == NetworkPolicy.ALLOWLIST
        else []
    )
    writable = _resolved(policy.allowed_roots)
    allow_read = _resolved(policy.allow_read)
    remounted = _roots_inside(writable, allow_read)
    return {
        "network": {
            "allowedDomains": allowed_domains,
            "deniedDomains": list(policy.denied_domains),
            "allowLocalBinding": True,
        },
        "filesystem": {
            "denyRead": [*_resolved(policy.deny_read), *remounted],
            "allowRead": [*allow_read, *remounted],
            "allowWrite": writable,
            "denyWrite": _resolved(policy.write_denies),
        },
    }


def srt_argv(srt_path: str, settings_path: str, command: str) -> tuple[str, ...]:
    """Build the ``srt`` argv. ``-c`` runs ``command`` via ``bash -c``, unescaped."""
    return (srt_path, "--settings", settings_path, "-c", command)


# What bwrap says, before it runs anything, when a file it is to mount is gone, or
# is removed right after it was mounted.
_NO_SANDBOX_PREFIX = "bwrap: Can't "
_NO_SANDBOX = re.compile(
    rf"{_NO_SANDBOX_PREFIX}.+: "
    r"(No such file or directory|Unable to find .+ in mount table)\n"
)
_SANDBOX_ATTEMPTS = 10


async def _read_opening(
    output: AsyncGenerator[ExecChunk | ExecResult],
) -> list[ExecChunk | ExecResult]:
    """Read ``output`` for as long as it could be bwrap's complaint."""
    opening: list[ExecChunk | ExecResult] = []
    complaint = ""
    async for item in output:
        opening.append(item)
        if isinstance(item, ExecResult) or item.stream == "stdout":
            break
        complaint += item.data
        if not complaint.startswith(_NO_SANDBOX_PREFIX[: len(complaint)]):
            break
    return opening


def _lacks_sandbox(opening: list[ExecChunk | ExecResult]) -> bool:
    *chunks, last = opening
    if not isinstance(last, ExecResult) or last.returncode == 0:
        return False
    complaint = "".join(chunk.data for chunk in chunks if isinstance(chunk, ExecChunk))
    return _NO_SANDBOX.fullmatch(complaint) is not None


def _unlink_quietly(path: str) -> None:
    try:
        Path(path).unlink()
    except OSError:
        pass


class SrtExecBackend(LocalExecBackend):
    """
    :class:`LocalExecBackend` that runs each command under the ``srt`` CLI.

    Writes the policy-derived settings to a temp file once (cleaned up when the
    backend is garbage-collected) and wraps every command in ``srt --settings
    <file> -c <command>``. Requires ``srt`` on ``PATH``; the caller (the factory)
    verifies this.
    """

    def __init__(
        self,
        *,
        policy: SandboxPolicy,
        supervisor: ProcessSupervisor | None = None,
        inherit_host_env: bool = True,
        srt_path: str | None = None,
        python: str | Path | None = None,
    ) -> None:
        super().__init__(
            policy=policy,
            supervisor=supervisor,
            name="srt",
            inherit_host_env=inherit_host_env,
            python=python,
        )
        resolved = srt_path or shutil.which("srt")
        if resolved is None:
            raise RuntimeError(
                "srt was not found on PATH; install Anthropic's sandbox-runtime "
                "CLI to use confinement='srt'."
            )
        self._srt = resolved

        fd, path = tempfile.mkstemp(prefix="srt-settings-", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(build_srt_settings(policy), handle)
        self._settings_path = path
        weakref.finalize(self, _unlink_quietly, path)

    @property
    def settings_path(self) -> str:
        return self._settings_path

    def _build_spec(
        self, command: str, *, cwd: Path | None, env: Mapping[str, str] | None
    ) -> ExecSpec:
        return ExecSpec(
            argv=srt_argv(self._srt, self._settings_path, command),
            cwd=self._resolve_cwd(cwd),
            env=self._merged_env(env),
            backend=self._name,
        )

    async def _run_spec(
        self, spec: ExecSpec, *, stdin: bytes | None, limits: SupervisorLimits
    ) -> AsyncGenerator[ExecChunk | ExecResult]:
        """
        On Linux, each srt process puts placeholders for protected files into the
        writable roots and removes them when it ends. A sandbox set up just then
        misses one and does not come about. Its command has not run, so it is
        started again.
        """
        for attempt in range(1, _SANDBOX_ATTEMPTS + 1):
            output = super()._run_spec(spec, stdin=stdin, limits=limits)
            try:
                opening = await _read_opening(output)
                if attempt < _SANDBOX_ATTEMPTS and _lacks_sandbox(opening):
                    continue
                for item in opening:
                    yield item
                async for item in output:
                    yield item
                return
            finally:
                await output.aclose()

    def _session_argv(self) -> tuple[str, ...]:
        # `-c /bin/sh` runs a persistent shell (reading stdin) under srt.
        return srt_argv(self._srt, self._settings_path, "/bin/sh")

    async def open_kernel(
        self,
        *,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
        context_id: str | None = None,
    ) -> LocalKernel:
        """
        Open a kernel under ``srt``, on macOS only: on Linux srt runs each command
        in a network namespace of its own, where nothing outside can reach the
        kernel's loopback ports.
        """
        if sys.platform == "linux":
            raise KernelStartError(
                "srt cannot host a Python kernel on Linux: the kernel would run in a "
                "network namespace of its own, out of reach. Run Python scripts "
                "through the shell instead, or use an E2B environment."
            )
        return await super().open_kernel(cwd=cwd, env=env, context_id=context_id)

    def _kernel_launch_argv(self, connection_file: str) -> tuple[str, ...]:
        inner = shlex.join(
            (self._python, "-m", "ipykernel_launcher", "-f", connection_file)
        )
        return srt_argv(self._srt, self._settings_path, inner)


__all__ = ["SrtExecBackend", "build_srt_settings", "srt_argv"]
