"""
Tests for the `srt` (Anthropic sandbox-runtime) exec backend.

`srt` is an external Node CLI and is usually absent in CI, so — as with
Seatbelt — the deterministic surface (policy→settings mapping, argv shape,
settings-file writing) is unit-tested in-session, while anything that actually
spawns `srt` is `skipif`-guarded for a host that has it installed.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
from pathlib import Path

import pytest

from grasp_agents.sandbox import (
    NetworkPolicy,
    SandboxPolicy,
    SrtExecBackend,
    build_srt_settings,
    local_environment,
    srt_argv,
)
from grasp_agents.sandbox.local.kernel import KernelStartError
from grasp_agents.session_context import SessionContext
from tests._helpers import srt_can_run

from ._bg_harness import background, kill, make_stack, marker_size, poll_until_done

pytestmark = pytest.mark.asyncio

_HAS_SRT = shutil.which("srt") is not None


_SRT_CAN_RUN = srt_can_run()


# --- settings mapping --------------------------------------------------------


async def test_settings_network_none(tmp_path: Path) -> None:
    settings = build_srt_settings(SandboxPolicy(allowed_roots=(tmp_path,)))
    assert settings["network"] == {
        "allowedDomains": [],
        "deniedDomains": [],
        "allowLocalBinding": True,
    }


async def test_settings_allowlist_domains(tmp_path: Path) -> None:
    settings = build_srt_settings(
        SandboxPolicy(
            allowed_roots=(tmp_path,),
            network=NetworkPolicy.ALLOWLIST,
            allowed_domains=("example.com", "*.github.com"),
        )
    )
    assert settings["network"] == {
        "allowedDomains": ["example.com", "*.github.com"],
        "deniedDomains": [],
        "allowLocalBinding": True,
    }


async def test_settings_allowwrite_is_resolved_roots(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    settings = build_srt_settings(SandboxPolicy(allowed_roots=(a, b)))
    assert settings["filesystem"] == {
        "denyRead": [],
        "allowRead": [],
        "allowWrite": [str(a.resolve()), str(b.resolve())],
        "denyWrite": [],
    }


async def test_settings_carveouts_and_denied_domains(tmp_path: Path) -> None:
    secret, shared, protected = (
        tmp_path / "secret",
        tmp_path / "secret" / "shared",
        tmp_path / "protected",
    )
    settings = build_srt_settings(
        SandboxPolicy(
            allowed_roots=(tmp_path,),
            deny_read=(secret,),
            allow_read=(shared,),
            deny_write=(protected,),
            network=NetworkPolicy.ALLOWLIST,
            allowed_domains=("api.example.com",),
            denied_domains=("evil.example.com",),
        )
    )
    assert settings["filesystem"] == {
        "denyRead": [str(secret.resolve())],
        "allowRead": [str(shared.resolve())],
        "allowWrite": [str(tmp_path.resolve())],
        "denyWrite": [str(protected.resolve())],
    }
    assert settings["network"] == {
        "allowedDomains": ["api.example.com"],
        "deniedDomains": ["evil.example.com"],
        "allowLocalBinding": True,
    }


async def test_settings_protect_a_readonly_root_inside_a_writable_one(
    tmp_path: Path,
) -> None:
    work, vendored = tmp_path / "project" / "work", tmp_path / "project/work/vendored"
    settings = build_srt_settings(
        SandboxPolicy(
            allowed_roots=(work,), readonly_roots=(tmp_path / "project", vendored)
        )
    )
    assert settings["filesystem"] == {
        "denyRead": [],
        "allowRead": [],
        "allowWrite": [str(work)],
        "denyWrite": [str(vendored)],
    }


async def test_settings_remount_a_root_inside_a_reopened_folder(tmp_path: Path) -> None:
    project, elsewhere = tmp_path / "home" / "project", tmp_path / "elsewhere"
    settings = build_srt_settings(
        SandboxPolicy(
            allowed_roots=(project / "work", elsewhere),
            deny_read=(tmp_path / "home",),
            allow_read=(project,),
        )
    )
    assert settings["filesystem"] == {
        "denyRead": [str(tmp_path / "home"), str(project / "work")],
        "allowRead": [str(project), str(project / "work")],
        "allowWrite": [str(project / "work"), str(elsewhere)],
        "denyWrite": [],
    }


async def test_settings_network_all_unsupported(tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError, match="allowlist-oriented"):
        build_srt_settings(
            SandboxPolicy(allowed_roots=(tmp_path,), network=NetworkPolicy.ALL)
        )


async def test_settings_network_loopback_unsupported(tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError):
        build_srt_settings(
            SandboxPolicy(allowed_roots=(tmp_path,), network=NetworkPolicy.LOOPBACK)
        )


async def test_srt_argv_shape() -> None:
    argv = srt_argv("/usr/local/bin/srt", "/tmp/s.json", "echo hi")
    assert argv == ("/usr/local/bin/srt", "--settings", "/tmp/s.json", "-c", "echo hi")


# --- backend (constructs without a real srt via srt_path override) ----------


async def test_backend_writes_settings_file(tmp_path: Path) -> None:
    policy = SandboxPolicy(allowed_roots=(tmp_path,))
    # srt_path points at a real binary so __init__ doesn't reject it; we only
    # exercise settings-file writing here, not execution.
    backend = SrtExecBackend(policy=policy, srt_path="/usr/bin/true")
    assert backend.name == "srt"
    written = json.loads(Path(backend.settings_path).read_text())
    assert written == build_srt_settings(policy)


# --- factory wiring ----------------------------------------------------------


@pytest.mark.skipif(_HAS_SRT, reason="srt is installed; the absent-path is tested")
async def test_factory_srt_requires_cli(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="srt CLI"):
        local_environment(allowed_roots=[tmp_path], confinement="srt")


@pytest.mark.skipif(not _HAS_SRT, reason="needs the srt CLI installed")
async def test_factory_srt_backend(tmp_path: Path) -> None:
    env = local_environment(allowed_roots=[tmp_path], confinement="srt")
    assert env.exec_backend is not None
    assert env.exec_backend.name == "srt"
    assert isinstance(env.exec_backend, SrtExecBackend)


# --- live backgrounding (manager + Bash + KillTask) --------------------------
#
# Same flow as the seatbelt / e2b variants, here under Anthropic's srt CLI: a
# long Bash command outlives its deadline → the manager sidelines it → it
# completes (output read off its buffered events) / is killed (the srt child is
# a local process group the shared supervisor kills via killpg).


@pytest.mark.skipif(not _SRT_CAN_RUN, reason="srt cannot apply/run here")
async def test_a_root_inside_a_reopened_folder_stays_writable(tmp_path: Path) -> None:
    home = tmp_path / "home"
    project, work = home / "project", home / "project" / "work"
    work.mkdir(parents=True)
    (home / "private.txt").write_text("private")
    (project / "notes.txt").write_text("notes")
    env = local_environment(
        allowed_roots=[work],
        readonly_roots=[project],
        deny_read=[home],
        allow_read=[project],
        confinement="srt",
    )

    async with env:
        write = await env.exec_backend.execute("echo done > out.txt && cat out.txt")
        read = await env.exec_backend.execute(f"cat {project}/notes.txt")
        overwrite = await env.exec_backend.execute(f"echo x > {project}/notes.txt")
        private = await env.exec_backend.execute(f"cat {home}/private.txt")

    assert (write.returncode, write.stdout) == (0, "done\n")
    assert (read.returncode, read.stdout) == (0, "notes")
    assert overwrite.returncode != 0
    assert private.returncode != 0
    assert (work / "out.txt").read_text() == "done\n"


@pytest.mark.skipif(not _SRT_CAN_RUN, reason="srt cannot apply/run here")
async def test_a_readonly_root_inside_a_writable_one_is_protected(
    tmp_path: Path,
) -> None:
    vendored = tmp_path / "vendored"
    vendored.mkdir()
    env = local_environment(
        allowed_roots=[tmp_path], readonly_roots=[vendored], confinement="srt"
    )

    async with env:
        write = await env.exec_backend.execute("echo done > out.txt")
        overwrite = await env.exec_backend.execute("echo done > vendored/out.txt")

    assert write.returncode == 0
    assert overwrite.returncode != 0
    assert not (vendored / "out.txt").exists()


# What bwrap says when a file is removed before it mounts it, and right after.
_GONE_BEFORE = "Can't find source path /x/.gitconfig: No such file or directory"
_GONE_AFTER = (
    "Can't bind mount /oldroot/x/.gitconfig on /newroot/x/.gitconfig: "
    'Unable to find "/newroot/x/.gitconfig" in mount table'
)


def _write_srt(folder: Path, complaints: list[str]) -> str:
    """A stand-in for srt whose first sandboxes end with these ``complaints``."""
    (folder / "complaints").write_text("\n".join(complaints))
    script = folder / "srt"
    script.write_text(
        f"""#!/bin/sh
echo start >> {folder}/starts
complaint=$(sed -n "$(wc -l < {folder}/starts)p" {folder}/complaints)
if [ -n "$complaint" ]; then
  printf "bwrap: " >&2
  echo "$complaint" >&2
  exit 1
fi
exec /bin/sh -c "$4"
"""
    )
    script.chmod(0o755)
    return str(script)


@pytest.mark.parametrize(
    ("complaints", "command", "expected"),
    [
        ([], "echo a; echo b >&2; exit 3", ("a\n", "b\n", 3)),
        (
            [_GONE_BEFORE, _GONE_AFTER],
            "echo a; echo b >&2; exit 3",
            ("a\n", "b\n", 3),
        ),
        # What the command itself says is no reason to run it twice.
        (
            [],
            'echo "bwrap: Can\'t go on" >&2; exit 1',
            ("", "bwrap: Can't go on\n", 1),
        ),
    ],
)
async def test_a_command_whose_sandbox_did_not_come_about_is_started_again(
    tmp_path: Path,
    complaints: list[str],
    command: str,
    expected: tuple[str, str, int],
) -> None:
    backend = SrtExecBackend(
        policy=SandboxPolicy(allowed_roots=(tmp_path,)),
        srt_path=_write_srt(tmp_path, complaints),
    )

    result = await backend.execute(command)

    assert (result.stdout, result.stderr, result.returncode) == expected
    starts = (tmp_path / "starts").read_text().splitlines()
    assert len(starts) == len(complaints) + 1


async def test_a_sandbox_that_never_comes_about_is_reported(tmp_path: Path) -> None:
    backend = SrtExecBackend(
        policy=SandboxPolicy(allowed_roots=(tmp_path,)),
        srt_path=_write_srt(tmp_path, [_GONE_BEFORE] * 1000),
    )

    result = await backend.execute("echo a")

    assert result.returncode == 1
    assert result.stderr.startswith("bwrap: Can't find source path /x/.gitconfig")


@pytest.mark.skipif(not _SRT_CAN_RUN, reason="srt cannot apply/run here")
async def test_commands_run_side_by_side_in_one_folder(tmp_path: Path) -> None:
    env = local_environment(allowed_roots=[tmp_path], confinement="srt")

    async with env:
        results = await asyncio.gather(
            *(env.exec_backend.execute(f"echo {n}") for n in range(24))
        )

    assert [result.stdout for result in results] == [f"{n}\n" for n in range(24)]


@pytest.mark.skipif(sys.platform != "linux", reason="srt hosts kernels elsewhere")
async def test_a_kernel_is_refused_on_linux(tmp_path: Path) -> None:
    backend = SrtExecBackend(
        policy=SandboxPolicy(allowed_roots=(tmp_path,)), srt_path="srt"
    )
    with pytest.raises(KernelStartError, match="network namespace of its own"):
        await backend.open_kernel()


@pytest.mark.skipif(not _SRT_CAN_RUN, reason="srt cannot apply/run here")
async def test_srt_background_poll_and_complete(tmp_path: Path) -> None:
    env = local_environment(allowed_roots=[tmp_path], confinement="srt")
    ctx: SessionContext[None] = SessionContext(environment=env)
    agent_ctx, mgr = make_stack()

    note, task_id = await background(
        mgr, ctx, agent_ctx, "echo early && sleep 2 && echo late", abg=0.3
    )
    assert "moved to the background" in note
    assert task_id is not None

    collected, out = await poll_until_done(mgr, task_id)
    assert out.status == "completed"
    assert out.result is not None
    assert out.result.returncode == 0
    assert "early" in collected
    assert "late" in collected


@pytest.mark.skipif(not _SRT_CAN_RUN, reason="srt cannot apply/run here")
async def test_srt_background_kill_terminates(tmp_path: Path) -> None:
    env = local_environment(allowed_roots=[tmp_path], confinement="srt")
    ctx: SessionContext[None] = SessionContext(environment=env)
    agent_ctx, mgr = make_stack()

    marker = tmp_path / "ticks.txt"
    _note, task_id = await background(
        mgr,
        ctx,
        agent_ctx,
        f"while true; do echo tick >> {marker}; sleep 0.1; done",
        abg=0.3,
        timeout=60,
    )
    assert task_id is not None

    killed = await kill(mgr, task_id)
    assert killed.status == "cancelled"  # killed mid-run, not finished

    size_a = await marker_size(env, str(marker))
    await asyncio.sleep(0.6)
    size_b = await marker_size(env, str(marker))
    assert size_a == size_b

    with pytest.raises(ValueError, match="Unknown background task id"):
        await kill(mgr, task_id)
