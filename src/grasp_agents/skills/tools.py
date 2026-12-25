"""
Skill tools ``load_skill`` and ``list_skills``.

Both are shared :class:`FunctionTool` instances that read ``ctx.skills`` at
call time. ``LLMAgent(enable_skills=True)`` attaches the ``skills``
system-prompt section (the catalog, rendered when ``ctx.skills`` is set) and
the ``load_skill`` tool; ``list_skills`` is opt-in — pass it in ``tools=[...]``.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import Field

from grasp_agents.tools.function_tool import function_tool

from .injection import LOAD_INSTRUCTION, render_available_skills_block
from .loader import SKILL_FILE_NAME, parse_skill_md
from .registry import strip_arg_placeholders
from .types import SkillError, SkillNotFoundError

if TYPE_CHECKING:
    from grasp_agents.agent.agent_context import AgentContext
    from grasp_agents.session_context import SessionContext

    from .types import Skill

LOAD_SKILL_DESCRIPTION = (
    "Load the full body (markdown instructions) of an available skill by name. "
    "Use this once you have decided a skill in the <available_skills> catalog "
    "is relevant to the user's request. Returns the skill's instructions as "
    "plain text, and loads the tools the skill works with. When the instructions "
    "refer to another file of the skill, pass it as `file` to read that one. Files "
    "are read fresh from disk on each call."
)

LIST_SKILLS_DESCRIPTION = (
    "List all skills currently available to this session. Returns the same "
    "<available_skills> catalog block injected into the system prompt. Pass "
    "refresh=True to re-walk the skill source directories first — useful when "
    "you suspect new skills were authored after the session started."
)


def _read_skill_file(skill: Skill, file: str) -> str:
    root = skill.root.resolve()
    path = (root / file).resolve()
    if not (path.is_relative_to(root) and path.is_file()):
        found = sorted(
            other.relative_to(root).as_posix()
            for other in root.rglob("*")
            if other.is_file() and other.name != SKILL_FILE_NAME
        )
        raise SkillError(
            f"Skill {skill.name!r} has no file {file!r}. "
            f"Its files: {', '.join(found) or 'none'}."
        )
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise SkillError(f"{file!r} is not a text file.") from exc


@function_tool(name="load_skill", description=LOAD_SKILL_DESCRIPTION)
async def load_skill(
    name: Annotated[
        str, Field(description="Exact skill name from the <available_skills> catalog.")
    ],
    file: Annotated[
        str | None,
        Field(
            description="A file that the skill's instructions refer to, by its path "
            "in the skill's folder. Leave it out to load the instructions."
        ),
    ] = None,
    *,
    ctx: SessionContext[Any] | None = None,
    agent_ctx: AgentContext | None = None,
) -> str:
    if ctx is None or ctx.skills is None:
        raise SkillNotFoundError("No skills are configured for this run.")
    skill = ctx.skills.get_optional(name)
    skill_filter = agent_ctx.skill_filter if agent_ctx is not None else None
    if (
        skill is None
        or skill.disable_model_invocation
        or (skill_filter is not None and not skill_filter.allows(name))
    ):
        raise SkillNotFoundError(
            f"Skill {name!r} is not available. "
            f"Pick one from the <available_skills> catalog."
        )
    if file is not None:
        return await asyncio.to_thread(_read_skill_file, skill, file)
    try:
        text = await asyncio.to_thread(skill.path.read_text, encoding="utf-8")
    except OSError as exc:
        raise SkillNotFoundError(f"Skill {name!r} could not be read: {exc}") from exc
    try:
        _, body = parse_skill_md(text, path=skill.path)
    except Exception:
        body = skill.body

    # A model-invoked load has no slash-command arguments — strip the
    # placeholders so the body is a standalone procedure applied to the user's
    # request in the conversation, not an empty inline slot.
    body = strip_arg_placeholders(body)

    if agent_ctx is None:
        return body
    deferred = [name for name in skill.tools if name in agent_ctx.deferred_tools]
    loaded = agent_ctx.load_tools(deferred) if deferred else []
    if not loaded:
        return body
    return f"{body}\n\nLoaded with this skill: {', '.join(loaded)}."


@function_tool(name="list_skills", description=LIST_SKILLS_DESCRIPTION)
async def list_skills(
    refresh: Annotated[
        bool,
        Field(
            description="Re-walk the skill source directories first to pick up "
            "skills authored after the session started."
        ),
    ] = False,
    *,
    ctx: SessionContext[Any] | None = None,
    agent_ctx: AgentContext | None = None,
) -> str:
    if ctx is None or ctx.skills is None:
        return "No skills are configured for this run."
    if refresh:
        # The re-walk hits the filesystem — keep it off the event loop.
        await asyncio.to_thread(ctx.skills.refresh)
    skills = ctx.skills.all
    skill_filter = agent_ctx.skill_filter if agent_ctx is not None else None
    if skill_filter is not None:
        skills = skill_filter.apply(skills)
    rendered = render_available_skills_block(skills, include_license=True)
    if not rendered:
        return "No skills available."
    return f"{rendered}\n\n{LOAD_INSTRUCTION}"
