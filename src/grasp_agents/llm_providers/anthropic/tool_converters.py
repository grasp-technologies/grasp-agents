"""Convert grasp-agents tool types → Anthropic API tool params."""

from __future__ import annotations

from typing import Any

from anthropic import transform_schema
from anthropic.types import (
    ToolChoiceAnyParam,
    ToolChoiceAutoParam,
    ToolChoiceNoneParam,
    ToolChoiceParam,
    ToolChoiceToolParam,
    ToolParam,
)
from pydantic import BaseModel

from grasp_agents.tools.base import BaseTool, NamedToolChoice, ToolChoice


def to_api_tool(
    tool: BaseTool[BaseModel, Any, Any],
    strict: bool | None = None,
    *,
    deferred: bool = False,
) -> ToolParam:
    # ``transform_schema`` rewrites the schema into the strict-compatible
    # subset (``additionalProperties: false`` everywhere; unsupported
    # keywords folded into descriptions) — only apply it when strict
    # mode is actually requested.
    param = ToolParam(
        name=tool.name,
        description=tool.description,
        input_schema=(
            transform_schema(tool.llm_in_type)
            if strict
            else tool.llm_in_type.model_json_schema()
        ),
    )
    if strict:
        param["strict"] = True
    if deferred:
        param["defer_loading"] = True
    return param


def to_api_tool_choice(tool_choice: ToolChoice) -> ToolChoiceParam:
    if isinstance(tool_choice, NamedToolChoice):
        return ToolChoiceToolParam(type="tool", name=tool_choice.name)
    if tool_choice == "auto":
        return ToolChoiceAutoParam(type="auto")
    if tool_choice == "required":
        return ToolChoiceAnyParam(type="any")
    if tool_choice == "none":
        return ToolChoiceNoneParam(type="none")
    return ToolChoiceAutoParam(type="auto")
