from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, cast

from pydantic import BaseModel

from grasp_agents.types.content import (
    InputImage,
    InputPart,
    InputText,
    OutputMessageText,
)
from grasp_agents.types.items import (
    FunctionToolCallItem,
    FunctionToolOutputItem,
    InputItem,
    InputMessageItem,
    OutputItem,
    OutputMessageItem,
    ReasoningItem,
    WebSearchCallItem,
)
from grasp_agents.types.response import Response

if TYPE_CHECKING:
    from grasp_agents.tools.base import BaseTool

CHAT = "chat"
INVOKE_AGENT = "invoke_agent"
INVOKE_WORKFLOW = "invoke_workflow"
EXECUTE_TOOL = "execute_tool"
JSON_OUTPUT = "json"

_STANDARD_PROVIDER_NAMES = {
    "gemini": "gcp.gemini",
    "vertex": "gcp.vertex_ai",
    "vertex_ai": "gcp.vertex_ai",
    "bedrock": "aws.bedrock",
    "bedrock_mantle": "aws.bedrock",
    "azure": "azure.ai.openai",
    "mistral": "mistral_ai",
    "xai": "x_ai",
}

type Part = dict[str, Any]
type Message = dict[str, Any]


def to_standard_provider_name(provider: str | None) -> str:
    if provider is None:
        return ""
    return _STANDARD_PROVIDER_NAMES.get(provider, provider)


def read_reasoning_level(settings: Mapping[str, Any]) -> str | None:
    reasoning = settings.get("reasoning")
    if isinstance(reasoning, BaseModel):
        reasoning = reasoning.model_dump()
    if isinstance(reasoning, Mapping):
        return cast("Mapping[str, Any]", reasoning).get("effort")
    return settings.get("reasoning_effort")


def read_stop_sequences(settings: Mapping[str, Any]) -> list[str] | None:
    stop = settings.get("stop_sequences") or settings.get("stop")
    if isinstance(stop, str):
        return [stop]
    return stop


def to_tool_definitions(
    tools: Iterable["BaseTool[BaseModel, Any, Any]"],
) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.llm_in_type.model_json_schema(),
        }
        for tool in tools
    ]


def map_finish_reason(response: Response) -> str:
    if response.status == "incomplete":
        details = response.incomplete_details
        if details is None or details.reason is None:
            return "error"
        return "length" if details.reason == "max_output_tokens" else "content_filter"
    return "tool_call" if response.tool_call_items else "stop"


def to_input_messages(
    items: Iterable[InputItem],
) -> tuple[list[Part], list[Message]]:
    system_instructions: list[Part] = []
    messages: list[Message] = []
    for item in items:
        parts = _to_parts(item)
        if not parts:
            continue
        role = _read_role(item)
        if role in {"system", "developer"}:
            system_instructions.extend(parts)
        else:
            messages.append({"role": role, "parts": parts})
    return system_instructions, messages


def to_output_messages(response: Response) -> list[Message]:
    parts = [part for item in response.output for part in _to_parts(item)]
    return [
        {
            "role": "assistant",
            "parts": parts,
            "finish_reason": map_finish_reason(response),
        }
    ]


def to_text_messages(role: str, text: str) -> list[Message]:
    return [{"role": role, "parts": [{"type": "text", "content": text}]}]


def _read_role(item: InputItem | OutputItem) -> str:
    if isinstance(item, InputMessageItem):
        return item.role
    return "tool" if isinstance(item, FunctionToolOutputItem) else "assistant"


def _to_parts(item: InputItem | OutputItem) -> list[Part]:
    match item:
        case InputMessageItem():
            return [_to_input_part(part) for part in item.content]
        case OutputMessageItem():
            return [
                {
                    "type": "text",
                    "content": part.text
                    if isinstance(part, OutputMessageText)
                    else part.refusal,
                }
                for part in item.content
            ]
        case FunctionToolCallItem():
            return [
                {
                    "type": "tool_call",
                    "id": item.call_id,
                    "name": item.name,
                    "arguments": item.arguments,
                }
            ]
        case FunctionToolOutputItem():
            return [
                {
                    "type": "tool_call_response",
                    "id": item.call_id,
                    "response": item.text,
                },
                *[_to_input_part(part) for part in (*item.images, *item.files)],
            ]
        case ReasoningItem():
            text = item.summary_text or item.content_text
            return [{"type": "reasoning", "content": text}] if text else []
        case WebSearchCallItem():
            return [
                {
                    "type": "tool_call",
                    "id": item.id,
                    "name": "web_search",
                    "arguments": item.action.model_dump_json(),
                }
            ]
        case _:
            return []


def _to_input_part(part: InputPart) -> Part:
    match part:
        case InputText():
            return {"type": "text", "content": part.text}
        case InputImage(is_base64=True):
            return {
                "type": "blob",
                "modality": "image",
                "mime_type": part.mime_type,
                "content": part.to_str().partition(",")[2],
            }
        case _:
            return {"type": part.type}
