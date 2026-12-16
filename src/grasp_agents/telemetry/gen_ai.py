"""
OpenTelemetry GenAI semantic-convention names, and the convention's message
format for grasp-agents items.

See https://github.com/open-telemetry/semantic-conventions-genai.
"""

import json
import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any, cast

from opentelemetry.util.types import AttributeValue

from grasp_agents.types.content import InputText, OutputMessageText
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

OPERATION_NAME = "gen_ai.operation.name"
PROVIDER_NAME = "gen_ai.provider.name"
CONVERSATION_ID = "gen_ai.conversation.id"
AGENT_NAME = "gen_ai.agent.name"
TOOL_NAME = "gen_ai.tool.name"
TOOL_TYPE = "gen_ai.tool.type"
TOOL_CALL_ID = "gen_ai.tool.call.id"
TOOL_CALL_ARGUMENTS = "gen_ai.tool.call.arguments"
TOOL_CALL_RESULT = "gen_ai.tool.call.result"
SYSTEM_INSTRUCTIONS = "gen_ai.system_instructions"
INPUT_MESSAGES = "gen_ai.input.messages"
OUTPUT_MESSAGES = "gen_ai.output.messages"
REQUEST_MODEL = "gen_ai.request.model"
RESPONSE_MODEL = "gen_ai.response.model"
RESPONSE_ID = "gen_ai.response.id"
RESPONSE_FINISH_REASONS = "gen_ai.response.finish_reasons"
# The convention's earlier name for the provider, still sent by some instrumentors.
SYSTEM = "gen_ai.system"

CHAT = "chat"
INVOKE_AGENT = "invoke_agent"
INVOKE_WORKFLOW = "invoke_workflow"
EXECUTE_TOOL = "execute_tool"

_STANDARD_PROVIDER_NAMES = {
    "gemini": "gcp.gemini",
    "vertex": "gcp.vertex_ai",
    "bedrock": "aws.bedrock",
    "bedrock_mantle": "aws.bedrock",
    "azure": "azure.ai.openai",
}

_REQUEST_SETTINGS = (
    ("temperature", "gen_ai.request.temperature"),
    ("top_p", "gen_ai.request.top_p"),
    ("max_tokens", "gen_ai.request.max_tokens"),
    ("max_output_tokens", "gen_ai.request.max_tokens"),
    ("max_completion_tokens", "gen_ai.request.max_tokens"),
)

# Text fields that may be shortened to fit a value under the length limit.
_TEXT_KEYS = ("content", "arguments", "response")
# A shortened text keeps at least this much of its head and tail.
_MIN_SHORTENED_LENGTH = 200

type Part = dict[str, Any]
type Message = dict[str, Any]


def request_attributes(
    model: str, provider: str | None, settings: Mapping[str, Any]
) -> dict[str, AttributeValue]:
    attributes: dict[str, AttributeValue] = {
        OPERATION_NAME: CHAT,
        REQUEST_MODEL: model,
    }
    if provider:
        attributes[PROVIDER_NAME] = _STANDARD_PROVIDER_NAMES.get(provider, provider)
    for setting, attribute in _REQUEST_SETTINGS:
        value = settings.get(setting)
        if isinstance(value, (int, float)):
            attributes[attribute] = value
    level = settings.get("reasoning_effort")
    reasoning = settings.get("reasoning")
    if level is None and isinstance(reasoning, Mapping):
        level = cast("Mapping[str, Any]", reasoning).get("effort")
    if isinstance(level, str):
        attributes["gen_ai.request.reasoning.level"] = level
    return attributes


def response_attributes(response: Response) -> dict[str, AttributeValue]:
    attributes: dict[str, AttributeValue] = {
        RESPONSE_MODEL: response.model,
        RESPONSE_ID: response.id,
        RESPONSE_FINISH_REASONS: (_finish_reason(response),),
    }
    usage = response.usage
    if usage is not None:
        attributes["gen_ai.usage.input_tokens"] = usage.input_tokens
        attributes["gen_ai.usage.output_tokens"] = usage.output_tokens
        # The conventions record these only when non-zero.
        optional_counts = {
            "gen_ai.usage.cache_read.input_tokens": (
                usage.input_tokens_details.cached_tokens
            ),
            "gen_ai.usage.cache_write.input_tokens": (
                usage.input_tokens_details.cache_write_tokens
            ),
            "gen_ai.usage.reasoning.output_tokens": (
                usage.output_tokens_details.reasoning_tokens
            ),
        }
        attributes.update(
            {name: count for name, count in optional_counts.items() if count}
        )
    return attributes


def _finish_reason(response: Response) -> str:
    if response.status == "incomplete":
        details = response.incomplete_details
        if details is not None and details.reason == "content_filter":
            return "content_filter"
        return "length"
    return "tool_call" if response.tool_call_items else "stop"


def to_input_messages(
    items: Iterable[InputItem],
) -> tuple[list[Part], list[Message]]:
    """Split ``items`` into the system instructions and the other messages."""
    system_instructions: list[Part] = []
    messages: list[Message] = []
    for item in items:
        parts = _parts(item)
        if not parts:
            continue
        role = _role(item)
        if role in {"system", "developer"}:
            system_instructions.extend(parts)
        else:
            messages.append({"role": role, "parts": parts})
    return system_instructions, messages


def to_output_messages(response: Response) -> list[Message]:
    parts = [part for item in response.output for part in _parts(item)]
    return [
        {"role": "assistant", "parts": parts, "finish_reason": _finish_reason(response)}
    ]


def text_message(role: str, text: str) -> list[Message]:
    return [{"role": role, "parts": [{"type": "text", "content": text}]}]


def _role(item: InputItem | OutputItem) -> str:
    if isinstance(item, InputMessageItem):
        return item.role
    return "tool" if isinstance(item, FunctionToolOutputItem) else "assistant"


def _parts(item: InputItem | OutputItem) -> list[Part]:
    match item:
        case InputMessageItem():
            return [
                {"type": "text", "content": part.text}
                if isinstance(part, InputText)
                # Images and files are named, not copied: their bytes would
                # fill the attribute.
                else {"type": part.type}
                for part in item.content
            ]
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
                }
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


def attribute_length_limit() -> int | None:
    """The span attribute length limit set in the environment, if any."""
    try:
        limit = int(os.getenv("OTEL_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT") or 0)
    except ValueError:
        return None
    return limit if limit > 0 else None


def shorten_middle(text: str, limit: int) -> str:
    """
    Fit ``text`` within ``limit`` characters, keeping its head and its tail:
    the start and end of a prompt or response carry the most signal.
    """
    if limit <= 0 or len(text) <= limit:
        return text
    marker = f" …[{len(text) - limit} chars]… "
    keep = limit - len(marker)
    if keep <= 0:
        return text[:limit]
    head, tail = keep // 2, keep - keep // 2
    # The omitted count grows once head and tail are taken out; recompute the
    # marker so the result still fits within ``limit``.
    marker = f" …[{len(text) - head - tail} chars]… "
    keep = max(0, limit - len(marker))
    head, tail = keep // 2, keep - keep // 2
    return (text[:head] + marker + text[len(text) - tail :])[:limit]


def dump_within_limit(value: list[Any], limit: int | None) -> str:
    """
    Serialize messages or parts as JSON of at most ``limit`` characters.

    The result must stay valid JSON (a backend drops a value it cannot parse),
    so the longest texts lose their middle first, and every message stays.
    """
    dumped = _dump(value)
    if limit is None or len(dumped) <= limit:
        return dumped
    fields = list(_text_fields(value))
    while len(dumped) > limit and fields:
        part, key = max(fields, key=lambda field: len(field[0][field[1]]))
        target = len(part[key]) - (len(dumped) - limit)
        if target < _MIN_SHORTENED_LENGTH:
            part[key] = shorten_middle(part[key], _MIN_SHORTENED_LENGTH)
            fields.remove((part, key))
        else:
            part[key] = shorten_middle(part[key], target)
        dumped = _dump(value)
    # Too many messages to fit even shortened: cut the JSON itself, which a
    # backend may then fail to parse.
    return dumped if len(dumped) <= limit else shorten_middle(dumped, limit)


def _text_fields(value: Sequence[Any]) -> Iterator[tuple[Part, str]]:
    for element in value:
        for part in element.get("parts", [element]):
            for key in _TEXT_KEYS:
                if isinstance(part.get(key), str):
                    yield part, key


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)
