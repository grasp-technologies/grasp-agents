from collections.abc import Iterable, Mapping
from typing import Any

from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import (  # ruff: ignore[import-private-name]
    GEN_AI_OPERATION_NAME,
    GEN_AI_PROVIDER_NAME,
    GEN_AI_REQUEST_MAX_TOKENS,
    GEN_AI_REQUEST_MODEL,
    GEN_AI_REQUEST_TEMPERATURE,
    GEN_AI_REQUEST_TOP_P,
    GEN_AI_RESPONSE_FINISH_REASONS,
    GEN_AI_RESPONSE_ID,
    GEN_AI_RESPONSE_MODEL,
    GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS,
    GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
    GEN_AI_USAGE_INPUT_TOKENS,
    GEN_AI_USAGE_OUTPUT_TOKENS,
    GEN_AI_USAGE_REASONING_OUTPUT_TOKENS,
)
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
    ("temperature", GEN_AI_REQUEST_TEMPERATURE),
    ("top_p", GEN_AI_REQUEST_TOP_P),
    ("max_tokens", GEN_AI_REQUEST_MAX_TOKENS),
    ("max_output_tokens", GEN_AI_REQUEST_MAX_TOKENS),
    ("max_completion_tokens", GEN_AI_REQUEST_MAX_TOKENS),
)

type Part = dict[str, Any]
type Message = dict[str, Any]


def request_attributes(
    model: str, provider: str | None, settings: Mapping[str, Any]
) -> dict[str, AttributeValue]:
    attributes: dict[str, AttributeValue] = {
        GEN_AI_OPERATION_NAME: CHAT,
        GEN_AI_REQUEST_MODEL: model,
    }
    if provider:
        attributes[GEN_AI_PROVIDER_NAME] = _STANDARD_PROVIDER_NAMES.get(
            provider, provider
        )
    for setting, attribute in _REQUEST_SETTINGS:
        value = settings.get(setting)
        if isinstance(value, (int, float)):
            attributes[attribute] = value
    return attributes


def response_attributes(response: Response) -> dict[str, AttributeValue]:
    attributes: dict[str, AttributeValue] = {
        GEN_AI_RESPONSE_MODEL: response.model,
        GEN_AI_RESPONSE_ID: response.id,
        GEN_AI_RESPONSE_FINISH_REASONS: (_finish_reason(response),),
    }
    usage = response.usage
    if usage is not None:
        attributes[GEN_AI_USAGE_INPUT_TOKENS] = usage.input_tokens
        attributes[GEN_AI_USAGE_OUTPUT_TOKENS] = usage.output_tokens
        optional_counts = {
            GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS: (
                usage.input_tokens_details.cached_tokens
            ),
            GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS: (
                usage.input_tokens_details.cache_write_tokens
            ),
            GEN_AI_USAGE_REASONING_OUTPUT_TOKENS: (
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
