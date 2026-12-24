import json
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from functools import cache
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict

from opentelemetry.instrumentation.utils import (
    is_instrumentation_enabled,
    suppress_instrumentation,
)
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import (  # ruff: ignore[import-private-name]
    GEN_AI_INPUT_MESSAGES,
    GEN_AI_OUTPUT_MESSAGES,
    GEN_AI_SYSTEM_INSTRUCTIONS,
    GEN_AI_TOOL_DEFINITIONS,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import InferenceInvocation
from opentelemetry.util.genai.types import Error
from opentelemetry.util.genai.utils import fq_exception_type
from opentelemetry.util.types import AttributeValue
from pydantic import BaseModel, TypeAdapter
from pydantic_core import to_jsonable_python

from grasp_agents.types.items import InputItem
from grasp_agents.types.response import Response

from . import gen_ai
from .decorators import (
    ATTR_LLM_SETTINGS,
    TRACER_NAME,
    dump_with_truncated_texts,
    should_send_prompts,
    truncate_if_needed,
)

if TYPE_CHECKING:
    from grasp_agents.tools.base import BaseTool, ToolChoice

_RECORDED_SETTINGS = frozenset(
    {
        "cache_control",
        "context_management",
        "frequency_penalty",
        "include",
        "logprobs",
        "max_completion_tokens",
        "max_output_tokens",
        "max_tokens",
        "max_tool_calls",
        "media_resolution",
        "modalities",
        "output_config",
        "parallel_tool_calls",
        "presence_penalty",
        "prompt_cache_options",
        "prompt_cache_retention",
        "reasoning",
        "reasoning_effort",
        "response_format",
        "response_logprobs",
        "safety_settings",
        "seed",
        "service_tier",
        "stop",
        "stop_sequences",
        "store",
        "temperature",
        "text",
        "thinking",
        "thinking_config",
        "top_k",
        "top_logprobs",
        "top_p",
        "truncation",
        "verbosity",
    }
)


class ChatSpanAttributes(TypedDict):
    model: str
    provider: str | None
    settings: Mapping[str, Any]
    input_items: Sequence[InputItem]
    tools: "Mapping[str, BaseTool[BaseModel, Any, Any]] | None"
    tool_choice: "ToolChoice | None"
    output_schema: Any | None
    metadata: NotRequired[Mapping[str, AttributeValue]]


@cache
def _get_telemetry_handler() -> TelemetryHandler:
    return TelemetryHandler(instrumentation_scope_name=TRACER_NAME)


@contextmanager
def start_chat_span(
    attributes: ChatSpanAttributes, *, enabled: bool
) -> Generator[InferenceInvocation | None, None, None]:
    if not enabled or not is_instrumentation_enabled():
        yield None
        return
    invocation = _get_telemetry_handler().inference(
        gen_ai.to_standard_provider_name(attributes["provider"]),
        request_model=attributes["model"],
    )
    invocation.suspend()
    try:
        _record_chat_settings(invocation, attributes)
        _record_chat_content(invocation, attributes)
        invocation.attributes.update(attributes.get("metadata", {}))
        yield invocation
    except Exception as e:
        sdk_error = e.__cause__ if isinstance(e.__cause__, Exception) else e
        invocation.span.record_exception(sdk_error)
        invocation.fail(
            Error(
                message=f"{type(sdk_error).__name__}: {sdk_error}",
                type=fq_exception_type(sdk_error),
                exception=sdk_error,
            )
        )
        raise
    finally:
        invocation.stop()


def _record_chat_settings(
    invocation: InferenceInvocation, attributes: ChatSpanAttributes
) -> None:
    settings = attributes["settings"]
    invocation.temperature = settings.get("temperature")
    invocation.top_p = settings.get("top_p")
    invocation.top_k = settings.get("top_k")
    invocation.max_tokens = (
        settings.get("max_tokens")
        or settings.get("max_output_tokens")
        or settings.get("max_completion_tokens")
    )
    invocation.seed = settings.get("seed")
    invocation.frequency_penalty = settings.get("frequency_penalty")
    invocation.presence_penalty = settings.get("presence_penalty")
    invocation.stop_sequences = gen_ai.read_stop_sequences(settings)
    invocation.reasoning_level = gen_ai.read_reasoning_level(settings)
    if attributes["output_schema"] is not None:
        invocation.output_type = gen_ai.JSON_OUTPUT
    if invocation.span.is_recording():
        request_settings = _build_request_settings(attributes)
        invocation.attributes[ATTR_LLM_SETTINGS] = truncate_if_needed(
            json.dumps(
                to_jsonable_python(request_settings, fallback=str), ensure_ascii=False
            )
        )


def _build_request_settings(attributes: ChatSpanAttributes) -> dict[str, Any]:
    request_settings = {
        key: value
        for key, value in attributes["settings"].items()
        if key in _RECORDED_SETTINGS
    }
    if attributes["tool_choice"] is not None:
        request_settings["tool_choice"] = attributes["tool_choice"]
    if attributes["output_schema"] is not None:
        request_settings["output_schema"] = TypeAdapter(
            attributes["output_schema"]
        ).json_schema()
    return request_settings


def _record_chat_content(
    invocation: InferenceInvocation, attributes: ChatSpanAttributes
) -> None:
    if not invocation.span.is_recording() or not should_send_prompts():
        return
    system_instructions, messages = gen_ai.to_input_messages(attributes["input_items"])
    if system_instructions:
        invocation.attributes[GEN_AI_SYSTEM_INSTRUCTIONS] = dump_with_truncated_texts(
            system_instructions
        )
    invocation.attributes[GEN_AI_INPUT_MESSAGES] = dump_with_truncated_texts(messages)
    if attributes["tools"]:
        invocation.attributes[GEN_AI_TOOL_DEFINITIONS] = dump_with_truncated_texts(
            gen_ai.to_tool_definitions(attributes["tools"].values())
        )


@contextmanager
def activate_chat_span(
    invocation: InferenceInvocation | None,
) -> Generator[None, None, None]:
    if invocation is None:
        yield
        return
    with invocation.activate(), suppress_instrumentation():
        yield


def record_chat_chunk(invocation: InferenceInvocation | None) -> None:
    if invocation is not None:
        invocation.record_stream_chunk()


def record_chat_response(
    invocation: InferenceInvocation | None, response: Response
) -> None:
    if invocation is None:
        return
    invocation.response_model_name = response.model
    invocation.response_id = response.id
    invocation.finish_reasons = [gen_ai.map_finish_reason(response)]
    usage = response.usage
    if usage is not None:
        invocation.input_tokens = usage.input_tokens
        invocation.output_tokens = usage.output_tokens
        invocation.cache_read_input_tokens = (
            usage.input_tokens_details.cached_tokens or None
        )
        invocation.cache_write_input_tokens = (
            usage.input_tokens_details.cache_write_tokens or None
        )
        invocation.thinking_tokens = (
            usage.output_tokens_details.reasoning_tokens or None
        )
    if invocation.span.is_recording() and should_send_prompts():
        invocation.attributes[GEN_AI_OUTPUT_MESSAGES] = dump_with_truncated_texts(
            gen_ai.to_output_messages(response)
        )
