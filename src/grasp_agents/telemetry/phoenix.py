import json
import os
from collections.abc import Sequence
from logging import getLogger
from urllib.parse import urlsplit
from weakref import WeakKeyDictionary

from opentelemetry import trace as trace_api
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import (  # ruff: ignore[import-private-name]
    GEN_AI_INPUT_MESSAGES,
    GEN_AI_OPERATION_NAME,
    GEN_AI_OUTPUT_MESSAGES,
    GEN_AI_TOOL_CALL_ARGUMENTS,
)
from opentelemetry.util.types import AttributeValue

from . import gen_ai
from .exporters import CLOUD_PROVIDERS_NAMES, FilteringExporter
from .setup import init_tracing
from .tracing import ATTR_LLM_SETTINGS, ATTR_SPAN_KIND, SpanKind

logger = getLogger(__name__)

_attached_projects: WeakKeyDictionary[TracerProvider, str] = WeakKeyDictionary()

_MESSAGE_AND_VALUE_KEYS = (
    (GEN_AI_INPUT_MESSAGES, "input.value", "input.mime_type"),
    (GEN_AI_OUTPUT_MESSAGES, "output.value", "output.mime_type"),
)
_OPENINFERENCE_SPAN_KIND = "openinference.span.kind"
_LLM_INVOCATION_PARAMETERS = "llm.invocation_parameters"
_OPENINFERENCE_PROJECT_NAME = "openinference.project.name"
_PHOENIX_DEFAULT_PROJECT = "default"


def read_phoenix_project(provider: TracerProvider) -> str | None:
    project = provider.resource.attributes.get(_OPENINFERENCE_PROJECT_NAME)
    return str(project) if project else _attached_projects.get(provider)


def _resolve_project(provider: TracerProvider, project_name: str | None) -> str:
    attributes = provider.resource.attributes
    project = (
        attributes.get(_OPENINFERENCE_PROJECT_NAME)
        or project_name
        or attributes.get(SERVICE_NAME)
    )
    return str(project or _PHOENIX_DEFAULT_PROJECT)


def _origin(url: str) -> tuple[str, str | None, int | None]:
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    default = {"http": 80, "https": 443}.get(scheme)
    return scheme, parts.hostname, parts.port or default


def _phoenix_auth(endpoint: str) -> dict[str, str] | None:
    """
    The ``PHOENIX_API_KEY`` header for ``endpoint``, withheld when
    ``PHOENIX_BASE_URL`` names another server.
    """
    key = os.getenv("PHOENIX_API_KEY")
    if not key:
        return None
    base_url = os.getenv("PHOENIX_BASE_URL")
    if base_url and _origin(base_url) != _origin(endpoint):
        logger.warning(
            "Not sending PHOENIX_API_KEY to the collector: it is not on the "
            "PHOENIX_BASE_URL server"
        )
        return None
    return {"authorization": f"Bearer {key}"}


def _read_messages(messages_json: AttributeValue | None) -> list[gen_ai.Message]:
    if not isinstance(messages_json, str):
        return []
    try:
        return json.loads(messages_json)
    except ValueError:
        return []


def _read_single_text(messages: list[gen_ai.Message]) -> str | None:
    match messages:
        case [{"parts": [{"type": "text", "content": str() as text}]}]:
            return text
        case _:
            return None


def _to_message_text(message: gen_ai.Message) -> str:
    return "\n\n".join(
        _to_part_text(part) for part in message["parts"] if part["type"] != "reasoning"
    )


def _to_part_text(part: gen_ai.Part) -> str:
    match part:
        case {"type": "text", "content": text}:
            return text
        case {"type": "tool_call", "name": name, "arguments": arguments}:
            return f"{name}({arguments})"
        case {"type": "tool_call_response", "response": response}:
            return response
        case {"type": "blob", "modality": modality}:
            return f"[{modality}]"
        case _:
            return f"[{part['type']}]"


def _split_tool_result(message: gen_ai.Message) -> list[gen_ai.Message]:
    """
    Split a tool result from its images: Phoenix shows nothing else of a
    message with a tool result.
    """
    parts = message["parts"]
    shown_alone = [part for part in parts if part["type"] in {"blob", "text"}]
    others = [part for part in parts if part["type"] not in {"blob", "text"}]
    if not shown_alone or all(part["type"] != "tool_call_response" for part in others):
        return [message]
    return [{**message, "parts": others}, {**message, "parts": shown_alone}]


def _to_phoenix_span(span: ReadableSpan, project_name: str) -> ReadableSpan:
    attributes = dict(span.attributes or {})
    if attributes.get(GEN_AI_OPERATION_NAME) == gen_ai.CHAT:
        _add_chat_attributes(attributes)
    else:
        _add_step_attributes(attributes)
    return ReadableSpan(
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=Resource({_OPENINFERENCE_PROJECT_NAME: project_name}).merge(
            span.resource
        ),
        attributes=attributes,
        events=span.events,
        links=span.links,
        kind=span.kind,
        status=span.status,
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=span.instrumentation_scope,
    )


def _add_chat_attributes(attributes: dict[str, AttributeValue]) -> None:
    for messages_key, value_key, mime_type_key in _MESSAGE_AND_VALUE_KEYS:
        messages = _read_messages(attributes.get(messages_key))
        if messages:
            attributes[value_key] = _to_message_text(messages[-1])
            attributes[mime_type_key] = "text/plain"
        split_messages = [
            split for message in messages for split in _split_tool_result(message)
        ]
        if split_messages != messages:
            attributes[messages_key] = json.dumps(split_messages, ensure_ascii=False)
    settings = attributes.pop(ATTR_LLM_SETTINGS, None)
    if settings is not None:
        attributes[_LLM_INVOCATION_PARAMETERS] = settings


def _add_step_attributes(attributes: dict[str, AttributeValue]) -> None:
    for messages_key, value_key, mime_type_key in _MESSAGE_AND_VALUE_KEYS:
        text = _read_single_text(_read_messages(attributes.get(messages_key)))
        if text is not None and value_key not in attributes:
            del attributes[messages_key]
            attributes[value_key] = text
            attributes[mime_type_key] = "text/plain"
    arguments = attributes.get(GEN_AI_TOOL_CALL_ARGUMENTS)
    if arguments is not None and "input.value" not in attributes:
        attributes["input.value"] = arguments
        attributes["input.mime_type"] = "text/plain"
    if _OPENINFERENCE_SPAN_KIND not in attributes and (
        attributes.get(GEN_AI_OPERATION_NAME) == gen_ai.INVOKE_WORKFLOW
        or attributes.get(ATTR_SPAN_KIND) == SpanKind.TASK
    ):
        attributes[_OPENINFERENCE_SPAN_KIND] = "CHAIN"


class PhoenixSpanExporter(SpanExporter):
    def __init__(self, inner: SpanExporter, project_name: str):
        self._inner = inner
        self._project_name = project_name

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return self._inner.export(
            [_to_phoenix_span(span, self._project_name) for span in spans]
        )

    def shutdown(self):
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)


def init_phoenix(
    batch: bool = False,
    project_name: str | None = None,
    collector_endpoint: str | None = None,
) -> None:
    """
    Attach the Phoenix exporter to the tracer provider, sending spans to
    ``collector_endpoint`` (default ``$TELEMETRY_COLLECTOR_HTTP_ENDPOINT``) with
    ``$PHOENIX_API_KEY``, unless ``$PHOENIX_BASE_URL`` names another server.
    Spans go to the project the provider's ``openinference.project.name``
    resource attribute names, else ``project_name``, else its service name.
    Re-entry against the same provider is a no-op — the span processors would
    otherwise duplicate and double every exported span.
    """
    # Deferred: these need the optional grasp-agents[phoenix] extra.
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import (  # ruff: ignore[import-outside-top-level]
        OTLPSpanExporter,
    )
    from phoenix.otel import (  # ruff: ignore[import-outside-top-level]
        BatchSpanProcessor,
        SimpleSpanProcessor,
    )

    collector_endpoint = collector_endpoint or os.getenv(
        "TELEMETRY_COLLECTOR_HTTP_ENDPOINT"
    )

    if not collector_endpoint:
        logger.warning(
            "TELEMETRY_COLLECTOR_HTTP_ENDPOINT not set, cannot initialize Phoenix"
        )
        return

    # Ensure TracerProvider exists
    tracer_provider = trace_api.get_tracer_provider()
    if not isinstance(tracer_provider, TracerProvider):
        tracer_provider = (
            init_tracing(project_name=project_name) if project_name else init_tracing()
        )

    if tracer_provider in _attached_projects:
        logger.info("Phoenix already attached to this TracerProvider; skipping")
        return

    project = _resolve_project(tracer_provider, project_name)
    exporter = FilteringExporter(
        # The plain OTLP exporter: Phoenix's own adds the API key whatever
        # the endpoint.
        inner=PhoenixSpanExporter(
            OTLPSpanExporter(
                endpoint=collector_endpoint, headers=_phoenix_auth(collector_endpoint)
            ),
            project,
        ),
        attribute_filter={"http.url": CLOUD_PROVIDERS_NAMES},
    )
    if batch:
        span_processor = BatchSpanProcessor(span_exporter=exporter)
    else:
        span_processor = SimpleSpanProcessor(span_exporter=exporter)
    tracer_provider.add_span_processor(span_processor)
    _attached_projects[tracer_provider] = project
