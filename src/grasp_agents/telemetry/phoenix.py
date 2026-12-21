import json
import os
from collections.abc import Sequence
from logging import getLogger
from urllib.parse import urlsplit
from weakref import WeakSet

from opentelemetry import trace as trace_api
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
from .decorators import ATTR_LLM_SETTINGS, ATTR_SPAN_KIND
from .exporters import CLOUD_PROVIDERS_NAMES, FilteringExporter
from .setup import init_tracing, read_project_name

logger = getLogger(__name__)

_phoenix_attached: WeakSet[TracerProvider] = WeakSet()

_IO_KEYS = (
    (GEN_AI_INPUT_MESSAGES, "input.value", "input.mime_type"),
    (GEN_AI_OUTPUT_MESSAGES, "output.value", "output.mime_type"),
)
_OPENINFERENCE_SPAN_KIND = "openinference.span.kind"
_LLM_INVOCATION_PARAMETERS = "llm.invocation_parameters"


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


def _read_single_text(messages_json: AttributeValue | None) -> str | None:
    if not isinstance(messages_json, str):
        return None
    try:
        messages = json.loads(messages_json)
    except ValueError:
        return None
    match messages:
        case [{"parts": [{"type": "text", "content": str() as text}]}]:
            return text
        case _:
            return None


def _add_phoenix_attributes(span: ReadableSpan) -> ReadableSpan:
    attributes = dict(span.attributes or {})
    if attributes.get(GEN_AI_OPERATION_NAME) == gen_ai.CHAT:
        _add_chat_attributes(attributes)
    else:
        _add_step_attributes(attributes)
    if attributes == span.attributes:
        return span
    return ReadableSpan(
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=span.resource,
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
    settings = attributes.pop(ATTR_LLM_SETTINGS, None)
    if settings is not None:
        attributes[_LLM_INVOCATION_PARAMETERS] = settings


def _add_step_attributes(attributes: dict[str, AttributeValue]) -> None:
    for messages_key, value_key, mime_type_key in _IO_KEYS:
        text = _read_single_text(attributes.get(messages_key))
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
        or attributes.get(ATTR_SPAN_KIND) == "task"
    ):
        attributes[_OPENINFERENCE_SPAN_KIND] = "CHAIN"


class PhoenixSpanExporter(SpanExporter):
    def __init__(self, inner: SpanExporter):
        self._inner = inner

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return self._inner.export([_add_phoenix_attributes(span) for span in spans])

    def shutdown(self):
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)


def init_phoenix(
    batch: bool = False,
    project_name: str = "grasp-agents",
    collector_endpoint: str | None = None,
) -> None:
    """
    Attach the Phoenix exporter to the tracer provider, sending spans to
    ``collector_endpoint`` (default ``$TELEMETRY_COLLECTOR_HTTP_ENDPOINT``) with
    ``$PHOENIX_API_KEY``, unless ``$PHOENIX_BASE_URL`` names another server.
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
        tracer_provider = init_tracing(project_name=project_name)

    if tracer_provider in _phoenix_attached:
        logger.info("Phoenix already attached to this TracerProvider; skipping")
        return

    headers = {
        **(_phoenix_auth(collector_endpoint) or {}),
        "x-project-name": read_project_name(tracer_provider) or project_name,
    }
    exporter = FilteringExporter(
        # The plain OTLP exporter: Phoenix's own adds the API key whatever
        # the endpoint.
        inner=PhoenixSpanExporter(
            OTLPSpanExporter(endpoint=collector_endpoint, headers=headers)
        ),
        attribute_filter={"http.url": CLOUD_PROVIDERS_NAMES},
    )
    if batch:
        span_processor = BatchSpanProcessor(span_exporter=exporter)
    else:
        span_processor = SimpleSpanProcessor(span_exporter=exporter)
    tracer_provider.add_span_processor(span_processor)
    _phoenix_attached.add(tracer_provider)
