import json
from collections.abc import Sequence

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.util.types import Attributes, AttributeValue

from . import gen_ai
from .decorators import ATTR_SPAN_KIND, TRACER_NAME

# Set of LLM provider names used in OpenTelemetry attributes
# See https://opentelemetry.io/docs/specs/semconv/registry/attributes/gen-ai/#gen-ai-provider-name
LLM_PROVIDER_NAMES = {
    "anthropic",
    "aws.bedrock",
    "azure.ai.inference",
    "azure.ai.openai",
    "cohere",
    "deepseek",
    "gcp.gemini",
    "gcp.gen_ai",
    "gcp.vertex_ai",
    "groq",
    "ibm.watsonx.ai",
    "mistral_ai",
    "openai",
    "perplexity",
    "x_ai",
}

CLOUD_PROVIDERS_NAMES = {"metadata.google.internal"}

_IO_KEYS = (
    (gen_ai.INPUT_MESSAGES, "input.value", "input.mime_type"),
    (gen_ai.OUTPUT_MESSAGES, "output.value", "output.mime_type"),
)
_OPENINFERENCE_SPAN_KIND = "openinference.span.kind"


class NoopExporter(SpanExporter):
    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        del spans
        return SpanExportResult.SUCCESS


class FilteringExporter(SpanExporter):
    def __init__(
        self,
        inner: SpanExporter,
        llm_provider_blocklist: set[str] | None = None,
        attribute_filter: dict[str, set[str]] | None = None,
    ):
        self._inner = inner
        self._llm_provider_blocklist = llm_provider_blocklist or set()
        self._attribute_filter = attribute_filter or {}

    def _filter_based_on_llm_provider(self, attrs: Attributes) -> bool:
        attrs = attrs or {}
        provider = attrs.get(gen_ai.SYSTEM, "") or attrs.get(gen_ai.PROVIDER_NAME, "")
        return provider not in self._llm_provider_blocklist

    def _filter_based_on_attrs(self, attrs: Attributes) -> bool:
        attrs = attrs or {}
        for name, values in self._attribute_filter.items():
            attr_value = attrs.get(name, "")
            for pattern in values:
                if pattern in str(attr_value):
                    return False
        return True

    def export(self, spans: Sequence[ReadableSpan]):
        keep: list[ReadableSpan] = []
        for s in spans:
            # The blocklist is for provider instrumentation that duplicates a
            # call; grasp-agents' own chat spans are the call's record.
            own = (
                s.instrumentation_scope is not None
                and s.instrumentation_scope.name == TRACER_NAME
            )
            if self._filter_based_on_attrs(s.attributes) and (
                own or self._filter_based_on_llm_provider(s.attributes)
            ):
                keep.append(s)

        return SpanExportResult.SUCCESS if not keep else self._inner.export(keep)

    def shutdown(self):
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)


def _single_text(messages_json: AttributeValue | None) -> str | None:
    """The text of a one-message, one-text-part messages value, else None."""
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
    operation = attributes.get(gen_ai.OPERATION_NAME)
    if operation == gen_ai.CHAT:
        return span
    for messages_key, value_key, mime_type_key in _IO_KEYS:
        text = _single_text(attributes.get(messages_key))
        if text is not None and value_key not in attributes:
            del attributes[messages_key]
            attributes[value_key] = text
            # A value cut at the attribute length limit is no longer valid JSON.
            attributes[mime_type_key] = "text/plain"
    arguments = attributes.get(gen_ai.TOOL_CALL_ARGUMENTS)
    if arguments is not None and "input.value" not in attributes:
        attributes["input.value"] = arguments
        attributes["input.mime_type"] = "text/plain"
    if _OPENINFERENCE_SPAN_KIND not in attributes and (
        operation == gen_ai.INVOKE_WORKFLOW or attributes.get(ATTR_SPAN_KIND) == "task"
    ):
        attributes[_OPENINFERENCE_SPAN_KIND] = "CHAIN"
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


class PhoenixSpanExporter(SpanExporter):
    """
    Adds the OpenInference names Phoenix reads that the GenAI conventions
    lack, then exports to ``inner``:

    - a step span's one-text input or output message moves to
      ``input.value`` / ``output.value`` (``text/plain``), which Phoenix shows
      as the span's input and output and in Sessions;
    - a tool's ``gen_ai.tool.call.arguments`` is copied to ``input.value``;
    - workflow and task spans are marked ``CHAIN``.

    ``chat`` spans pass unchanged: Phoenix converts their GenAI names itself.
    """

    def __init__(self, inner: SpanExporter):
        self._inner = inner

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return self._inner.export([_add_phoenix_attributes(span) for span in spans])

    def shutdown(self):
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)


class LogScopeExporter(SpanExporter):
    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        for s in spans:
            scope = getattr(s, "instrumentation_scope", None)
            print(
                "SCOPE:",
                getattr(scope, "name", ""),
                "SPAN:",
                s.name,
                "ATTRS:",
                s.attributes,
            )
        return SpanExportResult.SUCCESS
