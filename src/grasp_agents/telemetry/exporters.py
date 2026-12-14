from collections.abc import Sequence

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.util.types import Attributes

from .decorators import ATTR_ENTITY_INPUT, ATTR_ENTITY_OUTPUT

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
    (ATTR_ENTITY_INPUT, "input.value", "input.mime_type"),
    (ATTR_ENTITY_OUTPUT, "output.value", "output.mime_type"),
)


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
        provider = attrs.get("gen_ai.system", "") or attrs.get(
            "gen_ai.provider.name", ""
        )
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
            if self._filter_based_on_attrs(
                s.attributes
            ) and self._filter_based_on_llm_provider(s.attributes):
                keep.append(s)

        return SpanExportResult.SUCCESS if not keep else self._inner.export(keep)

    def shutdown(self):
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)


def _move_entity_io_attributes(span: ReadableSpan) -> ReadableSpan:
    attributes = dict(span.attributes or {})
    moved = False
    for entity_key, value_key, mime_type_key in _IO_KEYS:
        if entity_key in attributes:
            attributes[value_key] = attributes.pop(entity_key)
            # A value cut at the attribute length limit is no longer valid JSON.
            attributes[mime_type_key] = "text/plain"
            moved = True
    if not moved:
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


class OpenInferenceIOExporter(SpanExporter):
    """
    Moves each span's ``grasp.entity.input`` / ``grasp.entity.output`` to
    OpenInference's ``input.value`` / ``output.value`` (as ``text/plain``), the
    keys Phoenix shows as a span's input and output. The inner exporter no
    longer receives the ``grasp.entity.*`` keys.
    """

    def __init__(self, inner: SpanExporter):
        self._inner = inner

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return self._inner.export([_move_entity_io_attributes(span) for span in spans])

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
