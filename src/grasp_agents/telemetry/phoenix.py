import importlib
import os
from logging import getLogger
from urllib.parse import urlsplit
from weakref import WeakSet

from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.util.re import parse_env_headers

from .exporters import (
    CLOUD_PROVIDERS_NAMES,
    LLM_PROVIDER_NAMES,
    FilteringExporter,
    PhoenixSpanExporter,
)
from .setup import init_tracing

logger = getLogger(__name__)

_phoenix_attached: WeakSet[TracerProvider] = WeakSet()


def _instrument(tracer_provider: TracerProvider, module: str, cls_name: str) -> None:
    """
    Apply an OpenInference instrumentor if it (and the SDK it patches) is present.

    Provider instrumentors and their SDKs are optional extras, so a provider the
    app doesn't use is skipped rather than failing telemetry setup.
    """
    try:
        instrumentor_cls = getattr(importlib.import_module(module), cls_name)
        instrumentor_cls().instrument(tracer_provider=tracer_provider)
        logger.debug("Phoenix: instrumented %s", cls_name)
    except Exception:
        logger.debug("Phoenix: skipped %s (not installed)", cls_name, exc_info=True)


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


def init_phoenix(
    batch: bool = False,
    use_litellm_instr: bool = True,
    use_llm_provider_instr: bool = True,
    project_name: str = "grasp-agents",
    collector_endpoint: str | None = None,
) -> None:
    """
    Attach the Phoenix exporter (and provider instrumentors) to the tracer
    provider, sending spans to ``collector_endpoint`` (default
    ``$TELEMETRY_COLLECTOR_HTTP_ENDPOINT``) for the Phoenix project
    ``project_name``, with ``$PHOENIX_API_KEY`` unless ``$PHOENIX_BASE_URL``
    names another server. The instrumentors trace model calls made outside
    grasp-agents; its own calls are ``chat`` spans. Re-entry against the same
    provider is a no-op — the span processors would otherwise duplicate and
    double every exported span.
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

    # Use FilteringExporter to block LLM provider spans that are
    # already captured by OpenInference instrumentations
    blocklist: set[str] = (
        LLM_PROVIDER_NAMES if use_llm_provider_instr or use_litellm_instr else set()
    )
    headers = {
        # Given any headers, the OTLP exporter stops reading these itself.
        **parse_env_headers(
            os.getenv(
                "OTEL_EXPORTER_OTLP_TRACES_HEADERS",
                os.getenv("OTEL_EXPORTER_OTLP_HEADERS", ""),
            ),
            liberal=True,
        ),
        **(_phoenix_auth(collector_endpoint) or {}),
        "x-project-name": project_name,
    }
    exporter = FilteringExporter(
        inner=PhoenixSpanExporter(
            # The plain OTLP exporter: Phoenix's own adds the API key whatever
            # the endpoint.
            OTLPSpanExporter(endpoint=collector_endpoint, headers=headers)
        ),
        llm_provider_blocklist=blocklist,
        attribute_filter={"http.url": CLOUD_PROVIDERS_NAMES},
    )
    if batch:
        span_processor = BatchSpanProcessor(span_exporter=exporter)
    else:
        span_processor = SimpleSpanProcessor(span_exporter=exporter)
    tracer_provider.add_span_processor(span_processor)
    _phoenix_attached.add(tracer_provider)

    # Auto-instrument the provider SDKs with OpenInference instrumentors — one
    # per dedicated client (the openai one covers both the Responses and Chat
    # Completions APIs). Each is applied only if installed, so providers the app
    # doesn't use are skipped.
    if use_litellm_instr:
        _instrument(
            tracer_provider,
            "openinference.instrumentation.litellm",
            "LiteLLMInstrumentor",
        )
    if use_llm_provider_instr:
        for module, cls_name in (
            ("openinference.instrumentation.openai", "OpenAIInstrumentor"),
            ("openinference.instrumentation.anthropic", "AnthropicInstrumentor"),
            ("openinference.instrumentation.google_genai", "GoogleGenAIInstrumentor"),
        ):
            _instrument(tracer_provider, module, cls_name)
