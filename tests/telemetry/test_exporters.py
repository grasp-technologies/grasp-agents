import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from grasp_agents.telemetry.exporters import OpenInferenceIOExporter


@pytest.mark.parametrize(
    ("span_attributes", "exported_attributes"),
    [
        pytest.param(
            {
                "grasp.entity.input": "question",
                "grasp.entity.output": "answer",
                "grasp.span.kind": "agent",
            },
            {
                "input.value": "question",
                "input.mime_type": "text/plain",
                "output.value": "answer",
                "output.mime_type": "text/plain",
                "grasp.span.kind": "agent",
            },
            id="grasp_entity_input_and_output",
        ),
        pytest.param(
            {
                "input.value": '{"messages": []}',
                "input.mime_type": "application/json",
                "llm.model_name": "model",
            },
            {
                "input.value": '{"messages": []}',
                "input.mime_type": "application/json",
                "llm.model_name": "model",
            },
            id="llm_span_with_own_input_value",
        ),
    ],
)
def test_inner_exporter_receives_openinference_io_attributes(
    span_attributes: dict[str, str], exported_attributes: dict[str, str]
) -> None:
    inner_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(
        SimpleSpanProcessor(OpenInferenceIOExporter(inner_exporter))
    )

    tracer_provider.get_tracer("test").start_span(
        "run", attributes=span_attributes
    ).end()

    [exported_span] = inner_exporter.get_finished_spans()
    assert dict(exported_span.attributes or {}) == exported_attributes
