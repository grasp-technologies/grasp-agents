import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from grasp_agents.telemetry.exporters import FilteringExporter, PhoenixSpanExporter

_QUESTION = '[{"role": "user", "parts": [{"type": "text", "content": "question"}]}]'
_ANSWER = '[{"role": "assistant", "parts": [{"type": "text", "content": "answer"}]}]'
_CONVERSATION = (
    '[{"role": "user", "parts": [{"type": "text", "content": "hi"}]}, '
    '{"role": "assistant", "parts": [{"type": "text", "content": "hello"}]}]'
)


@pytest.mark.parametrize(
    ("span_attributes", "exported_attributes"),
    [
        pytest.param(
            {
                "grasp.span.kind": "task",
                "grasp.entity.name": "add_one",
                "gen_ai.input.messages": _QUESTION,
                "gen_ai.output.messages": _ANSWER,
            },
            {
                "grasp.span.kind": "task",
                "grasp.entity.name": "add_one",
                "input.value": "question",
                "input.mime_type": "text/plain",
                "output.value": "answer",
                "output.mime_type": "text/plain",
                "openinference.span.kind": "CHAIN",
            },
            id="task_messages_become_values",
        ),
        pytest.param(
            {
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": "writer",
                "gen_ai.input.messages": _QUESTION,
            },
            {
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": "writer",
                "input.value": "question",
                "input.mime_type": "text/plain",
            },
            id="agent_gets_no_kind",
        ),
        pytest.param(
            {
                "gen_ai.operation.name": "invoke_workflow",
                "gen_ai.agent.name": "pipeline",
                "gen_ai.input.messages": _CONVERSATION,
            },
            {
                "gen_ai.operation.name": "invoke_workflow",
                "gen_ai.agent.name": "pipeline",
                "gen_ai.input.messages": _CONVERSATION,
                "openinference.span.kind": "CHAIN",
            },
            id="workflow_conversation_stays_messages",
        ),
        pytest.param(
            {
                "gen_ai.operation.name": "chat",
                "gen_ai.input.messages": _QUESTION,
                "gen_ai.output.messages": _ANSWER,
            },
            {
                "gen_ai.operation.name": "chat",
                "gen_ai.input.messages": _QUESTION,
                "gen_ai.output.messages": _ANSWER,
            },
            id="chat_unchanged",
        ),
        pytest.param(
            {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "add",
                "gen_ai.tool.call.arguments": '{"a": 1}',
            },
            {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "add",
                "gen_ai.tool.call.arguments": '{"a": 1}',
                "input.value": '{"a": 1}',
                "input.mime_type": "text/plain",
            },
            id="tool_arguments_become_input_value",
        ),
        pytest.param(
            {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "add",
                "gen_ai.tool.call.arguments": '{"a": 1}',
                "input.value": "set by caller",
            },
            {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "add",
                "gen_ai.tool.call.arguments": '{"a": 1}',
                "input.value": "set by caller",
            },
            id="own_input_value_kept",
        ),
        pytest.param(
            {
                "grasp.span.kind": "task",
                "grasp.entity.name": "search",
                "openinference.span.kind": "RETRIEVER",
            },
            {
                "grasp.span.kind": "task",
                "grasp.entity.name": "search",
                "openinference.span.kind": "RETRIEVER",
            },
            id="own_kind_kept",
        ),
    ],
)
def test_phoenix_exporter_hands_on_spans_in_phoenix_form(
    span_attributes: dict[str, str], exported_attributes: dict[str, str]
) -> None:
    inner_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(
        SimpleSpanProcessor(PhoenixSpanExporter(inner_exporter))
    )

    tracer_provider.get_tracer("test").start_span(
        "run", attributes=span_attributes
    ).end()

    [exported_span] = inner_exporter.get_finished_spans()
    assert dict(exported_span.attributes or {}) == exported_attributes


def test_filtering_exporter_keeps_grasp_agents_spans_of_blocked_providers() -> None:
    inner_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(
        SimpleSpanProcessor(
            FilteringExporter(inner_exporter, llm_provider_blocklist={"openai"})
        )
    )

    for tracer_name in ("grasp_agents", "openinference.instrumentation.openai"):
        tracer_provider.get_tracer(tracer_name).start_span(
            "chat gpt-test", attributes={"gen_ai.provider.name": "openai"}
        ).end()

    exported_scopes = [
        span.instrumentation_scope.name
        for span in inner_exporter.get_finished_spans()
        if span.instrumentation_scope is not None
    ]
    assert exported_scopes == ["grasp_agents"]
