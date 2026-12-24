import http.server
import threading

import pytest
from opentelemetry import trace
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from grasp_agents.telemetry.phoenix import PhoenixSpanExporter, init_phoenix
from tests._helpers import TraceCollector

_QUESTION = '[{"role": "user", "parts": [{"type": "text", "content": "question"}]}]'
_ANSWER = '[{"role": "assistant", "parts": [{"type": "text", "content": "answer"}]}]'
_CONVERSATION = (
    '[{"role": "user", "parts": [{"type": "text", "content": "hi"}]}, '
    '{"role": "assistant", "parts": [{"type": "text", "content": "hello"}]}]'
)
_REASONING_AND_TOOL_CALL = (
    '[{"role": "assistant", "parts": ['
    '{"type": "reasoning", "content": "Use the tool."}, '
    '{"type": "tool_call", "id": "call_1", "name": "add", '
    '"arguments": "{\\"a\\": 1}"}]}]'
)
_TOOL_RESULT = (
    '[{"role": "tool", "parts": '
    '[{"type": "tool_call_response", "id": "call_1", "response": "3"}]}]'
)
_TEXT_AND_IMAGE = (
    '[{"role": "user", "parts": '
    '[{"type": "text", "content": "What is this?"}, {"type": "input_image"}]}]'
)
_TOOL_RESULT_WITH_IMAGES = (
    '[{"role": "tool", "parts": ['
    '{"type": "tool_call_response", "id": "call_1", "response": "21 °C"}, '
    '{"type": "input_file"}, '
    '{"type": "blob", "modality": "image", "mime_type": "image/png", '
    '"content": "AAAA"}, '
    '{"type": "text", "content": "[image/png, 200004 characters]"}]}]'
)
_TOOL_RESULT_THEN_IMAGES = (
    '[{"role": "tool", "parts": ['
    '{"type": "tool_call_response", "id": "call_1", "response": "21 °C"}, '
    '{"type": "input_file"}]}, '
    '{"role": "tool", "parts": ['
    '{"type": "blob", "modality": "image", "mime_type": "image/png", '
    '"content": "AAAA"}, '
    '{"type": "text", "content": "[image/png, 200004 characters]"}]}]'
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
                "gen_ai.workflow.name": "pipeline",
                "gen_ai.input.messages": _CONVERSATION,
            },
            {
                "gen_ai.operation.name": "invoke_workflow",
                "gen_ai.workflow.name": "pipeline",
                "gen_ai.input.messages": _CONVERSATION,
                "openinference.span.kind": "CHAIN",
            },
            id="workflow_conversation_stays_messages",
        ),
        pytest.param(
            {
                "gen_ai.operation.name": "chat",
                "gen_ai.input.messages": _CONVERSATION,
                "gen_ai.output.messages": _REASONING_AND_TOOL_CALL,
            },
            {
                "gen_ai.operation.name": "chat",
                "gen_ai.input.messages": _CONVERSATION,
                "gen_ai.output.messages": _REASONING_AND_TOOL_CALL,
                "input.value": "hello",
                "input.mime_type": "text/plain",
                "output.value": 'add({"a": 1})',
                "output.mime_type": "text/plain",
            },
            id="chat_last_message_and_tool_call_become_values",
        ),
        pytest.param(
            {
                "gen_ai.operation.name": "chat",
                "gen_ai.input.messages": _TOOL_RESULT,
                "gen_ai.output.messages": _ANSWER,
            },
            {
                "gen_ai.operation.name": "chat",
                "gen_ai.input.messages": _TOOL_RESULT,
                "gen_ai.output.messages": _ANSWER,
                "input.value": "3",
                "input.mime_type": "text/plain",
                "output.value": "answer",
                "output.mime_type": "text/plain",
            },
            id="chat_tool_result_and_answer_become_values",
        ),
        pytest.param(
            {
                "gen_ai.operation.name": "chat",
                "gen_ai.input.messages": _TEXT_AND_IMAGE,
            },
            {
                "gen_ai.operation.name": "chat",
                "gen_ai.input.messages": _TEXT_AND_IMAGE,
                "input.value": "What is this?\n\n[input_image]",
                "input.mime_type": "text/plain",
            },
            id="chat_message_parts_are_joined_and_image_is_named",
        ),
        pytest.param(
            {
                "gen_ai.operation.name": "chat",
                "gen_ai.input.messages": _TOOL_RESULT_WITH_IMAGES,
            },
            {
                "gen_ai.operation.name": "chat",
                "gen_ai.input.messages": _TOOL_RESULT_THEN_IMAGES,
                "input.value": (
                    "21 °C\n\n[input_file]\n\n[image]\n\n[image/png, 200004 characters]"
                ),
                "input.mime_type": "text/plain",
            },
            id="chat_tool_result_goes_apart_from_its_images",
        ),
        pytest.param(
            {
                "gen_ai.operation.name": "chat",
                "grasp.llm.settings": '{"temperature": 0.2}',
            },
            {
                "gen_ai.operation.name": "chat",
                "llm.invocation_parameters": '{"temperature": 0.2}',
            },
            id="chat_settings_become_invocation_parameters",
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
        SimpleSpanProcessor(PhoenixSpanExporter(inner_exporter, "agents-demo"))
    )

    tracer_provider.get_tracer("test").start_span(
        "run", attributes=span_attributes
    ).end()

    [exported_span] = inner_exporter.get_finished_spans()
    assert dict(exported_span.attributes or {}) == exported_attributes


@pytest.mark.parametrize(
    ("resource_attributes", "project_name", "exported_project"),
    [
        pytest.param(
            {
                "service.name": "checkout-api",
                "openinference.project.name": "checkout-agents",
            },
            "evals",
            "checkout-agents",
            id="resource_attribute",
        ),
        pytest.param(
            {"service.name": "checkout-api"}, "evals", "evals", id="project_name"
        ),
        pytest.param(
            {"service.name": "checkout-api"}, None, "checkout-api", id="service_name"
        ),
    ],
)
def test_init_phoenix_names_the_project_on_the_exported_spans(
    monkeypatch: pytest.MonkeyPatch,
    resource_attributes: dict[str, str],
    project_name: str | None,
    exported_project: str,
) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    tracer_provider = TracerProvider(resource=Resource(resource_attributes))
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: tracer_provider)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), TraceCollector)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        init_phoenix(
            project_name=project_name,
            collector_endpoint=f"http://127.0.0.1:{server.server_address[1]}/v1/traces",
        )
        tracer_provider.get_tracer("test").start_span("probe").end()
    finally:
        server.shutdown()

    export = ExportTraceServiceRequest.FromString(TraceCollector.received_bodies[-1])
    [resource_spans] = export.resource_spans
    exported_attributes = {
        attribute.key: attribute.value.string_value
        for attribute in resource_spans.resource.attributes
    }
    assert exported_attributes == {
        **resource_attributes,
        "openinference.project.name": exported_project,
    }
