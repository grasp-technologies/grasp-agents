"""Tests for the tracing decorator system and telemetry setup."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar
from unittest.mock import patch

import pytest
from openai.types.responses.response import IncompleteDetails
from openai.types.shared import Reasoning
from opentelemetry import trace
from opentelemetry.instrumentation.utils import is_instrumentation_enabled
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from pydantic import BaseModel

from grasp_agents.agent.llm_agent import LLMAgent
from grasp_agents.durability import InMemoryCheckpointStore
from grasp_agents.file_backend import LocalFileBackend
from grasp_agents.llm.fallback_llm import FallbackLLM
from grasp_agents.llm_providers.litellm.lite_llm import LiteLLM
from grasp_agents.processors.processor import Processor
from grasp_agents.session_context import SessionContext
from grasp_agents.telemetry import (
    SessionSpanProcessor,
    SpanKind,
    derive_session_span_context,
    set_run_span_attributes,
    traced,
)
from grasp_agents.telemetry.tracing import (
    ATTR_ENTITY_NAME,
    ATTR_FAILED_ATTEMPTS,
    ATTR_SPAN_KIND,
    _resolve_run_span_context,
    _resolve_span_kind,
    _to_plain,
    truncate_if_needed,
)
from grasp_agents.tools.agent_tool import AgentTool
from grasp_agents.tools.file_edit import ReadTool
from grasp_agents.tools.function_tool import function_tool
from grasp_agents.types.content import (
    InputFile,
    InputImage,
    InputText,
    ReasoningSummary,
)
from grasp_agents.types.errors import ProcRunError
from grasp_agents.types.events import Event, ProcPayloadOutEvent
from grasp_agents.types.items import (
    FunctionToolCallItem,
    FunctionToolOutputItem,
    InputMessageItem,
    ReasoningItem,
)
from grasp_agents.types.llm_events import OutputItemDone, ResponseCompleted
from grasp_agents.types.packet import Packet
from grasp_agents.types.response import (
    InputTokensDetails,
    OutputTokensDetails,
    ResponseUsage,
)
from tests._helpers import (
    AddInput,
    AddTool,
    MockLLM,
    _make_agent_ctx,
    _text_response,
    _tool_call_response,
)
from tests.agent.test_context_window import _answer
from tests.llm.test_resilience import _NO_DELAY, LazyStreamCloudLLM

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from grasp_agents.llm.llm import LLM
    from grasp_agents.types.items import InputItem
    from grasp_agents.types.llm_events import LlmEvent
    from grasp_agents.types.response import Response

# ---------------------------------------------------------------------------
# Minimal in-memory span exporter (MemoryExporter removed in OTel 1.39)
# ---------------------------------------------------------------------------


class MemoryExporter(SpanExporter):
    def __init__(self) -> None:
        self._spans: list[ReadableSpan] = []

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self._spans.extend(spans)
        return SpanExportResult.SUCCESS

    def get_finished_spans(self) -> list[ReadableSpan]:
        return list(self._spans)

    def clear(self) -> None:
        self._spans.clear()

    def shutdown(self) -> None:
        self.clear()


# ---------------------------------------------------------------------------
# Module-level OTel setup (one provider for all tests, exporter cleared per test)
# ---------------------------------------------------------------------------

_exporter = MemoryExporter()
_provider = TracerProvider()
_provider.add_span_processor(SessionSpanProcessor())  # stamps session attrs
_provider.add_span_processor(SimpleSpanProcessor(_exporter))

# Reset the set-once guard so we can install our test provider.
# This is the same approach OTel's own test suite uses.
import opentelemetry.trace as _trace_mod

_trace_mod._TRACER_PROVIDER_SET_ONCE = _trace_mod.Once()  # type: ignore[attr-defined]
_trace_mod._TRACER_PROVIDER = None  # type: ignore[attr-defined]
trace.set_tracer_provider(_provider)


@pytest.fixture
def _clear_exporter() -> None:
    _exporter.clear()


pytestmark = pytest.mark.usefixtures("_clear_exporter")


# ========================================================================= #
#  Decorator correctness — sync function (the bug fix)                       #
# ========================================================================= #


class TestSyncFunction:
    def test_returns_value_not_generator(self) -> None:
        @traced(name="compute")
        def compute(x: int) -> int:
            return x + 1

        result = compute(5)
        assert result == 6
        assert not hasattr(result, "__next__"), "Must return value, not generator"

    def test_span_created(self) -> None:
        @traced(name="add_one")
        def add_one(x: int) -> int:
            return x + 1

        add_one(5)

        spans = _exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].name == "add_one.task"
        assert spans[0].attributes[ATTR_SPAN_KIND] == "task"
        assert spans[0].attributes[ATTR_ENTITY_NAME] == "add_one"

    def test_exception_propagates_and_sets_error_status(self) -> None:
        @traced(name="failing")
        def failing() -> None:
            raise ValueError("boom")

        with pytest.raises(ValueError, match="boom"):
            failing()

        spans = _exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].status.status_code == trace.StatusCode.ERROR


# ========================================================================= #
#  Decorator correctness — sync generator                                    #
# ========================================================================= #


class TestSyncGenerator:
    def test_yields_correctly(self) -> None:
        @traced(name="gen")
        def gen_items() -> Any:
            yield 1
            yield 2
            yield 3

        assert list(gen_items()) == [1, 2, 3]

    def test_span_captures_last_item(self) -> None:
        @traced(name="gen")
        def gen_items() -> Any:
            yield "a"
            yield "b"

        list(gen_items())

        spans = _exporter.get_finished_spans()
        assert len(spans) == 1
        # Output should be the last yielded item
        assert spans[0].attributes is not None
        output = spans[0].attributes.get("gen_ai.output.messages")
        assert output is not None
        assert "b" in str(output)


# ========================================================================= #
#  Decorator correctness — async function                                    #
# ========================================================================= #


class TestAsyncFunction:
    @pytest.mark.asyncio(loop_scope="function")
    async def test_returns_value(self) -> None:
        @traced(name="async_add")
        async def add(x: int) -> int:
            return x + 1

        assert await add(5) == 6

    @pytest.mark.asyncio(loop_scope="function")
    async def test_span_created(self) -> None:
        @traced(name="async_add")
        async def add(x: int) -> int:
            return x + 1

        await add(5)

        spans = _exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].name == "async_add.task"

    @pytest.mark.asyncio(loop_scope="function")
    async def test_exception_propagates(self) -> None:
        @traced(name="async_fail")
        async def fail() -> None:
            raise RuntimeError("async boom")

        with pytest.raises(RuntimeError, match="async boom"):
            await fail()

        spans = _exporter.get_finished_spans()
        assert spans[0].status.status_code == trace.StatusCode.ERROR


# ========================================================================= #
#  Decorator correctness — async generator                                   #
# ========================================================================= #


class TestAsyncGenerator:
    @pytest.mark.asyncio(loop_scope="function")
    async def test_yields_correctly(self) -> None:
        @traced(name="async_gen")
        async def gen() -> Any:
            yield 1
            yield 2
            yield 3

        assert [item async for item in gen()] == [1, 2, 3]

    @pytest.mark.asyncio(loop_scope="function")
    async def test_span_created(self) -> None:
        @traced(name="async_gen")
        async def gen() -> Any:
            yield 1

        [item async for item in gen()]

        spans = _exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].name == "async_gen.task"

    @pytest.mark.asyncio(loop_scope="function")
    async def test_exception_propagates(self) -> None:
        @traced(name="async_gen_fail")
        async def gen() -> Any:
            yield 1
            raise ValueError("gen boom")

        with pytest.raises(ValueError, match="gen boom"):
            async for _ in gen():
                pass

        spans = _exporter.get_finished_spans()
        assert spans[0].status.status_code == trace.StatusCode.ERROR


# ========================================================================= #
#  Dynamic span kind resolution via _span_kind                               #
# ========================================================================= #


class TestSpanKindResolution:
    @pytest.mark.asyncio(loop_scope="function")
    async def test_instance_span_kind_overrides_decorator(self) -> None:
        """A class with _span_kind = AGENT overrides @task's default TASK."""

        class MyAgent:
            _span_kind = SpanKind.AGENT
            name = "planner"
            tracing_enabled = True

            @traced(name="run", version=3)
            async def run(self) -> str:
                return "done"

        await MyAgent().run()

        attrs = _exporter.get_finished_spans()[0].attributes or {}
        assert attrs["gen_ai.operation.name"] == "invoke_agent"
        assert attrs["gen_ai.agent.name"] == "planner"
        assert attrs["gen_ai.agent.version"] == "3"
        assert "grasp.entity.version" not in attrs

    @pytest.mark.asyncio(loop_scope="function")
    async def test_falls_back_to_decorator_default(self) -> None:
        """Without _span_kind, the decorator's span_kind is used."""

        class Plain:
            name = "proc"
            tracing_enabled = True

            @traced(name="do_work", version=3, span_kind=SpanKind.WORKFLOW)
            async def do_work(self) -> str:
                return "ok"

        await Plain().do_work()

        attrs = _exporter.get_finished_spans()[0].attributes or {}
        assert attrs["gen_ai.operation.name"] == "invoke_workflow"
        assert attrs["gen_ai.workflow.name"] == "proc"
        assert "gen_ai.agent.name" not in attrs
        assert attrs["grasp.entity.version"] == 3

    def test_resolve_span_kind_helper(self) -> None:
        class WithKind:
            _span_kind = SpanKind.AGENT

        assert _resolve_span_kind(WithKind(), SpanKind.TASK) == SpanKind.AGENT
        assert _resolve_span_kind(None, SpanKind.TASK) == SpanKind.TASK
        assert _resolve_span_kind(object(), SpanKind.WORKFLOW) == SpanKind.WORKFLOW


# ========================================================================= #
#  tracing_enabled opt-out                                                   #
# ========================================================================= #


class TestTracingOptOut:
    @pytest.mark.asyncio(loop_scope="function")
    async def test_disabled_skips_span(self) -> None:
        class Disabled:
            tracing_enabled = False

            @traced(name="noop")
            async def run(self) -> str:
                return "done"

        result = await Disabled().run()
        assert result == "done"
        assert len(_exporter.get_finished_spans()) == 0

    def test_disabled_sync(self) -> None:
        class Disabled:
            tracing_enabled = False

            @traced(name="noop")
            def run(self) -> str:
                return "done"

        assert Disabled().run() == "done"
        assert len(_exporter.get_finished_spans()) == 0


# ========================================================================= #
#  tracing_enabled=False suppresses downstream auto-instrumentation          #
# ========================================================================= #


def _suppression_active() -> bool:
    """The switch OpenInference / OTel-contrib instrumentors check."""
    return not is_instrumentation_enabled()


class TestDisabledInstrumentationSuppression:
    """
    ``tracing_enabled=False`` must go fully dark: not just skip the grasp
    span, but mark OTel auto-instrumentation suppressed for the call's
    duration — otherwise a disabled agent's provider-SDK calls (OpenInference
    google-genai / anthropic / openai instrumentors) still surface as orphan
    traces in the backend.
    """

    @pytest.mark.asyncio(loop_scope="function")
    async def test_disabled_call_suppresses_all_four_wrapper_shapes(self) -> None:
        observed: list[bool] = []

        class Disabled:
            tracing_enabled = False

            @traced(name="noop_async")
            async def run_async(self) -> None:
                observed.append(_suppression_active())

            @traced(name="noop_async_gen")
            async def run_async_gen(self) -> AsyncIterator[int]:
                observed.append(_suppression_active())
                yield 1

            @traced(name="noop_sync")
            def run_sync(self) -> None:
                observed.append(_suppression_active())

            @traced(name="noop_sync_gen")
            def run_sync_gen(self) -> Iterator[int]:
                observed.append(_suppression_active())
                yield 1

        d = Disabled()
        await d.run_async()
        async for _ in d.run_async_gen():
            pass
        d.run_sync()
        for _ in d.run_sync_gen():
            pass

        assert observed == [True, True, True, True]
        # Detached once each call ends — later calls are not affected.
        assert _suppression_active() is False
        assert len(_exporter.get_finished_spans()) == 0

    @pytest.mark.asyncio(loop_scope="function")
    async def test_enabled_call_does_not_suppress(self) -> None:
        observed: list[bool] = []

        class Enabled:
            @traced(name="probe")
            async def run(self) -> None:
                observed.append(_suppression_active())

        await Enabled().run()

        assert observed == [False]
        assert len(_exporter.get_finished_spans()) == 1

    @pytest.mark.asyncio(loop_scope="function")
    async def test_nested_traced_call_inside_disabled_region_emits_no_span(
        self,
    ) -> None:
        class Inner:
            @traced(name="inner")
            async def run(self) -> str:
                return "ok"

        class Outer:
            tracing_enabled = False

            @traced(name="outer")
            async def run(self) -> str:
                return await Inner().run()

        assert await Outer().run() == "ok"
        assert len(_exporter.get_finished_spans()) == 0


# ========================================================================= #
#  Span attributes                                                           #
# ========================================================================= #


class TestSpanAttributes:
    @pytest.mark.asyncio(loop_scope="function")
    async def test_input_output_recorded(self) -> None:
        @traced(name="echo")
        async def echo(x: int) -> int:
            return x * 2

        await echo(5)

        attrs = _exporter.get_finished_spans()[0].attributes or {}
        input_messages = json.loads(str(attrs["gen_ai.input.messages"]))
        output_messages = json.loads(str(attrs["gen_ai.output.messages"]))
        input_text = input_messages[0]["parts"][0]["content"]
        output_text = output_messages[0]["parts"][0]["content"]
        assert input_messages == [
            {"role": "user", "parts": [{"type": "text", "content": input_text}]}
        ]
        assert output_messages == [
            {"role": "assistant", "parts": [{"type": "text", "content": output_text}]}
        ]
        assert json.loads(input_text) == {"args": [5], "kwargs": {}}
        assert json.loads(output_text) == 10

    @pytest.mark.asyncio(loop_scope="function")
    async def test_non_ascii_text_recorded_as_written(self) -> None:
        @traced(name="echo")
        async def echo(text: str) -> str:
            return text

        await echo("课程")

        spans = _exporter.get_finished_spans()
        attrs = spans[0].attributes or {}
        assert "课程" in str(attrs["gen_ai.input.messages"])
        assert "课程" in str(attrs["gen_ai.output.messages"])

    @pytest.mark.asyncio(loop_scope="function")
    async def test_step_spans_label_base64_images_and_files(self) -> None:
        class Attachments(BaseModel):
            image: InputImage
            file: InputFile

        @traced(name="sign", span_kind=SpanKind.TOOL)
        def sign(attachments: Attachments) -> Attachments:
            return attachments

        attachments = Attachments(
            image=InputImage.from_base64("AAAA", mime_type="image/png"),
            file=InputFile.from_base64("AAAA", filename="contract.pdf"),
        )
        sign(attachments)
        await Processor[Attachments, Attachments, None](name="review").run(
            in_args=attachments
        )

        spans = _exporter.get_finished_spans()
        tool_attrs = spans[0].attributes or {}
        run_span = _span_by_entity(spans, "processor")
        run_attrs = run_span.attributes or {}
        run_call = json.loads(str(run_attrs["grasp.entity.input"]))
        run_event = json.loads(str(run_attrs["grasp.entity.output"]))
        recorded_attachments = [
            json.loads(str(tool_attrs["gen_ai.tool.call.arguments"])),
            json.loads(str(tool_attrs["gen_ai.tool.call.result"])),
            run_call["kwargs"]["in_args"],
            run_event["data"]["payloads"][0],
            json.loads(_read_message_text(run_span, "gen_ai.input.messages")),
            json.loads(_read_message_text(run_span, "gen_ai.output.messages")),
        ]
        assert [
            (recorded["image"]["image_url"], recorded["file"]["file_data"])
            for recorded in recorded_attachments
        ] == [("[image/png, 4 characters]", "[file, 4 characters]")] * 6


# ========================================================================= #
#  Tool spans                                                                #
# ========================================================================= #


class TestToolSpan:
    @pytest.mark.parametrize("entry_point", ["run", "call", "run_stream_keyword"])
    @pytest.mark.asyncio(loop_scope="function")
    async def test_records_the_call(self, entry_point: str) -> None:
        tool = AddTool()
        agent_ctx = _make_agent_ctx().for_tool_call("call_7")
        if entry_point == "run":
            await tool.run(AddInput(a=1, b=2), exec_id="exec_1", agent_ctx=agent_ctx)
        elif entry_point == "call":
            await tool(a=1, b=2, exec_id="exec_1", agent_ctx=agent_ctx)
        else:
            async for _ in tool.run_stream(
                inp=AddInput(a=1, b=2), exec_id="exec_1", agent_ctx=agent_ctx
            ):
                pass

        (span,) = _exporter.get_finished_spans()
        attrs = span.attributes or {}
        assert attrs["gen_ai.operation.name"] == "execute_tool"
        assert attrs["gen_ai.tool.name"] == "add"
        assert attrs["gen_ai.tool.type"] == "function"
        assert attrs["gen_ai.tool.call.id"] == "call_7"
        assert json.loads(str(attrs["gen_ai.tool.call.arguments"])) == {"a": 1, "b": 2}
        if entry_point != "run_stream_keyword":
            assert json.loads(str(attrs["gen_ai.tool.call.result"])) == 3

    @pytest.mark.asyncio(loop_scope="function")
    async def test_records_an_input_named_path(self, tmp_path: Path) -> None:
        notes_file = tmp_path / "notes.md"
        notes_file.write_text("Buy milk.")
        ctx = SessionContext[Any](
            file_backend=LocalFileBackend(allowed_roots=[tmp_path])
        )

        await ReadTool()(path=str(notes_file), limit=5, ctx=ctx)

        (span,) = _exporter.get_finished_spans()
        arguments = str((span.attributes or {})["gen_ai.tool.call.arguments"])
        assert json.loads(arguments) == {"path": str(notes_file), "limit": 5}


# ========================================================================= #
#  Model-call (chat) spans                                                   #
# ========================================================================= #


@dataclass(frozen=True)
class _RecordingCloudLLM(LazyStreamCloudLLM):
    """
    An OpenAI-named CloudLLM serving ``served`` on both paths after
    ``fail_attempts`` raw SDK errors. Each fake SDK call records the current
    span id and whether instrumentation is suppressed.
    """

    _native_provider_name: ClassVar[str] = "openai"
    _cloud_platforms: ClassVar[frozenset[str]] = frozenset({"bedrock_mantle"})

    fail_attempts: int = 0
    served: Response = field(default_factory=lambda: _text_response("ok"))
    sdk_call_observations: list[tuple[int, bool]] = field(default_factory=list)

    def _observe_sdk_call(self) -> None:
        span_id = trace.get_current_span().get_span_context().span_id
        self.sdk_call_observations.append((span_id, _suppression_active()))

    async def _get_api_response(
        self,
        api_input: list[Any],
        *,
        api_tools: list[Any] | None = None,
        api_tool_choice: Any | None = None,
        api_output_schema: type | None = None,
        **api_llm_settings: Any,
    ) -> Any:
        self._observe_sdk_call()
        attempt = self.attempts
        object.__setattr__(self, "_attempts", attempt + 1)
        if attempt < self.fail_attempts:
            raise self.raw_error
        return self.served

    def _convert_api_response(self, raw: Any) -> Response:
        return raw

    async def _get_api_stream(
        self,
        api_input: list[Any],
        *,
        api_tools: list[Any] | None = None,
        api_tool_choice: Any | None = None,
        api_output_schema: type | None = None,
        **api_llm_settings: Any,
    ) -> AsyncIterator[Any]:
        self._observe_sdk_call()
        return await super()._get_api_stream(api_input)

    async def _convert_api_stream(
        self, api_stream: AsyncIterator[Any]
    ) -> AsyncIterator[LlmEvent]:
        async for _ in api_stream:
            self._observe_sdk_call()
            for index, item in enumerate(self.served.output):
                yield OutputItemDone(
                    item=item, output_index=index, sequence_number=index + 1
                )
            yield ResponseCompleted(
                response=self.served,
                sequence_number=len(self.served.output) + 1,
            )


_USER_INPUT: list[InputItem] = [InputMessageItem.from_text("What is 2+2?")]


async def _generate(
    llm: LLM, input_items: Sequence[InputItem], *, stream: bool, **settings: Any
) -> None:
    if stream:
        async for _ in llm.generate_response_stream(input_items, **settings):
            pass
    else:
        await llm.generate_response(input_items, **settings)


def _chat_spans() -> list[ReadableSpan]:
    return [
        s
        for s in _exporter.get_finished_spans()
        if (s.attributes or {}).get("gen_ai.operation.name") == "chat"
    ]


class TestChatSpan:
    @pytest.mark.parametrize("stream", [False, True], ids=["response", "stream"])
    @pytest.mark.asyncio(loop_scope="function")
    async def test_records_request_response_and_usage(self, stream: bool) -> None:
        served = _text_response("4").model_copy(
            update={
                "model": "gpt-test-2025-01-01",
                "id": "resp_1",
                "status": "completed",
                "usage": ResponseUsage(
                    input_tokens=100,
                    output_tokens=20,
                    total_tokens=120,
                    input_tokens_details=InputTokensDetails(
                        cached_tokens=30, cache_write_tokens=10
                    ),
                    output_tokens_details=OutputTokensDetails(reasoning_tokens=5),
                ),
            }
        )
        llm = _RecordingCloudLLM(
            model_name="gpt-test", llm_settings={"temperature": 0.2}, served=served
        )

        await _generate(
            llm,
            _USER_INPUT,
            stream=stream,
            top_p=0.9,
            max_output_tokens=256,
            seed=7,
            top_k=40,
            frequency_penalty=0.1,
            presence_penalty=0.2,
            stop_sequences=["END"],
        )

        (span,) = _chat_spans()
        assert span.name == "chat gpt-test"
        assert span.kind is trace.SpanKind.CLIENT
        assert span.instrumentation_scope is not None
        assert span.instrumentation_scope.name == "grasp_agents"
        expected = {
            "gen_ai.request.model": "gpt-test",
            "gen_ai.provider.name": "openai",
            "gen_ai.request.temperature": 0.2,
            "gen_ai.request.top_p": 0.9,
            "gen_ai.request.max_tokens": 256,
            "gen_ai.request.seed": 7,
            "gen_ai.request.top_k": 40,
            "gen_ai.request.frequency_penalty": 0.1,
            "gen_ai.request.presence_penalty": 0.2,
            "gen_ai.request.stop_sequences": ("END",),
            "gen_ai.request.stream": True if stream else None,
            "gen_ai.tool.definitions": None,
            "gen_ai.output.type": None,
            "gen_ai.response.model": "gpt-test-2025-01-01",
            "gen_ai.response.id": "resp_1",
            "gen_ai.response.finish_reasons": ("stop",),
            "gen_ai.usage.input_tokens": 100,
            "gen_ai.usage.output_tokens": 20,
            "gen_ai.usage.cache_read.input_tokens": 30,
            "gen_ai.usage.cache_write.input_tokens": 10,
            "gen_ai.usage.reasoning.output_tokens": 5,
        }
        attrs = span.attributes or {}
        assert {key: attrs.get(key) for key in expected} == expected
        if stream:
            assert float(attrs["gen_ai.response.time_to_first_chunk"]) >= 0
        else:
            assert "gen_ai.response.time_to_first_chunk" not in attrs

    @pytest.mark.asyncio(loop_scope="function")
    async def test_llm_that_is_not_a_cloud_llm_gets_a_span(self) -> None:
        await MockLLM(
            model_name="local-model", responses_queue=[_text_response("4")]
        ).generate_response(_USER_INPUT)

        (span,) = _chat_spans()
        assert span.name == "chat local-model"
        assert (span.attributes or {})["gen_ai.provider.name"] == ""

    @pytest.mark.asyncio(loop_scope="function")
    async def test_metadata_added_by_a_subclass_is_recorded(self) -> None:
        class LLMWithPromptVersion(_RecordingCloudLLM):
            def _build_chat_span_attributes(self, input, **call):
                attributes = super()._build_chat_span_attributes(input, **call)
                attributes["metadata"] = {"app.prompt.version": "v3"}
                return attributes

        await LLMWithPromptVersion(model_name="gpt-test").generate_response(_USER_INPUT)

        (span,) = _chat_spans()
        assert (span.attributes or {}).get("app.prompt.version") == "v3"

    @pytest.mark.parametrize(
        ("stop", "stop_sequences"),
        [
            pytest.param("END", ("END",), id="one_string"),
            pytest.param(["END", "DONE"], ("END", "DONE"), id="list"),
        ],
    )
    @pytest.mark.asyncio(loop_scope="function")
    async def test_records_openai_stop_as_stop_sequences(
        self, stop: str | list[str], stop_sequences: tuple[str, ...]
    ) -> None:
        await _RecordingCloudLLM(model_name="gpt-test").generate_response(
            _USER_INPUT, stop=stop
        )

        (span,) = _chat_spans()
        attrs = span.attributes or {}
        assert attrs["gen_ai.request.stop_sequences"] == stop_sequences

    @pytest.mark.parametrize("stream", [False, True], ids=["response", "stream"])
    @pytest.mark.asyncio(loop_scope="function")
    async def test_records_tool_definitions_and_output_type(self, stream: bool) -> None:
        llm = _RecordingCloudLLM(
            model_name="gpt-test",
            apply_output_schema_via_provider=True,
            served=_text_response('{"a": 2, "b": 2}'),
        )

        await _generate(
            llm,
            _USER_INPUT,
            stream=stream,
            tools={"add": AddTool()},
            output_schema=AddInput,
        )

        (span,) = _chat_spans()
        attrs = span.attributes or {}
        assert json.loads(str(attrs["gen_ai.tool.definitions"])) == [
            {
                "type": "function",
                "name": "add",
                "description": "Add two integers and return their sum.",
                "parameters": AddInput.model_json_schema(),
            }
        ]
        assert attrs["gen_ai.output.type"] == "json"

    @pytest.mark.asyncio(loop_scope="function")
    async def test_tool_schema_that_looks_like_an_image_is_recorded_unchanged(
        self,
    ) -> None:
        readme = {"type": "blob", "path": "README.md"}

        @function_tool
        def read_file(source: dict[str, str] = readme) -> str:
            return source["path"]

        await _RecordingCloudLLM(model_name="gpt-test").generate_response(
            _USER_INPUT, tools={"read_file": read_file}
        )

        (span,) = _chat_spans()
        (definition,) = json.loads(
            str((span.attributes or {})["gen_ai.tool.definitions"])
        )
        assert definition["parameters"]["properties"]["source"]["default"] == {
            "type": "blob",
            "path": "README.md",
        }

    @pytest.mark.asyncio(loop_scope="function")
    async def test_records_only_known_safe_settings_as_one_json(self) -> None:
        llm = _RecordingCloudLLM(
            model_name="gpt-test",
            llm_settings={
                "temperature": 0.2,
                "top_p": 0.5,
                "reasoning": Reasoning(effort="high"),
                "user": "ada@example.com",
                "extra_headers": {"Authorization": "Bearer secret"},
                "extra_body": {"token": "secret"},
                "api_key": "secret",
            },
            apply_output_schema_via_provider=True,
            served=_text_response('{"a": 2, "b": 2}'),
        )

        await llm.generate_response(
            _USER_INPUT, top_p=0.9, tool_choice="required", output_schema=AddInput
        )

        (span,) = _chat_spans()
        settings = json.loads(str((span.attributes or {})["grasp.llm.settings"]))
        assert settings.pop("reasoning")["effort"] == "high"
        assert settings == {
            "temperature": 0.2,
            "top_p": 0.9,
            "tool_choice": "required",
            "output_schema": AddInput.model_json_schema(),
        }

    @pytest.mark.asyncio(loop_scope="function")
    async def test_settings_keep_every_key_of_the_output_schema(self) -> None:
        class SurveyAnswers(BaseModel):
            responses: list[str]

        await _RecordingCloudLLM(
            model_name="gpt-test",
            apply_output_schema_via_provider=True,
            served=_text_response('{"responses": ["yes"]}'),
        ).generate_response(_USER_INPUT, output_schema=SurveyAnswers)

        (span,) = _chat_spans()
        settings = json.loads(str((span.attributes or {})["grasp.llm.settings"]))
        assert settings["output_schema"] == SurveyAnswers.model_json_schema()

    @pytest.mark.parametrize(
        "llm",
        [
            pytest.param(_RecordingCloudLLM(model_name="gpt-test"), id="cloud_llm"),
            pytest.param(MockLLM(responses_queue=[_text_response("4")]), id="own_llm"),
        ],
    )
    @pytest.mark.asyncio(loop_scope="function")
    async def test_output_schema_not_sent_to_the_provider_is_not_recorded(
        self, llm: LLM
    ) -> None:
        await llm.generate_response(_USER_INPUT, output_schema=str)

        (span,) = _chat_spans()
        attrs = span.attributes or {}
        assert "gen_ai.output.type" not in attrs
        assert "output_schema" not in json.loads(str(attrs["grasp.llm.settings"]))

    @pytest.mark.parametrize(
        ("llm_settings", "call_settings"),
        [
            pytest.param(
                {"reasoning_effort": "high"}, {}, id="chat_completions_in_llm_settings"
            ),
            pytest.param(
                {}, {"reasoning": {"effort": "high"}}, id="responses_dict_per_call"
            ),
            pytest.param(
                {"reasoning": Reasoning(effort="high")},
                {},
                id="responses_object_in_llm_settings",
            ),
        ],
    )
    @pytest.mark.asyncio(loop_scope="function")
    async def test_records_requested_reasoning_level(
        self, llm_settings: dict[str, Any], call_settings: dict[str, Any]
    ) -> None:
        llm = _RecordingCloudLLM(model_name="gpt-test", llm_settings=llm_settings)

        await llm.generate_response(_USER_INPUT, **call_settings)

        (span,) = _chat_spans()
        assert (span.attributes or {}).get("gen_ai.request.reasoning.level") == "high"

    @pytest.mark.parametrize(
        ("endpoint", "provider_name"),
        [
            pytest.param(
                {"platform": "bedrock_mantle"}, "aws.bedrock", id="mapped_platform"
            ),
            pytest.param(
                {
                    "api_provider": {
                        "name": "together",
                        "base_url": "https://api.together.test",
                        "api_key": None,
                    }
                },
                "together",
                id="unmapped_name",
            ),
        ],
    )
    @pytest.mark.asyncio(loop_scope="function")
    async def test_provider_name_uses_the_standard_value(
        self, endpoint: dict[str, Any], provider_name: str
    ) -> None:
        await _RecordingCloudLLM(model_name="gpt-test", **endpoint).generate_response(
            _USER_INPUT
        )

        (span,) = _chat_spans()
        assert (span.attributes or {})["gen_ai.provider.name"] == provider_name

    @pytest.mark.asyncio(loop_scope="function")
    async def test_litellm_provider_names_use_the_standard_values(self) -> None:
        for model_name in (
            "vertex_ai/gemini-2.5-flash",
            "mistral/mistral-small-latest",
            "xai/grok-3-mini",
        ):
            await LiteLLM(model_name=model_name, mock_response="4").generate_response(
                _USER_INPUT
            )

        provider_names = [
            (span.attributes or {})["gen_ai.provider.name"] for span in _chat_spans()
        ]
        assert provider_names == ["gcp.vertex_ai", "mistral_ai", "x_ai"]

    @pytest.mark.parametrize(
        ("served", "finish_reasons"),
        [
            pytest.param(
                _tool_call_response("add", '{"a": 1, "b": 2}', "call_1"),
                ("tool_call",),
                id="tool_call",
            ),
            pytest.param(
                _text_response("cut").model_copy(
                    update={
                        "status": "incomplete",
                        "incomplete_details": IncompleteDetails(
                            reason="max_output_tokens"
                        ),
                    }
                ),
                ("length",),
                id="length",
            ),
            pytest.param(
                _text_response("cut").model_copy(
                    update={
                        "status": "incomplete",
                        "incomplete_details": IncompleteDetails(),
                    }
                ),
                ("error",),
                id="incomplete_without_a_reason",
            ),
        ],
    )
    @pytest.mark.asyncio(loop_scope="function")
    async def test_finish_reason_follows_the_response(
        self, served: Response, finish_reasons: tuple[str, ...]
    ) -> None:
        await _RecordingCloudLLM(
            model_name="gpt-test", served=served
        ).generate_response(_USER_INPUT)

        (span,) = _chat_spans()
        attrs = span.attributes or {}
        assert attrs["gen_ai.response.finish_reasons"] == finish_reasons

    @pytest.mark.asyncio(loop_scope="function")
    async def test_records_messages_in_genai_format(self) -> None:
        """
        System text goes apart, each input item is one message, and one output
        message holds every output part in order.
        """
        served = _text_response("unused").model_copy(
            update={
                "status": "completed",
                "output": [
                    ReasoningItem(summary=[ReasoningSummary(text="Add 4 and 0.")]),
                    _answer("Checking once more."),
                    FunctionToolCallItem(
                        call_id="call_2", name="add", arguments='{"a": 4, "b": 0}'
                    ),
                ],
            }
        )
        input_items: list[InputItem] = [
            InputMessageItem.from_text("Be brief.", role="system"),
            InputMessageItem(
                role="user",
                content=[
                    InputText(text="What is 2+2?"),
                    InputImage.from_base64("AAAA", mime_type="image/png"),
                    InputText(text="The sum is on the picture."),
                    InputImage.from_url("https://example.com/sum.png"),
                ],
            ),
            ReasoningItem(summary=[ReasoningSummary(text="Use the add tool.")]),
            _answer("Let me add."),
            FunctionToolCallItem(
                call_id="call_1", name="add", arguments='{"a": 2, "b": 2}'
            ),
            FunctionToolOutputItem(
                call_id="call_1",
                output=[
                    InputImage.from_base64("BBBB", mime_type="image/png"),
                    InputText(text="4"),
                    InputFile.from_url("https://example.com/sum.pdf"),
                ],
            ),
        ]

        await _RecordingCloudLLM(
            model_name="gpt-test", served=served
        ).generate_response(input_items)

        (span,) = _chat_spans()
        attrs = span.attributes or {}
        assert json.loads(str(attrs["gen_ai.system_instructions"])) == [
            {"type": "text", "content": "Be brief."}
        ]
        assert json.loads(str(attrs["gen_ai.input.messages"])) == [
            {
                "role": "user",
                "parts": [
                    {"type": "text", "content": "What is 2+2?"},
                    {
                        "type": "blob",
                        "modality": "image",
                        "mime_type": "image/png",
                        "content": "AAAA",
                    },
                    {"type": "text", "content": "The sum is on the picture."},
                    {"type": "input_image"},
                ],
            },
            {
                "role": "assistant",
                "parts": [{"type": "reasoning", "content": "Use the add tool."}],
            },
            {
                "role": "assistant",
                "parts": [{"type": "text", "content": "Let me add."}],
            },
            {
                "role": "assistant",
                "parts": [
                    {
                        "type": "tool_call",
                        "id": "call_1",
                        "name": "add",
                        "arguments": '{"a": 2, "b": 2}',
                    }
                ],
            },
            {
                "role": "tool",
                "parts": [
                    {"type": "tool_call_response", "id": "call_1", "response": "4"},
                    {
                        "type": "blob",
                        "modality": "image",
                        "mime_type": "image/png",
                        "content": "BBBB",
                    },
                    {"type": "input_file"},
                ],
            },
        ]
        assert json.loads(str(attrs["gen_ai.output.messages"])) == [
            {
                "role": "assistant",
                "parts": [
                    {"type": "reasoning", "content": "Add 4 and 0."},
                    {"type": "text", "content": "Checking once more."},
                    {
                        "type": "tool_call",
                        "id": "call_2",
                        "name": "add",
                        "arguments": '{"a": 4, "b": 0}',
                    },
                ],
                "finish_reason": "tool_call",
            }
        ]

    @pytest.mark.asyncio(loop_scope="function")
    async def test_length_limit_applies_to_each_recorded_text_on_its_own(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GRASP_TRACE_TEXT_LIMIT", "400")
        long_text = "HEAD" + "x" * 3000 + "TAIL"
        short_texts = [f"answer {index} " + "y" * 300 for index in range(5)]

        await _RecordingCloudLLM(
            model_name="gpt-test",
            served=_tool_call_response("add", long_text, "call_2"),
        ).generate_response(
            [
                InputMessageItem.from_text(long_text),
                *[_answer(short_text) for short_text in short_texts],
                FunctionToolOutputItem(call_id="call_1", output=long_text),
            ]
        )

        (span,) = _chat_spans()
        attrs = span.attributes or {}
        input_messages = json.loads(str(attrs["gen_ai.input.messages"]))
        output_messages = json.loads(str(attrs["gen_ai.output.messages"]))
        input_parts = [message["parts"][0] for message in input_messages]
        assert [part.get("content") for part in input_parts[1:-1]] == short_texts
        for shortened_text in (
            input_parts[0]["content"],
            input_parts[-1]["response"],
            output_messages[0]["parts"][0]["arguments"],
        ):
            assert len(shortened_text) <= 400
            assert shortened_text.startswith("HEAD")
            assert shortened_text.endswith("TAIL")

    @pytest.mark.parametrize(
        ("limit_setting", "longest_kept", "longer_image_label"),
        [
            pytest.param({}, 200_000, "[image/png, 200004 characters]", id="default"),
            pytest.param(
                {"GRASP_TRACE_IMAGE_LIMIT": "1000"},
                1_000,
                "[image/png, 1004 characters]",
                id="own_limit",
            ),
        ],
    )
    @pytest.mark.asyncio(loop_scope="function")
    async def test_image_is_recorded_whole_or_named(
        self,
        monkeypatch: pytest.MonkeyPatch,
        limit_setting: dict[str, str],
        longest_kept: int,
        longer_image_label: str,
    ) -> None:
        monkeypatch.setenv("GRASP_TRACE_TEXT_LIMIT", "100")
        for name, value in limit_setting.items():
            monkeypatch.setenv(name, value)
        images = [
            InputImage.from_base64("A" * length, mime_type="image/png")
            for length in (longest_kept, longest_kept + 4)
        ]

        await _RecordingCloudLLM(model_name="gpt-test").generate_response(
            [InputMessageItem(role="user", content=images)]
        )

        (span,) = _chat_spans()
        (message,) = json.loads(str((span.attributes or {})["gen_ai.input.messages"]))
        assert message["parts"] == [
            {
                "type": "blob",
                "modality": "image",
                "mime_type": "image/png",
                "content": "A" * longest_kept,
            },
            {"type": "text", "content": longer_image_label},
        ]

    @pytest.mark.parametrize("stream", [False, True], ids=["response", "stream"])
    @pytest.mark.asyncio(loop_scope="function")
    async def test_each_attempt_gets_its_own_span(self, stream: bool) -> None:
        """A failed attempt's span is red with the raw SDK error, not the mapped one."""
        llm = _RecordingCloudLLM(
            model_name="gpt-test", fail_attempts=1, retry_policy=_NO_DELAY
        )

        await _generate(llm, _USER_INPUT, stream=stream)

        failed, retried = _chat_spans()
        assert failed.status.status_code is trace.StatusCode.ERROR
        assert (failed.status.description or "").startswith("RateLimitError")
        assert _exception_events(failed)
        assert retried.status.status_code is not trace.StatusCode.ERROR

    @pytest.mark.parametrize("stream", [False, True], ids=["response", "stream"])
    @pytest.mark.asyncio(loop_scope="function")
    async def test_fallback_llm_leaves_the_spans_to_its_members(
        self, stream: bool
    ) -> None:
        primary = _RecordingCloudLLM(
            model_name="gpt-primary", fail_attempts=3, retry_policy=_NO_DELAY
        )
        fallback = _RecordingCloudLLM(model_name="gpt-fallback")

        await _generate(
            FallbackLLM(primary=primary, fallbacks=(fallback,)),
            _USER_INPUT,
            stream=stream,
        )

        recorded = [
            (span.name, span.status.status_code is trace.StatusCode.ERROR)
            for span in _exporter.get_finished_spans()
        ]
        assert recorded == [
            ("chat gpt-primary", True),
            ("chat gpt-primary", True),
            ("chat gpt-primary", True),
            ("chat gpt-fallback", False),
        ]

    @pytest.mark.parametrize("stream", [False, True], ids=["response", "stream"])
    @pytest.mark.asyncio(loop_scope="function")
    async def test_sdk_call_runs_under_the_chat_span_suppressed(
        self, stream: bool
    ) -> None:
        llm = _RecordingCloudLLM(model_name="gpt-test")

        await _generate(llm, _USER_INPUT, stream=stream)

        (span,) = _chat_spans()
        assert llm.sdk_call_observations
        assert set(llm.sdk_call_observations) == {(span.context.span_id, True)}

    @pytest.mark.asyncio(loop_scope="function")
    async def test_stream_consumer_runs_outside_the_chat_span(self) -> None:
        @traced(name="handle_event")
        def handle_event() -> None:
            pass

        events = 0
        async for _ in _RecordingCloudLLM(
            model_name="gpt-test"
        ).generate_response_stream(_USER_INPUT):
            handle_event()
            events += 1

        (chat_span,) = _chat_spans()
        handler_spans = [
            s for s in _exporter.get_finished_spans() if s.name == "handle_event.task"
        ]
        assert len(handler_spans) == events
        assert all(
            s.parent is None or s.parent.span_id != chat_span.context.span_id
            for s in handler_spans
        )


# ========================================================================= #
#  Span naming                                                               #
# ========================================================================= #


class TestSpanNaming:
    def test_standalone_function_name(self) -> None:
        @traced(name="compute")
        def compute() -> int:
            return 1

        compute()
        assert _exporter.get_finished_spans()[0].name == "compute.task"

    def test_workflow_name(self) -> None:
        @traced(name="pipeline", span_kind=SpanKind.WORKFLOW)
        def pipeline() -> int:
            return 1

        pipeline()
        assert _exporter.get_finished_spans()[0].name == "pipeline.workflow"

    @pytest.mark.asyncio(loop_scope="function")
    async def test_method_uses_instance_name(self) -> None:
        class MyTool:
            name = "search"
            tracing_enabled = True
            _span_kind = SpanKind.TOOL

            @traced(name="execute")
            async def execute(self) -> str:
                return "found"

        await MyTool().execute()

        # TOOL kind reads instance.name
        assert _exporter.get_finished_spans()[0].name == "search.execute"

    @pytest.mark.asyncio(loop_scope="function")
    async def test_exec_id_suffix(self) -> None:
        class MyAgent:
            name = "writer"
            tracing_enabled = True
            _span_kind = SpanKind.AGENT

            @traced(name="run")
            async def run(self, exec_id: str = "") -> str:
                return "ok"

        await MyAgent().run(exec_id="abc123")

        assert _exporter.get_finished_spans()[0].name == "writer.run[abc123]"


# ========================================================================= #
#  Span nesting (parent-child hierarchy)                                     #
# ========================================================================= #


class TestSpanNesting:
    @pytest.mark.asyncio(loop_scope="function")
    async def test_nested_spans_have_parent(self) -> None:
        @traced(name="outer", span_kind=SpanKind.WORKFLOW)
        async def outer() -> str:
            return await inner()

        @traced(name="inner")
        async def inner() -> str:
            return "done"

        await outer()

        spans = _exporter.get_finished_spans()
        assert len(spans) == 2

        inner_span = next(s for s in spans if s.name == "inner.task")
        outer_span = next(s for s in spans if s.name == "outer.workflow")

        assert inner_span.parent is not None
        assert inner_span.parent.span_id == outer_span.context.span_id


# ========================================================================= #
#  Helper functions                                                          #
# ========================================================================= #


class TestHelpers:
    def test_to_plain_pydantic(self) -> None:
        from pydantic import BaseModel

        class Item(BaseModel):
            x: int
            y: str

        assert _to_plain(Item(x=1, y="hello")) == {"x": 1, "y": "hello"}

    def test_to_plain_excludes_default_fields(self) -> None:
        result = _to_plain({"a": 1, "_hidden_params": "secret", "b": 2})
        assert result == {"a": 1, "b": 2}

    def test_to_plain_nested(self) -> None:
        result = _to_plain({"items": [{"a": 1}, {"b": 2}]})
        assert result == {"items": [{"a": 1}, {"b": 2}]}

    def test_truncate_tiny_limit_falls_back_to_head_clip(self) -> None:
        # Limit too small to fit a head…tail marker → plain head clip.
        with patch.dict(os.environ, {"GRASP_TRACE_TEXT_LIMIT": "5"}):
            assert truncate_if_needed("hello world") == "hello"
            assert truncate_if_needed("hi") == "hi"

    def test_truncate_keeps_head_and_tail(self) -> None:
        with patch.dict(os.environ, {"GRASP_TRACE_TEXT_LIMIT": "60"}):
            text = "H" * 40 + "X" * 200 + "T" * 40
            out = truncate_if_needed(text)
            assert len(out) <= 60  # never exceeds the limit
            assert out.startswith("H")  # head kept
            assert out.endswith("T")  # tail kept
            assert "chars]" in out  # head…tail marker present
            assert "X" * 20 not in out  # middle dropped

    def test_truncate_no_limit(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GRASP_TRACE_TEXT_LIMIT", None)
            assert truncate_if_needed("hello world") == "hello world"


# ========================================================================= #
#  GRASP_TRACE_CONTENT gate                                                  #
# ========================================================================= #


class TestTraceContentGate:
    @pytest.mark.asyncio(loop_scope="function")
    async def test_content_off_records_no_content(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GRASP_TRACE_CONTENT", "false")

        @traced(name="echo")
        async def echo(text: str) -> str:
            return text

        await echo("private")
        await AddTool().run(AddInput(a=1, b=2))
        await _RecordingCloudLLM(model_name="gpt-test").generate_response(
            [InputMessageItem.from_text("Be brief.", role="system"), *_USER_INPUT],
            tools={"add": AddTool()},
        )

        (chat_span,) = _chat_spans()
        chat_attrs = chat_span.attributes or {}
        assert chat_attrs["gen_ai.usage.input_tokens"] == 10
        assert "grasp.llm.settings" in chat_attrs
        content_keys = {
            "gen_ai.system_instructions",
            "gen_ai.input.messages",
            "gen_ai.output.messages",
            "gen_ai.tool.definitions",
            "gen_ai.tool.call.arguments",
            "gen_ai.tool.call.result",
        }
        spans = _exporter.get_finished_spans()
        assert len(spans) == 3
        assert all(content_keys.isdisjoint(s.attributes or {}) for s in spans)


# ========================================================================= #
#  Telemetry setup functions                                                 #
# ========================================================================= #


class TestTelemetrySetup:
    def test_init_tracing_returns_existing_provider(self) -> None:
        """When a TracerProvider already exists, init_tracing returns it."""
        from grasp_agents.telemetry.setup import init_tracing

        provider = init_tracing(project_name="test")
        assert isinstance(provider, TracerProvider)

    def test_init_tracing_idempotent(self) -> None:
        from grasp_agents.telemetry.setup import init_tracing

        p1 = init_tracing(project_name="a")
        p2 = init_tracing(project_name="b")
        assert p1 is p2

    def test_init_phoenix_reentry_is_noop(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        A second init_phoenix against the same provider must not attach the
        span processors again — each duplicate doubles every exported span.
        """
        from grasp_agents.telemetry import phoenix as phoenix_mod
        from grasp_agents.telemetry.setup import init_tracing

        monkeypatch.setenv(
            "TELEMETRY_COLLECTOR_HTTP_ENDPOINT", "http://localhost:6006/v1/traces"
        )
        provider = init_tracing(project_name="test")
        try:
            with patch.object(provider, "add_span_processor") as add_mock:
                phoenix_mod.init_phoenix()
                first_calls = add_mock.call_count
                phoenix_mod.init_phoenix()
            assert first_calls == 1
            assert add_mock.call_count == first_calls
        finally:
            phoenix_mod._attached_projects.pop(provider, None)

    def test_add_exporter_attaches_to_provider(self) -> None:
        from grasp_agents.telemetry.setup import add_exporter

        extra_exporter = MemoryExporter()
        add_exporter(extra_exporter, provider=_provider, batch=False)

        @traced(name="probe")
        def probe() -> int:
            return 42

        probe()

        # The extra exporter should have captured the span too
        assert len(extra_exporter.get_finished_spans()) >= 1

    def test_add_exporter_raises_without_provider(self) -> None:
        from unittest.mock import patch as mock_patch

        from grasp_agents.telemetry.setup import add_exporter

        with mock_patch(
            "grasp_agents.telemetry.setup.trace.get_tracer_provider",
            return_value=trace.NoOpTracerProvider(),
        ):
            with pytest.raises(RuntimeError, match="No TracerProvider configured"):
                add_exporter(MemoryExporter())


# ========================================================================= #
#  Span I/O serialization must never fail the traced call                    #
# ========================================================================= #


class TestSerializationFailureContained:
    def test_circular_output_does_not_break_traced_call(self) -> None:
        @traced(name="circular")
        def make() -> Any:
            d: dict[str, Any] = {}
            d["self"] = d  # circular → recursion while serializing the span
            return d

        result = make()  # must return normally despite the unserializable value
        assert result["self"] is result

        spans = _exporter.get_finished_spans()
        assert len(spans) == 1
        # Span still finishes; the serialization failure was swallowed, so no
        # output attribute was set and the call did not error out.
        assert spans[0].attributes is not None
        assert spans[0].attributes.get("gen_ai.output.messages") is None
        assert spans[0].status.status_code != trace.StatusCode.ERROR


# ---------- @traced generators stream through ----------


class TestTracedGeneratorPassThrough:
    @pytest.mark.asyncio
    async def test_async_gen_yields_all_items(self) -> None:
        @traced(name="gen")
        async def gen() -> AsyncIterator[int]:
            for i in range(5):
                yield i

        assert [i async for i in gen()] == [0, 1, 2, 3, 4]

    def test_sync_gen_yields_all_items(self) -> None:
        @traced(name="gen")
        def gen():
            yield from range(5)

        assert list(gen()) == [0, 1, 2, 3, 4]


# ========================================================================= #
#  Caller-supplied run-span overrides (span_name / span_attributes)          #
#  — the seam ``run`` / ``run_stream`` use to attach domain attributes.      #
# ========================================================================= #


class TestCallerSpanOverrides:
    @pytest.mark.asyncio(loop_scope="function")
    async def test_span_attributes_attached(self) -> None:
        @traced(name="run")
        async def run(**kwargs: Any) -> str:
            return "ok"

        await run(span_attributes={"goal.id": "g1", "lesson.n": 3})

        attrs = _exporter.get_finished_spans()[0].attributes or {}
        assert attrs["goal.id"] == "g1"
        assert attrs["lesson.n"] == 3

    @pytest.mark.asyncio(loop_scope="function")
    async def test_span_name_override(self) -> None:
        @traced(name="run")
        async def run(**kwargs: Any) -> str:
            return "ok"

        await run(span_name="pathway_generation.pg-42")

        assert _exporter.get_finished_spans()[0].name == "pathway_generation.pg-42"

    @pytest.mark.asyncio(loop_scope="function")
    async def test_no_overrides_keeps_framework_defaults(self) -> None:
        @traced(name="run")
        async def run() -> str:
            return "ok"

        await run()

        span = _exporter.get_finished_spans()[0]
        assert span.name == "run.task"
        assert "goal.id" not in (span.attributes or {})

    @pytest.mark.asyncio(loop_scope="function")
    async def test_set_run_span_attributes_mid_run(self) -> None:
        @traced(name="run")
        async def run() -> str:
            set_run_span_attributes(discovered="mid-run", count=2)
            return "ok"

        await run()

        attrs = _exporter.get_finished_spans()[0].attributes or {}
        assert attrs["discovered"] == "mid-run"
        assert attrs["count"] == 2


# ========================================================================= #
#  Session trace grouping (deterministic, backend-agnostic)                  #
# ========================================================================= #


def _agent_run_spans() -> list[ReadableSpan]:
    """Agent run spans (one per run_stream)."""
    return [
        s
        for s in _exporter.get_finished_spans()
        if (s.attributes or {}).get("gen_ai.operation.name") == "invoke_agent"
    ]


def _session_trace_id(session_key: str) -> int:
    parent = derive_session_span_context(session_key)
    return trace.get_current_span(parent).get_span_context().trace_id


class TestSessionTraceDerivation:
    def test_deterministic_and_distinct(self) -> None:
        assert _session_trace_id("sess-A") == _session_trace_id("sess-A") != 0
        assert _session_trace_id("sess-A") != _session_trace_id("sess-B")

    def test_resolver_skips_default_and_missing_session(self) -> None:
        class Named:
            def _trace_session_info(self) -> tuple[str, bool] | None:
                return ("sess-A", True)

        class DefaultSession:
            def _trace_session_info(self) -> tuple[str, bool] | None:
                return None

        assert _resolve_run_span_context(object()) is None  # no hook
        assert _resolve_run_span_context(DefaultSession()) is None  # unnamed
        assert _resolve_run_span_context(Named()) is not None  # at a run root

    def test_resolver_skips_when_nested_under_recording_span(self) -> None:
        class Named:
            def _trace_session_info(self) -> tuple[str, bool] | None:
                return ("sess-A", True)

        # A live ancestor span means we are nested — inherit the enclosing run's
        # context instead of starting a fresh session root.
        with trace.get_tracer("test").start_as_current_span("outer"):
            assert _resolve_run_span_context(Named()) is None


class TestSessionTraceGrouping:
    @pytest.mark.asyncio(loop_scope="function")
    async def test_named_session_runs_share_one_trace_without_a_store(self) -> None:
        # No checkpoint_store wired — grouping is purely from the session_key.
        with SessionContext[None](session_key="sess-multi-turn"):
            agent = LLMAgent[str, str, None](
                name="chat",
                llm=MockLLM(
                    responses_queue=[_text_response("a1"), _text_response("a2")]
                ),
            )
            await agent.run(chat_inputs="turn 1")
            await agent.run(chat_inputs="turn 2")

        roots = _agent_run_spans()
        assert len(roots) == 2
        assert {s.context.trace_id for s in roots} == {
            _session_trace_id("sess-multi-turn")
        }

    @pytest.mark.asyncio(loop_scope="function")
    async def test_opt_out_makes_named_session_runs_independent(self) -> None:
        with SessionContext[None](
            session_key="sess-optout", session_trace_grouping=False
        ):
            agent = LLMAgent[str, str, None](
                name="chat",
                llm=MockLLM(
                    responses_queue=[_text_response("a1"), _text_response("a2")]
                ),
            )
            await agent.run(chat_inputs="turn 1")
            await agent.run(chat_inputs="turn 2")

        roots = _agent_run_spans()
        assert len(roots) == 2
        # Opted out → each run is its own trace root despite the session_key.
        assert roots[0].context.trace_id != roots[1].context.trace_id

    @pytest.mark.asyncio(loop_scope="function")
    async def test_default_session_runs_are_independent_traces(self) -> None:
        agent = LLMAgent[str, str, None](
            name="chat",
            llm=MockLLM(responses_queue=[_text_response("a1"), _text_response("a2")]),
        )
        await agent.run(chat_inputs="turn 1")
        await agent.run(chat_inputs="turn 2")

        roots = _agent_run_spans()
        assert len(roots) == 2
        # Unnamed session → each run is its own trace root (prior behavior).
        assert roots[0].context.trace_id != roots[1].context.trace_id

    @pytest.mark.asyncio(loop_scope="function")
    async def test_nested_run_stays_in_parent_session_trace(self) -> None:
        # Construct inside the block: the session binds at construction time.
        with SessionContext[None](session_key="sess-nested"):
            child = AgentTool[None](
                name="research",
                description="Research a topic",
                llm=MockLLM(responses_queue=[_text_response("child answer")]),
            )
            parent = LLMAgent[str, str, None](
                name="parent",
                llm=MockLLM(
                    responses_queue=[
                        _tool_call_response("research", '{"prompt": "x"}', "tc1"),
                        _text_response("done"),
                    ]
                ),
                tools=[child],
            )
            await parent.run(chat_inputs="go")

        roots = _agent_run_spans()
        # Parent (run root) + spawned child both emit a processor span, and ALL
        # live in the one session trace: the child nested under the parent's
        # tool span instead of detaching to its own session root.
        assert len(roots) >= 2
        assert {s.context.trace_id for s in roots} == {_session_trace_id("sess-nested")}


# ========================================================================= #
#  Session attributes (SessionSpanProcessor — propagated to every span)      #
# ========================================================================= #


def _session_attr(span: ReadableSpan, key: str = "gen_ai.conversation.id") -> Any:
    return (span.attributes or {}).get(key)


async def _run_chat(session_key: str | None = None, **ctx_kwargs: Any) -> None:
    llm = MockLLM(responses_queue=[_text_response("ok")])
    if session_key is None:
        agent = LLMAgent[str, str, None](name="chat", llm=llm)
        await agent.run(chat_inputs="hi")
        return
    with SessionContext[None](session_key=session_key, **ctx_kwargs):
        agent = LLMAgent[str, str, None](name="chat", llm=llm)
        await agent.run(chat_inputs="hi")


class TestSessionAttributes:
    @pytest.mark.asyncio(loop_scope="function")
    async def test_stamped_on_run_and_child_spans(self) -> None:
        await _run_chat("sess-attr")
        (run_span,) = _agent_run_spans()
        generate_span = _span_by_entity(_exporter.get_finished_spans(), "generate")
        # The run root AND a child it created (generate) both carry the session
        # id — the processor propagates it down the whole run tree.
        assert _session_attr(run_span) == "sess-attr"
        assert _session_attr(generate_span) == "sess-attr"

    @pytest.mark.asyncio(loop_scope="function")
    async def test_emitted_even_when_grouping_off(self) -> None:
        # Session attributes are independent of headless trace grouping.
        await _run_chat("sess-nogroup", session_trace_grouping=False)
        spans = _exporter.get_finished_spans()
        assert spans
        assert all(_session_attr(s) == "sess-nogroup" for s in spans)

    @pytest.mark.asyncio(loop_scope="function")
    async def test_absent_for_default_session(self) -> None:
        await _run_chat(session_key=None)
        spans = _exporter.get_finished_spans()
        assert spans
        assert all(_session_attr(s) is None for s in spans)

    @pytest.mark.asyncio(loop_scope="function")
    async def test_keys_configurable_via_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GRASP_SESSION_ID_ATTRIBUTES", "session.id, custom.session")
        await _run_chat("sess-cfg")
        (root,) = _agent_run_spans()
        attrs = root.attributes or {}
        assert attrs.get("session.id") == "sess-cfg"
        assert attrs.get("custom.session") == "sess-cfg"
        assert "gen_ai.conversation.id" not in attrs  # default replaced

    @pytest.mark.asyncio(loop_scope="function")
    async def test_opt_out_with_empty_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GRASP_SESSION_ID_ATTRIBUTES", "")
        await _run_chat("sess-empty")
        spans = _exporter.get_finished_spans()
        assert spans
        assert all(_session_attr(s) is None for s in spans)


# ========================================================================= #
#  Retry visibility (with_retry records every failed attempt)                #
# ========================================================================= #


class _FlakyProcessor(Processor[str, str, None]):
    """Fails its first ``fail_times`` attempts, then yields an output."""

    def __init__(
        self,
        name: str,
        *,
        fail_times: int,
        err_msg: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self._fail_times = fail_times
        self._err_msg = err_msg
        self.calls = 0

    async def _process_stream(
        self,
        chat_inputs: Any | None = None,
        *,
        in_args: list[str] | None = None,
        exec_id: str,
        step: int | None = None,
    ) -> AsyncIterator[Event[Any]]:
        self.calls += 1
        if self.calls <= self._fail_times:
            raise ValueError(self._err_msg or f"boom {self.calls}")
        for inp in in_args or []:
            yield ProcPayloadOutEvent(data=f"{inp}!", source=self.name, exec_id=exec_id)


def _span_by_entity(spans: Sequence[ReadableSpan], entity: str) -> ReadableSpan:
    return next(
        s for s in spans if (s.attributes or {}).get(ATTR_ENTITY_NAME) == entity
    )


def _exception_events(span: ReadableSpan) -> list[Any]:
    return [e for e in (span.events or []) if e.name == "exception"]


class TestRetryExceptionRecording:
    @pytest.mark.asyncio(loop_scope="function")
    async def test_recovered_retry_records_events_without_error_status(self) -> None:
        proc = _FlakyProcessor("flaky", fail_times=2, max_retries=2)
        out = await proc.run(in_args="hi")
        assert out.payloads == ["hi!"]

        span = _span_by_entity(_exporter.get_finished_spans(), "processor")
        events = _exception_events(span)

        # Each swallowed attempt is visible, in order, with its own cause.
        assert len(events) == 2
        assert [(e.attributes or {})["exception.type"] for e in events] == [
            "ValueError",
            "ValueError",
        ]
        assert [(e.attributes or {})["exception.message"] for e in events] == [
            "boom 1",
            "boom 2",
        ]
        assert (span.attributes or {})[ATTR_FAILED_ATTEMPTS] == 2

        # The run ultimately succeeded: flipping the shared processor span to
        # ERROR here would make recovered runs indistinguishable from failures.
        assert span.status.status_code is not trace.StatusCode.ERROR

    @pytest.mark.asyncio(loop_scope="function")
    async def test_exhausted_retries_record_cause_and_keep_error_status(self) -> None:
        proc = _FlakyProcessor("doomed", fail_times=99, max_retries=1)
        with pytest.raises(ProcRunError):
            await proc.run(in_args="hi")

        span = _span_by_entity(_exporter.get_finished_spans(), "processor")
        events = _exception_events(span)
        types_ = [(e.attributes or {})["exception.type"] for e in events]

        # Both attempts recorded by with_retry — including the terminal one,
        # whose underlying cause `@traced` would otherwise hide behind the
        # wrapping ProcRunError.
        assert types_.count("ValueError") == 2
        assert any("ProcRunError" in str(t) for t in types_)
        assert (span.attributes or {})[ATTR_FAILED_ATTEMPTS] == 2
        # Terminal failure still goes red — set by `@traced`, untouched here.
        assert span.status.status_code is trace.StatusCode.ERROR

    @pytest.mark.asyncio(loop_scope="function")
    async def test_disabled_processor_does_not_record_on_enclosing_span(self) -> None:
        proc = _FlakyProcessor(
            "quiet", fail_times=1, max_retries=1, tracing_enabled=False
        )

        @traced(name="outer")
        async def outer() -> None:
            await proc.run(in_args="hi")

        await outer()
        spans = _exporter.get_finished_spans()

        # A tracing-disabled processor emits no span of its own, so the current
        # span inside its retry loop belongs to the enclosing (recording)
        # parent — its retries must not be attributed there.
        assert all(
            (s.attributes or {}).get(ATTR_ENTITY_NAME) != "processor" for s in spans
        )
        parent = _span_by_entity(spans, "outer")
        assert _exception_events(parent) == []
        assert ATTR_FAILED_ATTEMPTS not in (parent.attributes or {})

    @pytest.mark.asyncio(loop_scope="function")
    async def test_agent_output_parse_failure_lands_on_processor_span(self) -> None:
        # The production shape (a failing output parser): the LLM call itself
        # succeeded, so its `generate` span closed green and the failure has no
        # child span of its own — the processor span is the only one still open
        # when `parse_output` raises.
        agent = LLMAgent[str, str, None](
            name="writer",
            llm=MockLLM(
                responses_queue=[_text_response("bad"), _text_response("good")]
            ),
            max_retries=1,
        )

        @agent.add_output_parser
        def _parse(final_answer: str, **_: Any) -> str:
            if final_answer == "bad":
                raise ValueError("resource block did not resolve")
            return final_answer

        await agent.run(chat_inputs="hi")

        spans = _exporter.get_finished_spans()
        (proc_span,) = _agent_run_spans()
        (event,) = _exception_events(proc_span)
        assert (event.attributes or {})["exception.message"] == (
            "resource block did not resolve"
        )
        assert proc_span.status.status_code is not trace.StatusCode.ERROR

        # The model answered fine on both attempts, so no `generate` span is
        # red — without this change the wasted attempt is invisible in the trace.
        gen_spans = [
            s for s in spans if (s.attributes or {}).get(ATTR_ENTITY_NAME) == "generate"
        ]
        assert len(gen_spans) == 2
        assert all(not _exception_events(s) for s in gen_spans)


class _ParentAbandoningChild(Processor[str, str, None]):
    """Fails once mid-iteration of a child stream (paused at a yield), then succeeds."""

    def __init__(
        self, name: str, *, child: Processor[str, str, None], **kwargs: Any
    ) -> None:
        super().__init__(name=name, **kwargs)
        self._child = child
        self.calls = 0

    async def _process_stream(
        self,
        chat_inputs: Any | None = None,
        *,
        in_args: list[str] | None = None,
        exec_id: str,
        step: int | None = None,
    ) -> AsyncIterator[Event[Any]]:
        self.calls += 1
        if self.calls == 1:
            # The child yields its first event and pauses; raising here
            # abandons it with its context line still on the whiteboard.
            async for _ in self._child.run_stream(in_args=["a", "b"]):
                raise ValueError("parent failed mid-iteration")
        for inp in in_args or []:
            yield ProcPayloadOutEvent(data=f"{inp}!", source=self.name, exec_id=exec_id)


class TestAbandonedChildStream:
    @pytest.mark.asyncio(loop_scope="function")
    async def test_retry_events_land_on_the_exported_parent_span(self) -> None:
        child = _FlakyProcessor("child", fail_times=0)
        parent = _ParentAbandoningChild("parent", child=child, max_retries=1)

        out = await parent.run(in_args="hi", span_name="parent-run")
        assert out.payloads == ["hi!"]

        # Both processor spans are named "processor.task", so the parent's is
        # pinned via the span_name override.
        exported = _exporter.get_finished_spans()
        parent_span = next(s for s in exported if s.name == "parent-run")
        events = _exception_events(parent_span)
        assert [(e.attributes or {})["exception.type"] for e in events] == [
            "ValueError"
        ]

    @pytest.mark.asyncio(loop_scope="function")
    async def test_content_off_still_records_exception_details(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GRASP_TRACE_CONTENT", "false")
        proc = _FlakyProcessor(
            "gated", fail_times=1, max_retries=1, err_msg="whole lesson text here"
        )
        await proc.run(in_args="hi")

        span = _span_by_entity(_exporter.get_finished_spans(), "processor")
        (event,) = _exception_events(span)
        attrs = event.attributes or {}
        assert attrs["exception.type"] == "ValueError"
        assert "lesson text" in str(attrs["exception.message"])
        assert "lesson text" in str(attrs["exception.stacktrace"])

    @pytest.mark.asyncio(loop_scope="function")
    async def test_escaping_error_recorded_once_with_full_description(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GRASP_TRACE_CONTENT", "false")

        @traced(name="leaky")
        async def fail() -> None:
            raise ValueError("whole lesson text here")

        with pytest.raises(ValueError):
            await fail()

        (span,) = _exporter.get_finished_spans()
        assert span.status.status_code is trace.StatusCode.ERROR
        assert "lesson text" in (span.status.description or "")
        (event,) = _exception_events(span)
        assert "lesson text" in str((event.attributes or {})["exception.message"])

    @pytest.mark.asyncio(loop_scope="function")
    async def test_escaping_generator_error_recorded_once_with_full_description(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GRASP_TRACE_CONTENT", "false")

        @traced(name="leaky_gen")
        async def fail_gen() -> AsyncIterator[str]:
            yield "a"
            raise ValueError("whole lesson text here")

        with pytest.raises(ValueError):
            async for _ in fail_gen():
                pass

        (span,) = _exporter.get_finished_spans()
        assert span.status.status_code is trace.StatusCode.ERROR
        assert "lesson text" in (span.status.description or "")
        (event,) = _exception_events(span)
        assert "lesson text" in str((event.attributes or {})["exception.message"])


# ========================================================================= #
#  Processor run span messages (the run's input and answer, readable)        #
# ========================================================================= #


def _read_message_text(span: ReadableSpan, key: str) -> str:
    (message,) = json.loads(str((span.attributes or {})[key]))
    (part,) = message["parts"]
    return part["content"]


class TestProcessorRunSpanMessages:
    @pytest.mark.asyncio(loop_scope="function")
    async def test_chat_run_records_the_question_and_the_answer_as_text(
        self,
    ) -> None:
        agent = LLMAgent[str, str, None](
            name="calculator", llm=MockLLM(responses_queue=[_text_response("5")])
        )
        await agent.run("What is 2 + 3?")

        (span,) = _agent_run_spans()
        attrs = span.attributes or {}
        assert json.loads(str(attrs["gen_ai.input.messages"])) == [
            {"role": "user", "parts": [{"type": "text", "content": "What is 2 + 3?"}]}
        ]
        assert json.loads(str(attrs["gen_ai.output.messages"])) == [
            {"role": "assistant", "parts": [{"type": "text", "content": "5"}]}
        ]
        call = json.loads(str(attrs["grasp.entity.input"]))
        assert call["kwargs"]["chat_inputs"] == "What is 2 + 3?"
        last_event = json.loads(str(attrs["grasp.entity.output"]))
        assert last_event["type"] == "proc.packet"
        assert last_event["data"]["payloads"] == ["5"]

    @pytest.mark.asyncio(loop_scope="function")
    async def test_run_without_input_records_no_input_messages(self) -> None:
        with SessionContext[None](
            session_key="resumed", checkpoint_store=InMemoryCheckpointStore()
        ):
            agent = LLMAgent[str, str, None](
                name="chat",
                llm=MockLLM(
                    responses_queue=[_text_response("a1"), _text_response("a2")]
                ),
            )
            await agent.run("hi")
            await agent.run()

        resumed_run = _agent_run_spans()[-1]
        attrs = resumed_run.attributes or {}
        assert "gen_ai.input.messages" not in attrs
        assert "grasp.entity.input" in attrs

    @pytest.mark.parametrize(
        "run_kwargs",
        [
            {"in_args": AddInput(a=1, b=2)},
            {"in_packet": Packet(sender="user", payloads=[AddInput(a=1, b=2)])},
        ],
        ids=["in_args", "in_packet"],
    )
    @pytest.mark.asyncio(loop_scope="function")
    async def test_typed_input_recorded_as_json_without_excluded_fields(
        self, run_kwargs: dict[str, Any]
    ) -> None:
        proc = Processor[AddInput, AddInput, None](
            name="add", tracing_exclude_input_fields={"b"}
        )
        await proc.run(**run_kwargs)

        span = _span_by_entity(_exporter.get_finished_spans(), "processor")
        assert json.loads(_read_message_text(span, "gen_ai.input.messages")) == {"a": 1}

    @pytest.mark.asyncio(loop_scope="function")
    async def test_call_arguments_recorded_without_excluded_fields(self) -> None:
        proc = Processor[AddInput, AddInput, None](
            name="add", tracing_exclude_input_fields={"b"}
        )
        await proc.run(in_args=AddInput(a=1, b=2))

        span = _span_by_entity(_exporter.get_finished_spans(), "processor")
        call = json.loads(str((span.attributes or {})["grasp.entity.input"]))
        assert call["kwargs"]["in_args"] == {"a": 1}

    @pytest.mark.parametrize(
        ("in_args", "expected_answer"),
        [
            (AddInput(a=1, b=2), {"a": 1, "b": 2}),
            (
                [AddInput(a=1, b=2), AddInput(a=3, b=4)],
                [{"a": 1, "b": 2}, {"a": 3, "b": 4}],
            ),
        ],
        ids=["one_payload", "several_payloads"],
    )
    @pytest.mark.asyncio(loop_scope="function")
    async def test_typed_answer_recorded_as_json(
        self, in_args: AddInput | list[AddInput], expected_answer: Any
    ) -> None:
        proc = Processor[AddInput, AddInput, None](name="add")
        await proc.run(in_args=in_args)

        span = _span_by_entity(_exporter.get_finished_spans(), "processor")
        answer = _read_message_text(span, "gen_ai.output.messages")
        assert json.loads(answer) == expected_answer

    @pytest.mark.asyncio(loop_scope="function")
    async def test_failed_run_records_the_last_error_message(self) -> None:
        proc = _FlakyProcessor("doomed", fail_times=99, max_retries=1)
        with pytest.raises(ProcRunError):
            await proc.run(in_args="hi")

        span = _span_by_entity(_exporter.get_finished_spans(), "processor")
        assert _read_message_text(span, "gen_ai.output.messages") == "boom 2"
        last_event = json.loads(str((span.attributes or {})["grasp.entity.output"]))
        assert last_event["type"] == "proc.error"
        assert last_event["data"]["error"] == "boom 2"
