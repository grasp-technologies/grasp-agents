"""Unit tests for OpenAI Responses API converters."""

# cspell:ignore AAAAEAAAABCAYAAAA

from __future__ import annotations

from typing import Any, cast

from openai.types.responses import Response as OAIResponse
from pydantic import BaseModel

from grasp_agents.llm_providers.openai_responses.response_to_provider_inputs import (
    _GRASP_EXTENSION_FIELDS,
    items_to_provider_inputs,
)
from grasp_agents.llm_providers.openai_responses.tool_converters import (
    to_api_tool,
    to_api_tool_choice,
)
from grasp_agents.tools.base import NamedToolChoice
from grasp_agents.types.content import InputImage, InputText, OutputMessageText
from grasp_agents.types.items import (
    FindInPageAction,
    FunctionToolCallItem,
    FunctionToolOutputItem,
    InputMessageItem,
    OpenPageAction,
    OutputMessageItem,
    ReasoningItem,
    SearchAction,
    WebSearchCallItem,
)
from grasp_agents.types.response import Response as InternalResponse


def _make_add_tool() -> Any:
    """Reuse the shared AddTool definition."""
    from tests._helpers import AddTool

    return AddTool()


class TestResponsesToolConverters:
    def test_to_api_tool(self) -> None:
        tool = _make_add_tool()
        result = to_api_tool(tool)

        assert result["type"] == "function"
        assert result["name"] == "add"
        assert result["description"] == "Add two integers and return their sum."
        # Strict mode is opt-in; the default sends the plain schema.
        assert result["strict"] is False
        assert "properties" in result["parameters"]

    def test_to_api_tool_explicit_strict_true(self) -> None:
        tool = _make_add_tool()
        result = to_api_tool(tool, strict=True)

        assert result["strict"] is True

    def test_to_api_tool_explicit_strict_false(self) -> None:
        tool = _make_add_tool()
        result = to_api_tool(tool, strict=False)

        assert result["strict"] is False

    def test_to_api_tool_choice_auto(self) -> None:
        assert to_api_tool_choice("auto") == "auto"

    def test_to_api_tool_choice_required(self) -> None:
        assert to_api_tool_choice("required") == "required"

    def test_to_api_tool_choice_named(self) -> None:
        named = cast("dict[str, Any]", to_api_tool_choice(NamedToolChoice(name="add")))
        assert named["type"] == "function"
        assert named["name"] == "add"


# ==== WebSearchCallItem with OpenPageAction ====


_BASE_RESPONSE: dict[str, Any] = {
    "object": "response",
    "created_at": 1700000000,
    "model": "gpt-4.1-mini",
    "status": "completed",
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
    "usage": {
        "input_tokens": 10,
        "output_tokens": 20,
        "total_tokens": 30,
        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    },
}


def _make_oai_response_with_web_fetch() -> OAIResponse:
    """Build a minimal OpenAI Response with a web_search_call OpenPageAction."""
    return OAIResponse.model_validate(
        {
            **_BASE_RESPONSE,
            "id": "resp_test_wf",
            "output": [
                {
                    "type": "web_search_call",
                    "id": "ws_open_page_1",
                    "status": "completed",
                    "action": {
                        "type": "open_page",
                        "url": "https://example.com/page",
                    },
                },
                {
                    "type": "web_search_call",
                    "id": "ws_search_1",
                    "status": "completed",
                    "action": {
                        "type": "search",
                        "query": "example query",
                        "queries": ["example query"],
                        "sources": [],
                    },
                },
                {
                    "type": "message",
                    "id": "msg_test",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "Page content.",
                            "annotations": [],
                        },
                    ],
                },
            ],
        }
    )


class TestWebFetchRoundtrip:
    """WebSearchCallItem(OpenPageAction) survives model_dump/model_validate."""

    def test_response_to_internal(self) -> None:
        """OAI Response with OpenPageAction → InternalResponse preserves action type."""
        oai_resp = _make_oai_response_with_web_fetch()
        internal = InternalResponse.model_validate(
            oai_resp.model_dump(warnings="none", by_alias=True)
        )

        ws_items = [i for i in internal.output if isinstance(i, WebSearchCallItem)]
        assert len(ws_items) == 2

        # OpenPageAction
        open_page = ws_items[0]
        assert isinstance(open_page.action, OpenPageAction)
        assert open_page.action.url == "https://example.com/page"
        assert open_page.status == "completed"

        # SearchAction
        search = ws_items[1]
        assert isinstance(search.action, SearchAction)
        assert "example query" in search.action.queries

    def test_find_in_page_action_roundtrip(self) -> None:
        # A 'find in page' web-search action must convert too. Before this was
        # handled, the whole Response failed to validate, so the streaming
        # converter silently dropped `response.completed` → no ResponseCompleted
        # → the loop's `assert stream.response is not None` fired (intermittently,
        # only on runs where the model used find-in-page).
        oai_resp = OAIResponse.model_validate(
            {
                **_BASE_RESPONSE,
                "id": "resp_test_find",
                "output": [
                    {
                        "type": "web_search_call",
                        "id": "ws_find_1",
                        "status": "completed",
                        "action": {
                            "type": "find_in_page",
                            "url": "https://example.com/page",
                            "pattern": "needle",
                        },
                    },
                    {
                        "type": "message",
                        "id": "msg_find",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "Found it.",
                                "annotations": [],
                            }
                        ],
                    },
                ],
            }
        )
        internal = InternalResponse.model_validate(
            oai_resp.model_dump(warnings="none", by_alias=True)
        )
        ws = next(i for i in internal.output if isinstance(i, WebSearchCallItem))
        assert isinstance(ws.action, FindInPageAction)
        assert ws.action.url == "https://example.com/page"
        assert ws.action.pattern == "needle"
        # the message survives too → response.completed would convert cleanly
        assert internal.output_text == "Found it."

    def test_sanitize_strips_provider_fields(self) -> None:
        """items_to_provider_inputs removes provider_specific_fields from items."""
        item = WebSearchCallItem(
            id="ws_test",
            status="completed",
            action=OpenPageAction(url="https://example.com"),
            provider_specific_fields={"anthropic:data": "should be stripped"},
        )
        sanitized = items_to_provider_inputs([item])

        assert len(sanitized) == 1
        assert "provider_specific_fields" not in sanitized[0]
        assert sanitized[0]["action"]["type"] == "open_page"
        assert sanitized[0]["action"]["url"] == "https://example.com"

    def test_is_error_stripped_from_tool_output(self) -> None:
        """
        ``is_error`` is display-only and must never reach the Responses API.

        It defaults to ``False`` (not ``None``), so ``exclude_none`` won't drop
        it — it has to be in the extension-field denylist. A leaked ``is_error``
        makes the API reject the request with "Unknown parameter".
        """
        item = FunctionToolOutputItem.from_tool_result(
            call_id="call_1", output="boom", is_error=True
        )
        assert item.is_error is True  # retained for display / checkpoint

        sanitized = items_to_provider_inputs([item])

        assert len(sanitized) == 1
        assert sanitized[0]["type"] == "function_call_output"
        assert "is_error" not in sanitized[0]

    def test_failed_status_preserved(self) -> None:
        """Failed WebSearchCallItem round-trips correctly."""
        oai_data = {
            **_BASE_RESPONSE,
            "id": "resp_fail",
            "output": [
                {
                    "type": "web_search_call",
                    "id": "ws_fail_1",
                    "status": "failed",
                    "action": {
                        "type": "open_page",
                        "url": "https://unreachable.invalid",
                    },
                },
            ],
        }
        oai_resp = OAIResponse.model_validate(oai_data)
        internal = InternalResponse.model_validate(
            oai_resp.model_dump(warnings="none", by_alias=True)
        )

        ws_items = [i for i in internal.output if isinstance(i, WebSearchCallItem)]
        assert len(ws_items) == 1
        assert ws_items[0].status == "failed"
        assert isinstance(ws_items[0].action, OpenPageAction)
        assert ws_items[0].action.url == "https://unreachable.invalid"


# ==== Message id is internal-only ====


class TestMessageIdNotSent:
    """
    Every message item carries a synthetic ``msg_`` id for internal bookkeeping.
    The Responses API reads a client-sent message ``id`` as a reference to a
    stored item and 404s on it ("Item with id 'msg_...' not found") — latent for
    text, fatal for a message with an image part — so it must never be echoed.
    """

    def test_text_message_id_stripped(self) -> None:
        msg = InputMessageItem.from_text("hi", role="user")
        assert msg.id.startswith("msg_")  # stamped internally

        [param] = items_to_provider_inputs([msg])

        assert param["type"] == "message"
        assert param["role"] == "user"
        assert "id" not in param

    def test_multimodal_message_id_stripped(self) -> None:
        msg = InputMessageItem(
            role="user",
            content=[
                InputText(text="what is this?"),
                InputImage.from_url("https://example.com/x.jpg"),
            ],
        )
        assert msg.id.startswith("msg_")

        [param] = items_to_provider_inputs([msg])

        assert "id" not in param
        # the image content survives the id strip
        assert "input_image" in [p["type"] for p in param["content"]]

    def test_grasp_part_fields_stripped(self) -> None:
        """Part-level grasp fields (e.g. ``mime_type``) must not reach the API."""
        image = InputImage.from_base64(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAA=", mime_type="image/png"
        )
        assert image.mime_type == "image/png"

        tool_output = FunctionToolOutputItem.from_tool_result(
            call_id="c1", output=[InputText(text="plot saved"), image]
        )
        msg = InputMessageItem(role="user", content=[InputText(text="hi"), image])

        for param in items_to_provider_inputs([tool_output, msg]):
            parts = param.get("output") or param.get("content")
            assert isinstance(parts, list)
            for part in parts:
                assert "mime_type" not in part
                assert "cache_control" not in part
                assert "provider_specific_fields" not in part

    def test_message_phase_sent_back(self) -> None:
        """``phase`` must be echoed back to the API to avoid degradation."""
        msg = OutputMessageItem(
            status="completed",
            phase="final_answer",
            content=[OutputMessageText(text="done")],
        )

        [param] = items_to_provider_inputs([msg])

        assert param["phase"] == "final_answer"

        # Absent phase stays absent (None must not be sent).
        no_phase = OutputMessageItem(
            status="completed", content=[OutputMessageText(text="x")]
        )
        [param2] = items_to_provider_inputs([no_phase])
        assert "phase" not in param2


class TestPromptCacheBreakpoints:
    def test_input_part_cache_control_becomes_breakpoint(self) -> None:
        from grasp_agents.types.content import CacheControl
        from grasp_agents.types.items import UserMessage

        msg = UserMessage(
            content=[
                InputText(text="stable prefix", cache_control=CacheControl(ttl="1h")),
                InputText(text="tail"),
            ]
        )

        [param] = items_to_provider_inputs([msg])
        first, second = cast("list[dict[str, Any]]", param["content"])

        assert first["prompt_cache_breakpoint"] == {"mode": "explicit"}
        assert "cache_control" not in first
        assert "prompt_cache_breakpoint" not in second

    def test_output_text_part_gets_no_breakpoint(self) -> None:
        from grasp_agents.types.content import CacheControl

        msg = OutputMessageItem(
            status="completed",
            content=[OutputMessageText(text="reply", cache_control=CacheControl())],
        )

        [param] = items_to_provider_inputs([msg])
        [part] = cast("list[dict[str, Any]]", param["content"])

        assert "prompt_cache_breakpoint" not in part
        assert "cache_control" not in part

    def test_item_level_cache_control_scrubbed(self) -> None:
        from grasp_agents.types.content import CacheControl

        item = FunctionToolOutputItem(
            call_id="call_1", output="ok", cache_control=CacheControl()
        )

        [param] = items_to_provider_inputs([item])

        assert "cache_control" not in param


class TestUnknownItemRoundtrip:
    def test_program_item_fingerprint_round_trips(self) -> None:
        from grasp_agents.types.items import UnknownItem

        resp = InternalResponse.model_validate(
            {
                "object": "response",
                "model": "gpt-5.6",
                "output": [
                    {
                        "type": "program",
                        "id": "prog_1",
                        "call_id": "call_9",
                        "code": "tools.add({a: 1, b: 2})",
                        "fingerprint": "fp-opaque-123",
                    }
                ],
            }
        )

        [item] = resp.output
        assert isinstance(item, UnknownItem)

        [param] = items_to_provider_inputs([item])
        assert param == {
            "type": "program",
            "id": "prog_1",
            "call_id": "call_9",
            "code": "tools.add({a: 1, b: 2})",
            "fingerprint": "fp-opaque-123",
        }

    def test_malformed_known_item_still_fails(self) -> None:
        import pytest
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            InternalResponse.model_validate(
                {
                    "object": "response",
                    "model": "m",
                    "output": [{"type": "message", "role": "assistant"}],
                }
            )


class TestGraspExtensionFieldsAreScrubbed:
    def test_every_grasp_only_field_is_registered_for_exclusion(self) -> None:
        """
        Every field we add to an OpenAI SDK item model must be registered in
        ``_GRASP_EXTENSION_FIELDS``, or it silently reaches the wire and the
        API rejects the request as an unknown parameter.
        """
        from grasp_agents.types import items as items_module

        checked: set[str] = set()
        for cls in items_module.__dict__.values():
            if not isinstance(cls, type) or not issubclass(cls, BaseModel):
                continue
            if not cls.__module__.endswith("types.items"):
                continue
            base = cls.__mro__[1]
            if not issubclass(base, BaseModel) or not base.__module__.startswith(
                "openai."
            ):
                continue
            checked.add(cls.__name__)
            grasp_only = set(cls.model_fields) - set(base.model_fields)
            assert grasp_only <= _GRASP_EXTENSION_FIELDS, (
                f"{cls.__name__} declares "
                f"{sorted(grasp_only - _GRASP_EXTENSION_FIELDS)} beyond "
                f"{base.__name__}; add it to _GRASP_EXTENSION_FIELDS"
            )

        assert checked == {
            "InputMessageItem",
            "OutputMessageItem",
            "FunctionToolCallItem",
            "FunctionToolOutputItem",
            "ReasoningItem",
        }

    def test_origin_never_reaches_the_wire(self) -> None:
        items = [
            ReasoningItem(native_provider_name="openai", encrypted_content="enc"),
            OutputMessageItem(
                status="completed",
                native_provider_name="gemini",
                content=[OutputMessageText(text="hi")],
                provider_specific_fields={"thought_signature": "sig"},
            ),
            FunctionToolCallItem(
                call_id="call_1",
                name="add",
                arguments="{}",
                native_provider_name="gemini",
                provider_specific_fields={"thought_signature": "sig"},
            ),
        ]

        for param in items_to_provider_inputs(items):
            assert "native_provider_name" not in param
            assert "provider_specific_fields" not in param

    def test_reasoning_status_not_sent_back(self) -> None:
        """The API rejects ``status`` on a reasoning input item."""
        reasoning = ReasoningItem(status="completed", encrypted_content="enc")
        message = OutputMessageItem(
            status="completed", content=[OutputMessageText(text="hi")]
        )

        reasoning_param, message_param = items_to_provider_inputs([reasoning, message])

        assert "status" not in reasoning_param
        assert reasoning_param["encrypted_content"] == "enc"
        # Only reasoning is affected; message items declare a required status.
        assert message_param["status"] == "completed"


class TestLoadedTools:
    def _load(self, call_id: str, *names: str) -> FunctionToolOutputItem:
        return FunctionToolOutputItem(
            call_id=call_id, output="ok", loaded_tools=list(names)
        )

    def test_definitions_follow_the_result_that_first_loads_them(self) -> None:
        add = to_api_tool(_make_add_tool())
        items = [
            self._load("c1", "add"),
            self._load("c2", "add", "not_a_deferred_tool"),
        ]

        params = items_to_provider_inputs(items, deferred_tools={"add": add})

        assert [p.get("type") for p in params] == [
            "function_call_output",
            "additional_tools",
            "function_call_output",
        ]
        assert params[1] == {
            "type": "additional_tools",
            "role": "developer",
            "tools": [add],
        }

    def test_a_load_is_not_sent_without_deferred_tools(self) -> None:
        [param] = items_to_provider_inputs([self._load("c1", "add")])

        assert param["type"] == "function_call_output"
        assert "loaded_tools" not in param


class TestWebSearchActionParams:
    def test_search_without_queries_omits_query(self) -> None:
        item = WebSearchCallItem(action=SearchAction())

        [param] = items_to_provider_inputs([item])
        action = cast("dict[str, Any]", param["action"])

        assert "query" not in action

    def test_find_in_page_action_round_trips(self) -> None:
        item = WebSearchCallItem(
            action=FindInPageAction(url="https://x.test", pattern="needle")
        )

        [param] = items_to_provider_inputs([item])
        action = cast("dict[str, Any]", param["action"])

        assert action["type"] == "find_in_page"
        assert action["url"] == "https://x.test"
        assert action["pattern"] == "needle"
