"""
Strict tool and output schemas on the Responses API, through the real SDK
client against a scripted endpoint: a strict tool call with malformed arguments
is re-sampled, the output schema travels as a strict ``text.format``, and a
tool call is replayed with the fields the API sent.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from grasp_agents.llm.cloud_llm import APIProvider
from grasp_agents.llm.resilience import RetryPolicy
from grasp_agents.llm_providers.openai_responses.response_to_provider_inputs import (
    items_to_provider_inputs,
)
from grasp_agents.llm_providers.openai_responses.responses_llm import (
    OpenAIResponsesLLM,
)
from grasp_agents.types.items import InputMessageItem
from grasp_agents.types.llm_events import ResponseCompleted
from grasp_agents.types.response import Response
from tests._helpers import AddTool

_USER_MSG = [InputMessageItem.from_text("hi")]
_VALID_ARGUMENTS = '{"a": 2, "b": 3}'
_CUT_OFF_ARGUMENTS = '{"a": 2, "b"'

both_modes = pytest.mark.parametrize("stream", [True, False], ids=["stream", "create"])


class Answer(BaseModel):
    answer: str


def _call(arguments: str) -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "call_1",
        "name": "add",
        "arguments": arguments,
        "status": "completed",
    }


def _message(text: str) -> dict[str, Any]:
    return {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _response(*output: dict[str, Any], status: str = "completed") -> dict[str, Any]:
    return {
        "id": "resp_1",
        "created_at": 1.0,
        "model": "gpt-6-luna",
        "object": "response",
        "output": list(output),
        "status": status,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }


def _sse(response: dict[str, Any]) -> bytes:
    events: list[dict[str, Any]] = [
        {"type": "response.created", "response": _response(status="in_progress")}
    ]
    for index, item in enumerate(response["output"]):
        events.extend(
            {"type": f"response.output_item.{phase}", "output_index": index, "item": i}
            for phase, i in (
                ("added", {**item, "status": "in_progress"}),
                ("done", item),
            )
        )
    events.append({"type": "response.completed", "response": response})
    return "".join(
        f"event: {event['type']}\n"
        f"data: {json.dumps({**event, 'sequence_number': number})}\n\n"
        for number, event in enumerate(events)
    ).encode()


def _scripted_llm(
    *replies: dict[str, Any], **kwargs: Any
) -> tuple[OpenAIResponsesLLM, list[dict[str, Any]]]:
    """An LLM whose endpoint answers each request with the next reply."""
    requests: list[dict[str, Any]] = []
    queue = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        reply = queue.pop(0)
        if body.get("stream"):
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=_sse(reply)
            )
        return httpx.Response(200, json=reply)

    llm = OpenAIResponsesLLM(
        model_name="gpt-6-luna",
        api_provider=APIProvider(name="openai", base_url="http://test", api_key="k"),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        **kwargs,
    )
    return llm, requests


async def _generate(
    llm: OpenAIResponsesLLM, *, stream: bool, **kwargs: Any
) -> Response:
    if not stream:
        return await llm.generate_response(_USER_MSG, **kwargs)
    events = [e async for e in llm.generate_response_stream(_USER_MSG, **kwargs)]
    (completed,) = [e for e in events if isinstance(e, ResponseCompleted)]
    return completed.response


class TestStrictToolCalls:
    @both_modes
    @pytest.mark.parametrize("output_schema", [None, Answer], ids=["tools", "schema"])
    @pytest.mark.asyncio
    async def test_malformed_arguments_are_resampled(
        self, stream: bool, output_schema: type[BaseModel] | None
    ) -> None:
        llm, requests = _scripted_llm(
            _response(_call(_CUT_OFF_ARGUMENTS)),
            _response(_call(_VALID_ARGUMENTS)),
            apply_tool_call_schema_via_provider=True,
            apply_output_schema_via_provider=output_schema is not None,
            retry_policy=RetryPolicy(api_retries=0, validation_retries=1),
        )

        response = await _generate(
            llm, stream=stream, tools={"add": AddTool()}, output_schema=output_schema
        )

        assert requests[0]["tools"][0]["strict"] is True
        assert len(requests) == 2
        (call,) = response.tool_call_items
        assert call.arguments == _VALID_ARGUMENTS

    @both_modes
    @pytest.mark.asyncio
    async def test_call_next_to_an_output_schema_is_replayed_as_sent(
        self, stream: bool
    ) -> None:
        call = _call(_VALID_ARGUMENTS)
        llm, _ = _scripted_llm(_response(call), apply_output_schema_via_provider=True)

        response = await _generate(
            llm, stream=stream, tools={"add": AddTool()}, output_schema=Answer
        )

        assert items_to_provider_inputs(response.tool_call_items) == [call]


class TestTextSettings:
    @both_modes
    @pytest.mark.asyncio
    async def test_output_schema_is_sent_as_strict_text_format(
        self, stream: bool
    ) -> None:
        llm, requests = _scripted_llm(
            _response(_message('{"answer": "5"}')),
            apply_output_schema_via_provider=True,
            llm_settings={"text": {"verbosity": "low"}},
        )

        response = await _generate(llm, stream=stream, output_schema=Answer)

        assert response.output_text == '{"answer": "5"}'
        text = requests[0]["text"]
        assert text["verbosity"] == "low"
        assert text["format"]["type"] == "json_schema"
        assert text["format"]["name"] == "Answer"
        assert text["format"]["strict"] is True
        assert text["format"]["schema"]["required"] == ["answer"]

    @both_modes
    @pytest.mark.asyncio
    async def test_verbosity_setting_is_sent_as_text_verbosity(
        self, stream: bool
    ) -> None:
        llm, requests = _scripted_llm(
            _response(_message("hello")), llm_settings={"verbosity": "low"}
        )

        await _generate(llm, stream=stream)

        assert requests[0]["text"] == {"verbosity": "low"}
        assert "verbosity" not in requests[0]

    @both_modes
    @pytest.mark.asyncio
    async def test_text_format_setting_conflicts_with_an_output_schema(
        self, stream: bool
    ) -> None:
        llm, requests = _scripted_llm(
            apply_output_schema_via_provider=True,
            llm_settings={"text": {"format": {"type": "text"}}},
        )

        with pytest.raises(TypeError, match=r"text\.format"):
            await _generate(llm, stream=stream, output_schema=Answer)

        assert requests == []
