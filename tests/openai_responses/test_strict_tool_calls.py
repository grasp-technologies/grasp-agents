"""
Strict tool calls on the Responses API, through the real SDK client against a
scripted endpoint: a call whose arguments are not valid JSON is re-sampled.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from grasp_agents.llm.cloud_llm import APIProvider
from grasp_agents.llm.resilience import RetryPolicy
from grasp_agents.llm_providers.openai_responses.responses_llm import (
    OpenAIResponsesLLM,
)
from grasp_agents.types.items import InputMessageItem
from grasp_agents.types.llm_events import ResponseCompleted, ResponseRetrying
from tests._helpers import AddTool

_USER_MSG = [InputMessageItem.from_text("hi")]
_VALID_ARGUMENTS = '{"a": 2, "b": 3}'
_CUT_OFF_ARGUMENTS = '{"a": 2, "b"'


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
        apply_tool_call_schema_via_provider=True,
        retry_policy=RetryPolicy(api_retries=0, validation_retries=1),
        **kwargs,
    )
    return llm, requests


@pytest.mark.parametrize("output_schema", [None, Answer], ids=["tools", "schema"])
class TestMalformedArguments:
    @pytest.mark.asyncio
    async def test_streamed_call_is_resampled(
        self, output_schema: type[BaseModel] | None
    ) -> None:
        llm, requests = _scripted_llm(
            _response(_call(_CUT_OFF_ARGUMENTS)),
            _response(_call(_VALID_ARGUMENTS)),
            apply_output_schema_via_provider=output_schema is not None,
        )

        events = [
            event
            async for event in llm.generate_response_stream(
                _USER_MSG, tools={"add": AddTool()}, output_schema=output_schema
            )
        ]

        assert requests[0]["tools"][0]["strict"] is True
        assert len(requests) == 2
        assert len([e for e in events if isinstance(e, ResponseRetrying)]) == 1
        (completed,) = [e for e in events if isinstance(e, ResponseCompleted)]
        (call,) = completed.response.tool_call_items
        assert call.arguments == _VALID_ARGUMENTS

    @pytest.mark.asyncio
    async def test_call_is_resampled(
        self, output_schema: type[BaseModel] | None
    ) -> None:
        llm, requests = _scripted_llm(
            _response(_call(_CUT_OFF_ARGUMENTS)),
            _response(_call(_VALID_ARGUMENTS)),
            apply_output_schema_via_provider=output_schema is not None,
        )

        response = await llm.generate_response(
            _USER_MSG, tools={"add": AddTool()}, output_schema=output_schema
        )

        assert len(requests) == 2
        (call,) = response.tool_call_items
        assert call.arguments == _VALID_ARGUMENTS
