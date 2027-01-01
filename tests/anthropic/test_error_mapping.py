"""Map Anthropic SDK exceptions to typed LlmError values."""

from __future__ import annotations

import anthropic
import httpx

from grasp_agents.llm_providers.anthropic.error_mapping import map_api_error
from grasp_agents.types.llm_errors import (
    LlmApiConnectionError,
    LlmApiError,
    LlmApiStatusError,
    LlmApiTimeoutError,
    LlmAuthenticationError,
    LlmBadRequestError,
    LlmContextWindowError,
    LlmInternalServerError,
    LlmNotFoundError,
    LlmQuotaExceededError,
    LlmRateLimitError,
)

_REQUEST = httpx.Request("POST", "https://api.anthropic.com/v1/messages")


def _status_error(code: int, headers: dict[str, str] | None = None) -> Exception:
    response = httpx.Response(code, request=_REQUEST, headers=headers or {})
    return anthropic.APIStatusError("boom", response=response, body=None)


class TestAnthropicErrorMapping:
    def test_timeout_maps_to_timeout(self) -> None:
        err = anthropic.APITimeoutError(request=_REQUEST)
        assert isinstance(map_api_error(err), LlmApiTimeoutError)

    def test_connection_maps_to_connection(self) -> None:
        err = anthropic.APIConnectionError(message="down", request=_REQUEST)
        assert isinstance(map_api_error(err), LlmApiConnectionError)

    def test_bare_httpx_failures_map(self) -> None:
        timeout = map_api_error(httpx.ReadTimeout("timed out", request=_REQUEST))
        reset = map_api_error(httpx.ReadError("", request=_REQUEST))

        assert isinstance(timeout, LlmApiTimeoutError)
        assert isinstance(reset, LlmApiConnectionError)
        assert str(reset) == "ReadError"

    def test_rate_limit_maps_and_parses_retry_after(self) -> None:
        mapped = map_api_error(_status_error(429, {"retry-after": "12"}))
        assert isinstance(mapped, LlmRateLimitError)
        assert mapped.retry_after == 12.0

    def test_auth_codes_map_to_authentication(self) -> None:
        assert isinstance(map_api_error(_status_error(401)), LlmAuthenticationError)
        assert isinstance(map_api_error(_status_error(403)), LlmAuthenticationError)

    def test_not_found_maps(self) -> None:
        assert isinstance(map_api_error(_status_error(404)), LlmNotFoundError)

    def test_413_maps_to_context_window(self) -> None:
        assert isinstance(map_api_error(_status_error(413)), LlmContextWindowError)

    def test_server_error_maps_to_internal(self) -> None:
        assert isinstance(map_api_error(_status_error(503)), LlmInternalServerError)

    def test_bad_request_maps(self) -> None:
        assert isinstance(map_api_error(_status_error(400)), LlmBadRequestError)

    def test_other_status_maps_to_api_status(self) -> None:
        assert isinstance(map_api_error(_status_error(418)), LlmApiStatusError)

    def test_non_anthropic_error_returns_none(self) -> None:
        assert map_api_error(ValueError("nope")) is None

    def test_bare_api_error_maps_to_api_error(self) -> None:
        # No HTTP status — must still be typed, or it skips retry and fallback.
        err = anthropic.APIError("no status", request=_REQUEST, body=None)
        assert isinstance(map_api_error(err), LlmApiError)

    def test_low_credit_balance_maps_to_quota_exceeded(self) -> None:
        # Anthropic reports a spent account as a 400, not a 429; retrying
        # will not clear it, so it must fail over instead.
        err = anthropic.APIStatusError(
            "Your credit balance is too low to access the Anthropic API",
            response=httpx.Response(400, request=_REQUEST),
            body=None,
        )
        assert isinstance(map_api_error(err), LlmQuotaExceededError)

    def test_prompt_too_long_maps_to_context_window(self) -> None:
        # Anthropic rejects an oversized prompt as a plain 400.
        err = anthropic.APIStatusError(
            "prompt is too long: 208310 tokens > 200000 maximum",
            response=httpx.Response(400, request=_REQUEST),
            body={
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "prompt is too long: 208310 tokens > 200000 maximum",
                },
            },
        )
        assert isinstance(map_api_error(err), LlmContextWindowError)

    def test_bedrock_input_too_long_maps_to_context_window(self) -> None:
        err = anthropic.APIStatusError(
            "Input is too long for requested model.",
            response=httpx.Response(400, request=_REQUEST),
            body=None,
        )
        assert isinstance(map_api_error(err), LlmContextWindowError)

    def test_plain_bad_request_is_not_context_window(self) -> None:
        assert not isinstance(map_api_error(_status_error(400)), LlmContextWindowError)
