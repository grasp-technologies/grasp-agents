"""
Shared parsing helpers for provider error-mapping modules.

Private to ``grasp_agents.llm_providers``. Kept here rather than in each
provider's ``utils.py`` because these parsers should produce identical
output across providers that all speak standard HTTP headers, or that
share the OpenAI SDK's exception shape.
"""

from __future__ import annotations

import math

import httpx
import openai

from grasp_agents.types.llm_errors import LlmApiConnectionError, LlmApiTimeoutError

_QUOTA_CODES = frozenset({"insufficient_quota", "credit_balance_too_low"})
_QUOTA_PHRASES = (
    "insufficient_quota",
    "exceeded your current quota",
    "credit balance is too low",
    "no credits remaining",
)

# Error-body codes that mean "blocked on policy grounds", as opposed to the
# same words appearing as a finish reason. ``invalid_prompt`` and
# ``content_policy_violation`` are OpenAI's; ``content_filter`` is what Azure
# OpenAI returns for a content-management-policy block.
_CONTENT_FILTER_CODES = frozenset(
    {
        "content_filter",
        "content_policy_violation",
        "invalid_prompt",
    }
)
_CONTENT_FILTER_PHRASES = (
    "content filter",
    "content policy",
    "content management policy",
    "usage policy",
    "was flagged",
    "safety system",
    "responsible ai",
)


_CONTEXT_WINDOW_CODES = frozenset({"context_length_exceeded"})
# Substrings of the providers' own overflow messages (lowercased):
# - Anthropic, 400: "prompt is too long: 220014 tokens > 200000 maximum"
# - Anthropic on Bedrock: "Input is too long for requested model."
# - Gemini, 400: "The input token count (N) exceeds the maximum number of tokens
#   allowed (M)."
# - OpenAI Responses: "Your input exceeds the context window of this model. Please
#   adjust your input and try again."
# - "maximum context length", in:
#   - OpenAI Chat Completions: "This model's maximum context length is 128000
#     tokens. However, your messages resulted in ...";
#   - OpenRouter: "This endpoint's maximum context length is 128000 tokens.
#     However, you requested about 129782 tokens ...";
#   - Mistral: "Prompt contains 65673 tokens, too large for model with 32768
#     maximum context length".
_CONTEXT_WINDOW_PHRASES = (
    "prompt is too long",
    "input is too long",
    "exceeds the maximum number of tokens allowed",
    "your input exceeds the context window of this model",
    "maximum context length",
)


def map_transport_error(
    err: httpx.TransportError,
) -> LlmApiConnectionError | LlmApiTimeoutError:
    """
    Type an httpx failure that reaches us without an SDK's own exception.

    The OpenAI and Anthropic SDKs wrap these while they send a request, but not
    while they read a streamed reply. The Gemini SDK never wraps them.
    """
    if isinstance(err, httpx.TimeoutException):
        return LlmApiTimeoutError(request=err.request)
    # A connection reset carries no message of its own.
    return LlmApiConnectionError(
        message=str(err) or type(err).__name__, request=err.request
    )


def parse_retry_after(response: httpx.Response) -> float | None:
    """
    Extract ``Retry-After`` as a float number of seconds.

    Only the integer/float form is parsed; the HTTP-date form (RFC 7231
    §7.1.3) is not supported — returns ``None`` in that case.
    Returns ``None`` if the header is absent, blank, or otherwise unparseable.
    Non-finite and negative values are rejected so callers receive a sane,
    finite delay or ``None``.
    """
    raw = response.headers.get("retry-after")
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def is_quota_message(text: str) -> bool:
    """
    Detect billing/quota exhaustion from an error message.

    The last resort, for providers that discard the structured error body:
    LiteLLM rewrites every exception with a fixed ``code``/``type``, and
    OpenAI-compatible gateways often put the marker in the message alone.
    """
    lowered = text.lower()
    return any(phrase in lowered for phrase in _QUOTA_PHRASES)


def is_quota_error(err: openai.APIError) -> bool:
    """
    Detect billing/quota exhaustion on an OpenAI-shaped SDK error.

    Distinguishes a spent account from an ordinary 429: the former never
    clears, so it must fail over instead of being retried. ``code`` and
    ``type`` are both checked — a mid-stream error frame populates only
    one of them, depending on the provider.
    """
    if err.code in _QUOTA_CODES or err.type in _QUOTA_CODES:
        return True
    return is_quota_message(str(err))


def is_content_filter_message(text: str) -> bool:
    """
    Detect a content-policy block from an error message.

    The wording is not stable — it varies with the policy category that
    fired — so this matches the phrases the variants share. Needed
    because the same block reaches us with no structured marker on
    several paths: a mid-stream error frame, a gateway that rewrites the
    body, or an SDK that exposes only the message.
    """
    lowered = text.lower()
    return any(phrase in lowered for phrase in _CONTENT_FILTER_PHRASES)


def is_context_window_message(text: str) -> bool:
    """
    Detect an input that exceeds the model's context window, from the message.

    Anthropic and Gemini carry no structured marker for it (a plain 400), and
    OpenAI-compatible gateways often drop OpenAI's ``context_length_exceeded``
    code, so the message is all that tells it apart from a malformed request.
    """
    lowered = text.lower()
    return any(phrase in lowered for phrase in _CONTEXT_WINDOW_PHRASES)


def is_context_window_error(err: openai.APIError) -> bool:
    """
    Detect a context-window overflow on an OpenAI-shaped SDK error.

    ``code`` and ``type`` are both checked — a mid-stream error frame
    populates only one of them, depending on the provider.
    """
    if err.code in _CONTEXT_WINDOW_CODES or err.type in _CONTEXT_WINDOW_CODES:
        return True
    return is_context_window_message(str(err))


def content_filter_code(err: openai.APIError) -> str | None:
    """
    The error's own content-filter marker, or ``None`` if it carries none.

    ``code`` and ``type`` are both checked — a mid-stream error frame
    populates only one of them, depending on the provider.
    """
    for marker in (err.code, err.type):
        if marker in _CONTENT_FILTER_CODES:
            return marker
    return None
