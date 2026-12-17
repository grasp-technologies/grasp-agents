import json
import logging
import os
import time
from abc import abstractmethod
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from functools import cache
from typing import Any, ClassVar, NoReturn, Required, TypedDict

import httpx
from opentelemetry.util.genai.invocation import InferenceInvocation
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError, with_config

from grasp_agents import grasp_logging
from grasp_agents.rate_limiting.rate_limiter import RateLimiter, limit_rate
from grasp_agents.telemetry.decorators import (
    calling_provider_in,
    record_chat_chunk,
    record_chat_response,
    start_chat_span,
)
from grasp_agents.tools.base import BaseTool, ToolChoice
from grasp_agents.types.errors import LLMResponseValidationError
from grasp_agents.types.items import (
    FunctionToolCallItem,
    InputItem,
    OutputItem,
    OutputMessageItem,
    ReasoningItem,
)
from grasp_agents.types.llm_errors import (
    LlmError,
    LlmErrorTuple,
    LlmInternalServerError,
    LlmResponseSchemaError,
)
from grasp_agents.types.llm_events import (
    LlmError as LlmErrorEvent,
)
from grasp_agents.types.llm_events import (
    LlmEvent,
    OutputItemDone,
    ResponseCompleted,
    ResponseFailed,
    ResponseIncomplete,
)
from grasp_agents.types.response import Response
from grasp_agents.usage_tracker import add_cost_to_usage

from .llm import LLM, LLMSettings
from .thought_signatures import (
    has_thought_signature,
    normalize_litellm_gemini_items,
    without_thought_signature,
)

logger = logging.getLogger(__name__)


def _format_usage(response: Response) -> str:
    usage = response.usage
    if usage is None:
        return "usage n/a"
    return f"{usage.input_tokens or 0:,} in / {usage.output_tokens or 0:,} out tok"


class APIProvider(TypedDict, total=False):
    name: Required[str]
    base_url: Required[str | None]
    api_key: Required[str | None]


@with_config(ConfigDict(extra="allow"))
class CloudLLMSettings(LLMSettings, total=False):
    extra_headers: dict[str, Any] | None
    extra_body: object | None
    extra_query: dict[str, Any] | None


@cache
def _settings_adapter(settings_type: type) -> TypeAdapter[Any]:
    return TypeAdapter(settings_type)


LLMRateLimiter = RateLimiter[Response | AsyncIterator[LlmEvent]]


class ApiCallParams(TypedDict, total=False):
    api_input: Required[list[Any]]
    api_tools: list[Any] | None
    api_tool_choice: Any
    api_output_schema: type
    extra_settings: dict[str, Any]


@dataclass(frozen=True)
class CloudLLM(LLM):
    # Settings TypedDict that ``llm_settings`` is validated against at
    # construction: declared keys are type-checked; undeclared keys pass
    # through to the provider untouched. ``None`` disables validation.
    _settings_type: ClassVar[Any] = CloudLLMSettings

    # The vendor of the client's own API family ("openai", "anthropic",
    # "gemini"): names the endpoint for the ``api_provider`` entry when the
    # caller supplies none, and is the default ``native_provider_name``.
    _native_provider_name: ClassVar[str | None] = None
    # Env vars holding the vendor's API key, in precedence order.
    _native_api_key_env_vars: ClassVar[tuple[str, ...]] = ()
    # Cloud platforms this provider builds a dedicated client for, configured
    # through ``platform_config``.
    _cloud_platforms: ClassVar[frozenset[str]] = frozenset()
    # Provider names that LiteLLM knows under a different one. Applies to every
    # endpoint — cloud platform or API-compatible provider alike; anything
    # unlisted prices under its own name.
    _litellm_provider_aliases: ClassVar[Mapping[str, str]] = {}

    llm_settings: CloudLLMSettings | None = None

    # The cloud platform serving the model, or ``None`` to use the vendor's own
    # SDK client — pointed by ``api_provider`` at either the vendor's endpoint
    # (the default) or any API-compatible one.
    platform: str | None = None
    # repr=False on both: they carry the resolved credentials — these must not
    # leak via repr/str (logs, tracebacks, printed configs).
    api_provider: APIProvider | None = field(default=None, repr=False)
    platform_config: Any | None = field(default=None, repr=False)

    rate_limiter: LLMRateLimiter | None = None
    http_client: httpx.AsyncClient | None = None
    default_headers: Mapping[str, str] | None = None

    apply_output_schema_via_provider: bool = False
    apply_tool_call_schema_via_provider: bool = False

    def __post_init__(self) -> None:
        self._validate_platform()

        if self.llm_settings is not None and self._settings_type is not None:
            _settings_adapter(self._settings_type).validate_python(self.llm_settings)

        if self.rate_limiter is not None:
            logger.info(
                f"[{self.__class__.__name__}] Set rate limit to "
                f"{self.rate_limiter.rpm} RPM"
            )

        if self.apply_output_schema_via_provider:
            object.__setattr__(self, "apply_tool_call_schema_via_provider", True)

    # --- Endpoint resolution ---

    def _validate_platform(self) -> None:
        if self.platform is None:
            if self.platform_config is not None:
                raise ValueError(
                    "platform_config configures a cloud platform's client, but "
                    "no platform is selected."
                )
            return

        if self.platform not in self._cloud_platforms:
            supported = (
                ", ".join(repr(p) for p in sorted(self._cloud_platforms)) or "none"
            )
            raise ValueError(
                f"{type(self).__name__} has no client for platform "
                f"{self.platform!r} (supported: {supported}). An API-compatible "
                f"endpoint is reached with platform=None and an api_provider "
                f"carrying its base_url."
            )

        if self.api_provider is not None:
            raise ValueError(
                f"Platform {self.platform!r} has a dedicated client that takes "
                f"its own credentials through platform_config; it never reads "
                f"an api_provider."
            )

    def _default_api_provider(self) -> APIProvider:
        """The vendor's own endpoint: SDK-default base URL, key from the env."""
        api_key = next(
            (key for var in self._native_api_key_env_vars if (key := os.getenv(var))),
            None,
        )
        return APIProvider(
            name=self._native_provider_name or "", base_url=None, api_key=api_key
        )

    def _resolve_provider_name(self) -> str | None:
        """
        Name of the provider actually serving the model.

        The selected cloud platform, else the ``api_provider`` if it points
        somewhere other than the vendor's own endpoint (an ``api_provider``
        without a ``base_url`` is credentials for that endpoint, not a different
        provider), else the vendor itself.
        """
        if self.platform is not None:
            return self.platform
        if self.api_provider is not None and self.api_provider.get("base_url"):
            return self.api_provider.get("name") or self._native_provider_name
        return self._native_provider_name

    def _resolve_litellm_provider(self) -> str | None:
        """
        Pricing/capability identity of the endpoint actually serving the model.

        Every provider has its own model IDs and cost tables, so the vendor's
        identity holds only for the vendor's own endpoint. Pass
        ``litellm_provider`` explicitly to pin it.
        """
        if self.litellm_provider is not None:
            return self.litellm_provider
        name = self._resolve_provider_name()
        if name is None:
            return None
        return self._litellm_provider_aliases.get(name, name)

    # --- Provider API layer (abstract) ---

    @abstractmethod
    async def _get_api_response(
        self,
        api_input: list[Any],
        *,
        api_tools: list[Any] | None = None,
        api_tool_choice: Any | None = None,
        api_output_schema: type | None = None,
        **api_llm_settings: Any,
    ) -> Any: ...

    @abstractmethod
    async def _get_api_stream(
        self,
        api_input: list[Any],
        *,
        api_tools: list[Any] | None = None,
        api_tool_choice: Any | None = None,
        api_output_schema: type | None = None,
        **api_llm_settings: Any,
    ) -> AsyncIterator[Any]: ...

    # --- Conversion layer (abstract) ---

    @abstractmethod
    def _convert_api_response(self, raw: Any) -> Response: ...

    @abstractmethod
    async def _convert_api_stream(
        self, api_stream: AsyncIterator[Any]
    ) -> AsyncIterator[LlmEvent]:
        yield NotImplemented

    # --- Input preparation ---

    @abstractmethod
    def _make_api_input(
        self,
        input: Sequence[InputItem],  # ruff: ignore[builtin-argument-shadowing]
        tools: Mapping[str, BaseTool[BaseModel, Any, Any]] | None = None,
        tool_choice: ToolChoice | None = None,
        output_schema: Any | None = None,
        **extra_llm_settings: Any,
    ) -> ApiCallParams: ...

    # --- Error mapping ---

    def _map_api_error(self, err: Exception) -> LlmError | None:
        """
        Map a provider SDK exception to an LlmError subclass.

        Override in provider subclasses. An override must return a typed
        error for *every* exception its SDK can raise — the retry and
        fallback layers act only on ``LlmErrorTuple``, so anything left
        unmapped is fatal and skips both. Return None only for exceptions
        that did not come from the SDK (a bug in our own code), which
        should propagate untouched rather than be retried.
        """
        del err
        return None

    def _raise_mapped(
        self, err: Exception, *, output_schema: Any | None = None
    ) -> NoReturn:
        if isinstance(err, LlmErrorTuple):
            # Already typed — re-mapping is lossy (``LlmContextWindowError``
            # would degrade to ``LlmBadRequestError``, ``retry_after`` would
            # be dropped) because our types subclass the OpenAI SDK's.
            raise err
        mapped = self._map_api_error(err)
        if mapped is not None:
            raise mapped from err
        if isinstance(err, (ValidationError, json.JSONDecodeError)):
            # Model output the SDK itself failed to parse: structured output
            # that did not match the schema, or JSON it could not decode,
            # such as a strict tool call's malformed arguments. SDKs parse
            # both outside their own error handling, so they arrive as a bare
            # pydantic or json error. Re-sampling the same model is the
            # recovery, so it must reach the validation-retry layer rather
            # than the API-retry and fallback layers.
            raise LLMResponseValidationError(str(err), output_schema) from err
        raise err

    # --- Cost stamping ---

    def _stamp_cost(self, response: Response) -> None:
        """
        Stamp the response's cost with THIS model's pricing identity.

        Called at response-production time, so cost attribution is correct
        however the LLM is composed: under a FallbackLLM, the serving
        member prices its own response — never the ``model_name`` the
        composite reports. Cost is an API-provider concern, which is why
        stamping lives here and not on the base ``LLM`` (a local or mock
        LLM with token usage has no price, and looking one up would warn
        on every call).
        """
        usage = response.usage
        if usage is not None and usage.cost is None and self.model_name:
            add_cost_to_usage(
                usage,
                model_name=self.model_name,
                litellm_provider=self.litellm_provider,
            )

    @property
    def native_provider_name(self) -> str | None:
        """
        Vendor of this model ("openai", "anthropic", "gemini"), whatever
        platform serves it. With ``platform`` it names the backend that
        verifies the model's reasoning payloads: stamped on the items the
        model produces, and used to keep reasoning another backend signed out
        of its requests. ``None`` stamps and drops nothing.
        """
        return self._native_provider_name

    # --- Native provider name stamping ---

    def _stamp_item_native_provider_name(self, item: OutputItem) -> None:
        """
        Stamp an untagged item with THIS model's native provider name and
        platform.

        Only items whose payload the producing company's backend verifies are
        stamped: reasoning items always, message and tool-call items when they
        carry a thought signature.
        """
        if isinstance(item, (OutputMessageItem, FunctionToolCallItem)):
            if not has_thought_signature(item):
                return
        elif not isinstance(item, ReasoningItem):
            return
        if item.native_provider_name is None:
            item.native_provider_name = self.native_provider_name
            item.platform = self.platform

    def _stamp_native_provider_name(self, response: Response) -> None:
        """Stamp untagged response items with THIS model's native provider name."""
        for item in response.output:
            self._stamp_item_native_provider_name(item)

    def _finalize_response(self, response: Response) -> None:
        self._stamp_cost(response)
        self._stamp_native_provider_name(response)

    # --- Foreign reasoning ---

    def _drop_foreign_reasoning(
        self,
        input: Sequence[InputItem],  # ruff: ignore[builtin-argument-shadowing]
    ) -> Sequence[InputItem]:
        """
        Keep out of the request any reasoning payload only a foreign backend
        can verify.

        An item is foreign when its native provider name or platform differs
        from THIS model's: a platform encrypts reasoning with its own keys, and
        one platform serves several vendors. A foreign reasoning item is
        dropped whole: providers verify reasoning payloads server-side, so a
        foreign one is rejected at the wire and nothing is left of the item
        once its payload is gone. An untagged reasoning item carrying an
        encrypted payload is dropped too: no backend is known to have signed
        it. A foreign-tagged message or tool call is
        instead forwarded as a copy without its thought signature — dropping it
        would break tool-call pairing and lose the text. The caller's items are
        never modified, so the signature is still there if a later turn goes
        back to the model that produced it. Other untagged items (name
        ``None``) pass through as they are.
        """
        native_provider_name = self.native_provider_name
        if native_provider_name is None:
            return input
        own = (native_provider_name, self.platform)

        kept: list[InputItem] = []
        for item in input:
            if isinstance(item, ReasoningItem):
                if (item.native_provider_name, item.platform) == own or (
                    item.native_provider_name is None and not item.encrypted_content
                ):
                    kept.append(item)
            elif (
                isinstance(item, (OutputMessageItem, FunctionToolCallItem))
                and item.native_provider_name is not None
                and (item.native_provider_name, item.platform) != own
                and has_thought_signature(item)
            ):
                kept.append(without_thought_signature(item))
            else:
                kept.append(item)

        return kept

    # --- LLM interface implementation ---

    def __init_subclass__(cls, **kwargs: Any):
        super().__init_subclass__(**kwargs)

        if "_get_api_response" in cls.__dict__:
            cls._get_api_response = limit_rate(cls._get_api_response)  # type: ignore[method-assign]

        if "_get_api_stream" in cls.__dict__:
            cls._get_api_stream = limit_rate(cls._get_api_stream)  # type: ignore[method-assign]

    async def _generate_response_once(
        self,
        input: Sequence[InputItem],  # ruff: ignore[builtin-argument-shadowing]
        *,
        tools: Mapping[str, BaseTool[BaseModel, Any, Any]] | None = None,
        output_schema: Any | None = None,
        tool_choice: ToolChoice | None = None,
        **extra_llm_settings: Any,
    ) -> Response:
        with self._start_chat_span(
            input,
            extra_llm_settings,
            tools=tools,
            tool_choice=tool_choice,
            output_schema=output_schema,
        ) as invocation:
            response = await self._call_provider(
                invocation,
                input,
                tools=tools,
                output_schema=output_schema,
                tool_choice=tool_choice,
                **extra_llm_settings,
            )
            record_chat_response(invocation, response)
        return response

    async def _generate_response_stream_once(
        self,
        input: Sequence[InputItem],  # ruff: ignore[builtin-argument-shadowing]
        *,
        tools: Mapping[str, BaseTool[BaseModel, Any, Any]] | None = None,
        output_schema: Any | None = None,
        tool_choice: ToolChoice | None = None,
        **extra_llm_settings: Any,
    ) -> AsyncIterator[LlmEvent]:
        with self._start_chat_span(
            input,
            extra_llm_settings,
            tools=tools,
            tool_choice=tool_choice,
            output_schema=output_schema,
        ) as invocation:
            async for event in self._call_provider_stream(
                invocation,
                input,
                tools=tools,
                output_schema=output_schema,
                tool_choice=tool_choice,
                **extra_llm_settings,
            ):
                record_chat_chunk(invocation)
                if isinstance(event, (ResponseCompleted, ResponseIncomplete)):
                    record_chat_response(invocation, event.response)
                yield event  # ruff: ignore[yield-in-context-manager-in-async-generator]

    def _start_chat_span(
        self,
        input_items: Sequence[InputItem],
        extra_llm_settings: Mapping[str, Any],
        *,
        tools: Mapping[str, BaseTool[BaseModel, Any, Any]] | None,
        tool_choice: ToolChoice | None,
        output_schema: Any | None,
    ) -> AbstractContextManager[InferenceInvocation | None]:
        settings = {**(self.llm_settings or {}), **extra_llm_settings}
        return start_chat_span(
            self.model_name,
            self._resolve_provider_name(),
            settings,
            input_items,
            tools=tools,
            tool_choice=tool_choice,
            output_schema=output_schema
            if self.apply_output_schema_via_provider
            else None,
        )

    async def _call_provider(
        self,
        invocation: InferenceInvocation | None,
        input: Sequence[InputItem],  # ruff: ignore[builtin-argument-shadowing]
        *,
        tools: Mapping[str, BaseTool[BaseModel, Any, Any]] | None = None,
        output_schema: Any | None = None,
        tool_choice: ToolChoice | None = None,
        **extra_llm_settings: Any,
    ) -> Response:
        input = self._drop_foreign_reasoning(  # ruff: ignore[builtin-variable-shadowing]
            normalize_litellm_gemini_items(input)
        )

        api_kwargs = self._make_api_input(
            input,
            tools=tools,
            tool_choice=tool_choice,
            output_schema=output_schema,
            **extra_llm_settings,
        )
        extra_settings = api_kwargs.pop("extra_settings", {})
        if not self.apply_output_schema_via_provider:
            api_kwargs.pop("api_output_schema", None)

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "llm %s: request (%d input items, %d tools): %s",
                self.model_name,
                len(input),
                len(tools) if tools else 0,
                grasp_logging.body_for_log(
                    repr(api_kwargs), full=grasp_logging.LOG_LLM_INPUT
                ),
            )

        t0 = time.monotonic()
        try:
            with calling_provider_in(invocation):
                raw = await self._get_api_response(**api_kwargs, **extra_settings)
        except Exception as err:
            self._raise_mapped(err, output_schema=output_schema)
        try:
            response = self._convert_api_response(raw)
        except ValidationError as err:
            # Our types rejected what the provider returned: not a structured
            # output to re-sample, and not a transient failure to retry.
            raise LlmResponseSchemaError(
                f"llm {self.model_name}: response failed validation: {err}"
            ) from err
        except Exception as err:
            # A 200 response can carry an error body (e.g. ``CompletionError``)
            # that must reach retry/fallback as a typed LlmError.
            self._raise_mapped(err, output_schema=output_schema)

        self._finalize_response(response)
        logger.info(
            "llm %s → %s in %.2fs",
            self.model_name,
            _format_usage(response),
            time.monotonic() - t0,
        )
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "llm %s response: %s",
                self.model_name,
                grasp_logging.body_for_log(
                    response.output_text or "", full=grasp_logging.LOG_LLM_OUTPUT
                ),
            )
        return response

    async def _call_provider_stream(
        self,
        invocation: InferenceInvocation | None,
        input: Sequence[InputItem],  # ruff: ignore[builtin-argument-shadowing]
        *,
        tools: Mapping[str, BaseTool[BaseModel, Any, Any]] | None = None,
        output_schema: Any | None = None,
        tool_choice: ToolChoice | None = None,
        **extra_llm_settings: Any,
    ) -> AsyncIterator[LlmEvent]:
        input = self._drop_foreign_reasoning(  # ruff: ignore[builtin-variable-shadowing]
            normalize_litellm_gemini_items(input)
        )

        api_kwargs = self._make_api_input(
            input,
            tools=tools,
            tool_choice=tool_choice,
            output_schema=output_schema,
            **extra_llm_settings,
        )

        extra_settings = api_kwargs.pop("extra_settings", {})
        if not self.apply_output_schema_via_provider:
            api_kwargs.pop("api_output_schema", None)

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "llm %s: streaming request (%d input items, %d tools): %s",
                self.model_name,
                len(input),
                len(tools) if tools else 0,
                grasp_logging.body_for_log(
                    repr(api_kwargs), full=grasp_logging.LOG_LLM_INPUT
                ),
            )

        t0 = time.monotonic()
        try:
            with calling_provider_in(invocation):
                api_stream = await self._get_api_stream(**api_kwargs, **extra_settings)
        except Exception as err:
            self._raise_mapped(err, output_schema=output_schema)

        # Provider SDKs typically defer the HTTP request to the first iteration
        # of a lazily-returned stream, so SDK errors can surface here rather
        # than at acquisition — map them too, or the retry/fallback layers
        # (which catch only LlmErrorTuple) never see streaming failures.
        event_stream = self._convert_api_stream(api_stream)
        terminal_seen = False
        stream_error: LlmErrorEvent | None = None
        while True:
            try:
                with calling_provider_in(invocation):
                    event = await anext(event_stream)
            except StopAsyncIteration:
                break
            except Exception as err:
                self._raise_mapped(err, output_schema=output_schema)
            if isinstance(event, ResponseFailed):
                # A terminal failure delivered as a stream event, not an
                # exception — surface it as a typed, retryable error here so
                # the retry/fallback layers engage (and the caller never ends
                # up with no final response at all).
                error = event.response.error
                message = error.message if error else "response failed"
                raise self._streamed_failure(f"Streamed response failed: {message}")
            if isinstance(event, LlmErrorEvent):
                stream_error = event
            if isinstance(event, OutputItemDone):
                # Streamed items are consumed as they arrive, and a converter
                # is free to hand out objects distinct from the ones in the
                # terminal response, so each item is stamped where it flows
                # rather than only on the response it ends up in.
                self._stamp_item_native_provider_name(event.item)
            if isinstance(event, (ResponseCompleted, ResponseIncomplete)):
                terminal_seen = True
                self._finalize_response(event.response)
                logger.info(
                    "llm %s → %s in %.2fs (streamed)",
                    self.model_name,
                    _format_usage(event.response),
                    time.monotonic() - t0,
                )
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "llm %s response: %s",
                        self.model_name,
                        grasp_logging.body_for_log(
                            event.response.output_text or "",
                            full=grasp_logging.LOG_LLM_OUTPUT,
                        ),
                    )
            yield event

        if not terminal_seen:
            # The SDK doesn't raise when a stream ends after an ``error`` event
            # or with no terminal event; fail so retries and fallback engage.
            detail = (
                f"{stream_error.code or 'error'}: {stream_error.message}"
                if stream_error is not None
                else "no error event received"
            )
            raise self._streamed_failure(
                f"Stream ended without a terminal response event ({detail})"
            )

    def _streamed_failure(self, message: str) -> LlmInternalServerError:
        # The error type requires a request; it only names the endpoint.
        endpoint = self.api_provider.get("base_url") if self.api_provider else None
        return LlmInternalServerError(
            message,
            response=httpx.Response(
                status_code=502, request=httpx.Request("POST", endpoint or "/")
            ),
            body=None,
        )
