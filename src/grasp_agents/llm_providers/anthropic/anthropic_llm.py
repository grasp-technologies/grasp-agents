"""Native Anthropic Messages API provider."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypedDict

from anthropic import AsyncAnthropic
from anthropic._types import (
    omit,  # type: ignore[import]  # ruff: ignore[import-private-name]
)
from anthropic.types import (
    CacheControlEphemeralParam,
    MetadataParam,
    OutputConfigParam,
    ThinkingConfigParam,
    WebFetchTool20260209Param,
    WebSearchTool20250305Param,
    WebSearchTool20260209Param,
)
from pydantic import ConfigDict, with_config

from grasp_agents.llm.cloud_llm import (
    ApiCallParams,
    APIProvider,
    CloudLLM,
    CloudLLMSettings,
)
from grasp_agents.llm.model_info import get_model_capabilities

from .error_mapping import map_api_error
from .llm_event_converters import AnthropicStreamConverter
from .provider_output_to_response import provider_output_to_response
from .response_to_provider_inputs import items_to_provider_inputs
from .tool_converters import to_api_tool, to_api_tool_choice

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping, Sequence

    from anthropic import (
        AsyncAnthropicBedrock,  # pyright: ignore[reportPrivateImportUsage]
        AsyncAnthropicBedrockMantle,  # pyright: ignore[reportPrivateImportUsage]
        AsyncAnthropicVertex,  # pyright: ignore[reportPrivateImportUsage]
    )
    from pydantic import BaseModel

    from grasp_agents.llm_providers.bedrock import BedrockClientConfig
    from grasp_agents.tools.base import BaseTool, ToolChoice
    from grasp_agents.types.items import InputItem
    from grasp_agents.types.llm_errors import LlmError
    from grasp_agents.types.llm_events import LlmEvent
    from grasp_agents.types.response import Response

    from . import (
        AnthropicMessage,
        AnthropicStreamEvent,
        ToolChoiceParam,
        ToolParam,
    )

logger = logging.getLogger(__name__)

# Fallback ``max_tokens`` when the model's output cap is unknown. Known models
# use their own cap from the pricing/capability registry — sending a value
# above the cap is a hard 400 on the Messages API.
DEFAULT_MAX_TOKENS = 32768

_DEFAULT_CACHE_CONTROL: CacheControlEphemeralParam = {"type": "ephemeral"}

WebSearchToolParam = WebSearchTool20260209Param | WebSearchTool20250305Param
WebFetchToolParam = WebFetchTool20260209Param

AnthropicCloudPlatform = Literal["bedrock", "bedrock_mantle", "vertex"]

_BEDROCK_INSTALL_HINT = (
    "AWS Bedrock support is unavailable. Install it with "
    "`pip install 'grasp_agents[bedrock]'` (and use a recent anthropic SDK for "
    "the 'bedrock_mantle' endpoint)."
)
_VERTEX_INSTALL_HINT = (
    "Google Vertex AI support is unavailable. Install it with "
    "`pip install 'grasp_agents[vertex]'`."
)


@with_config(ConfigDict(extra="allow"))
class AnthropicLLMSettings(CloudLLMSettings, total=False):
    max_tokens: int
    thinking: ThinkingConfigParam | None
    stop_sequences: list[str] | None
    top_k: int | None

    web_search: WebSearchToolParam | None
    web_fetch: WebFetchToolParam | None

    # Structured outputs sent directly (the manual escape hatch). When
    # ``apply_output_schema_via_provider`` is set the schema travels via the
    # separate ``output_schema`` channel (``messages.parse``) instead.
    output_config: OutputConfigParam | None

    # Caches the whole prompt up to its last block on every request, so each
    # turn of an agent loop (and a compaction summary request) reads the
    # conversation the previous request wrote. Defaults to
    # ``{"type": "ephemeral"}`` (5 minutes) on every platform; ``None`` turns it
    # off. Bedrock rejects it for Claude Opus 4.6 and older models: set ``None``
    # there.
    cache_control: CacheControlEphemeralParam | None

    metadata: MetadataParam | None
    service_tier: Literal["auto", "standard_only"] | None
    container: str | None
    inference_geo: str | None


class VertexClientConfig(TypedDict, total=False):
    """
    Client args for ``platform="vertex"``.

    Unset values fall back to Application Default Credentials and the SDK env
    vars (``ANTHROPIC_VERTEX_PROJECT_ID`` / ``CLOUD_ML_REGION``).
    """

    project_id: str
    region: str
    access_token: str
    credentials: Any
    base_url: str


@dataclass(frozen=True)
class AnthropicLLM(CloudLLM):
    _settings_type: ClassVar[Any] = AnthropicLLMSettings

    _native_provider_name: ClassVar[str] = "anthropic"
    _native_api_key_env_vars: ClassVar[tuple[str, ...]] = ("ANTHROPIC_API_KEY",)
    _cloud_platforms: ClassVar[frozenset[str]] = frozenset(
        {"bedrock", "bedrock_mantle", "vertex"}
    )
    _litellm_provider_aliases: ClassVar[Mapping[str, str]] = {"vertex": "vertex_ai"}
    _deferred_tools_providers: ClassVar[frozenset[str]] = frozenset(
        {"anthropic", "bedrock", "bedrock_mantle", "vertex"}
    )

    llm_settings: AnthropicLLMSettings | None = None

    # Matches the SDK default. A long generation (large max_tokens, extended
    # thinking) easily exceeds one minute; a short client timeout makes it
    # fail deterministically through every retry and fallback.
    anthropic_client_timeout: float = 600.0
    # SDK-level retries default to 0: ``LLM.retry_policy`` is the retry
    # system, and a non-zero value here would multiply with it.
    anthropic_client_max_retries: int = 0
    # Escape hatch: forwarded verbatim to the underlying client constructor
    # (direct / Bedrock / Vertex) for SDK-specific args not in platform_config.
    extra_anthropic_client_params: dict[str, Any] | None = None

    # A cloud platform hosting the Messages API, or ``None`` for the direct
    # client — pointed by ``api_provider`` at api.anthropic.com (the default) or
    # at any endpoint speaking the Messages API.
    platform: AnthropicCloudPlatform | None = None
    # Client args for the selected cloud platform: a ``BedrockClientConfig``
    # for "bedrock"/"bedrock_mantle", a ``VertexClientConfig`` for "vertex".
    # May carry secrets — kept out of repr.
    platform_config: BedrockClientConfig | VertexClientConfig | None = field(
        default=None, repr=False
    )

    client: (
        AsyncAnthropic
        | AsyncAnthropicBedrock
        | AsyncAnthropicVertex
        | AsyncAnthropicBedrockMantle
    ) = field(init=False)
    _default_max_tokens: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()

        # Client args whose role is identical across the direct / Bedrock /
        # Vertex clients (so nothing the caller configured is dropped);
        # ``extra_anthropic_client_params`` has the last word on all of them.
        common: dict[str, Any] = {
            "timeout": self.anthropic_client_timeout,
            "max_retries": self.anthropic_client_max_retries,
        }
        if self.http_client is not None:
            common["http_client"] = self.http_client
        if self.default_headers is not None:
            common["default_headers"] = self.default_headers

        config: dict[str, Any] = dict(self.platform_config or {})
        extra: dict[str, Any] = dict(self.extra_anthropic_client_params or {})

        _client: (
            AsyncAnthropic
            | AsyncAnthropicBedrock
            | AsyncAnthropicVertex
            | AsyncAnthropicBedrockMantle
        )
        if self.platform in {"bedrock", "bedrock_mantle"}:
            try:
                from anthropic import (  # ruff: ignore[import-outside-top-level]
                    AsyncAnthropicBedrock,  # pyright: ignore[reportPrivateImportUsage]
                    AsyncAnthropicBedrockMantle,  # pyright: ignore[reportPrivateImportUsage]
                )
            except ImportError as err:
                raise ImportError(_BEDROCK_INSTALL_HINT) from err

            bedrock_cls = (
                AsyncAnthropicBedrockMantle
                if self.platform == "bedrock_mantle"
                else AsyncAnthropicBedrock
            )
            _client = bedrock_cls(**{**common, **config, **extra})
            _api_provider = APIProvider(
                name=self.platform,
                base_url=config.get("base_url"),
                api_key=config.get("api_key"),
            )

        elif self.platform == "vertex":
            try:
                from anthropic import (  # ruff: ignore[import-outside-top-level]
                    AsyncAnthropicVertex,  # pyright: ignore[reportPrivateImportUsage]
                )
            except ImportError as err:
                raise ImportError(_VERTEX_INSTALL_HINT) from err

            _client = AsyncAnthropicVertex(**{**common, **config, **extra})
            _api_provider = APIProvider(
                name=self.platform,
                base_url=config.get("base_url"),
                api_key=config.get("access_token"),
            )

        else:
            # api.anthropic.com, or any endpoint speaking the Messages API.
            _api_provider = self.api_provider or self._default_api_provider()
            client_params: dict[str, Any] = {
                "api_key": _api_provider.get("api_key"),
                "base_url": _api_provider.get("base_url"),
                **common,
                **extra,
            }
            _client = AsyncAnthropic(**client_params)

        _litellm_provider = self._resolve_litellm_provider()
        cap = get_model_capabilities(
            self.model_name, _litellm_provider
        ).max_output_tokens

        object.__setattr__(self, "litellm_provider", _litellm_provider)
        object.__setattr__(self, "api_provider", _api_provider)
        object.__setattr__(self, "client", _client)
        object.__setattr__(self, "_default_max_tokens", cap or DEFAULT_MAX_TOKENS)

    # --- Input preparation ---

    def _make_api_input(  # type: ignore[override]
        self,
        input: Sequence[InputItem],  # ruff: ignore[builtin-argument-shadowing]
        tools: Mapping[str, BaseTool[BaseModel, Any, Any]] | None = None,
        tool_choice: ToolChoice | None = None,
        output_schema: type | None = None,
        deferred_tools: Mapping[str, BaseTool[BaseModel, Any, Any]] | None = None,
        **extra_llm_settings: Any,
    ) -> ApiCallParams:
        system, messages = items_to_provider_inputs(
            input, deferred_tools=deferred_tools or ()
        )

        # Every deferred tool is declared from the first request on: a tool added
        # to the list during a conversation would invalidate the prompt cache.
        strict = self.apply_tool_call_schema_via_provider
        api_tools: list[ToolParam | Any] | None = [
            to_api_tool(tool, strict=strict, deferred=deferred)
            for deferred, declared in ((False, tools), (True, deferred_tools))
            for tool in (declared or {}).values()
        ] or None

        api_tool_choice: ToolChoiceParam | None = None
        if tool_choice is not None:
            api_tool_choice = to_api_tool_choice(tool_choice)

        merged: dict[str, Any] = dict(self.llm_settings or {})
        merged.update(extra_llm_settings)
        if "cache_control" not in merged:
            merged["cache_control"] = _DEFAULT_CACHE_CONTROL
        if merged.get("cache_control", ...) is None:
            del merged["cache_control"]

        # Server-side tools: go into the tools list
        web_search_tool_param: WebSearchToolParam | None = merged.pop(
            "web_search", None
        )
        if web_search_tool_param is not None:
            api_tools = api_tools or []
            api_tools.append(web_search_tool_param)

        web_fetch_tool_param: WebFetchToolParam | None = merged.pop("web_fetch", None)
        if web_fetch_tool_param is not None:
            api_tools = api_tools or []
            api_tools.append(web_fetch_tool_param)

        extra_settings: dict[str, Any] = {}
        if system is not None:
            extra_settings["system"] = system

        if merged:
            extra_settings.update(merged)

        api_kwargs: ApiCallParams = ApiCallParams(
            api_input=messages,
            api_tools=api_tools,
            api_tool_choice=api_tool_choice,
        )
        if output_schema is not None:
            api_kwargs["api_output_schema"] = output_schema
        if extra_settings:
            api_kwargs["extra_settings"] = extra_settings

        return api_kwargs

    # --- Error mapping ---

    def _map_api_error(self, err: Exception) -> LlmError | None:
        return map_api_error(err)

    # --- Provider API layer ---

    async def _get_api_response(
        self,
        api_input: list[Any],
        *,
        api_tools: list[Any] | None = None,
        api_tool_choice: Any | None = None,
        api_output_schema: Any | None = None,
        **api_llm_settings: Any,
    ) -> AnthropicMessage:
        max_tokens: int = (
            api_llm_settings.pop("max_tokens", None) or self._default_max_tokens
        )

        if self.apply_output_schema_via_provider:
            # ``parse`` takes no ``cache_control`` argument; send it in the body.
            cache_control = api_llm_settings.pop("cache_control", None)
            if cache_control is not None:
                api_llm_settings["extra_body"] = {
                    **(api_llm_settings.get("extra_body") or {}),
                    "cache_control": cache_control,
                }
            return await self.client.messages.parse(
                max_tokens=max_tokens,
                messages=api_input,
                model=self.model_name,
                stream=False,
                output_format=api_output_schema or omit,
                tools=api_tools or omit,
                tool_choice=api_tool_choice or omit,
                **api_llm_settings,
            )

        return await self.client.messages.create(
            max_tokens=max_tokens,
            messages=api_input,
            model=self.model_name,
            stream=False,
            tools=api_tools or omit,
            tool_choice=api_tool_choice or omit,
            **api_llm_settings,
        )

    async def _get_api_stream(
        self,
        api_input: list[Any],
        *,
        api_tools: list[Any] | None = None,
        api_tool_choice: Any | None = None,
        api_output_schema: Any | None = None,
        **api_llm_settings: Any,
    ) -> AsyncIterator[AnthropicStreamEvent]:
        max_tokens: int = (
            api_llm_settings.pop("max_tokens", None) or self._default_max_tokens
        )

        async def iterator() -> AsyncIterator[AnthropicStreamEvent]:
            async with self.client.messages.stream(
                max_tokens=max_tokens,
                messages=api_input,
                model=self.model_name,
                output_format=api_output_schema or omit,
                tools=api_tools or omit,
                tool_choice=api_tool_choice or omit,
                **api_llm_settings,
            ) as stream:
                async for event in stream:
                    yield event  # type: ignore[misc]

        return iterator()

    # --- Conversion layer ---

    def _convert_api_response(self, raw: Any) -> Response:
        return provider_output_to_response(raw)

    async def _convert_api_stream(
        self, api_stream: AsyncIterator[Any]
    ) -> AsyncIterator[LlmEvent]:
        converter = AnthropicStreamConverter()
        async for event in converter.convert(api_stream):
            yield event
