import logging
from collections.abc import AsyncIterator, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, cast

from openai import AsyncAzureOpenAI, AsyncOpenAI
from openai._types import omit  # ruff: ignore[import-private-name]
from openai.lib._parsing._responses import (  # ruff: ignore[import-private-name]
    type_to_text_format_param,
)
from openai.types.responses import (
    Response,
    ResponseIncludable,
    ResponseStreamEvent,
    ResponseTextConfigParam,
)
from openai.types.responses.response_create_params import (
    ContextManagement as ResponsesContextManagement,
)
from openai.types.responses.response_create_params import (
    Conversation as ResponsesConversation,
)
from openai.types.responses.response_create_params import (
    Moderation as ResponsesModeration,
)
from openai.types.responses.response_create_params import (
    PromptCacheOptions as ResponsesPromptCacheOptions,
)
from openai.types.responses.response_create_params import (
    StreamOptions as ResponsesStreamOptionsParam,
)
from openai.types.responses.response_create_params import (
    ToolChoice as ResponseToolChoice,
)
from openai.types.responses.response_input_item_param import (
    ResponseInputItemParam,
)
from openai.types.responses.tool_param import (
    ToolParam as ResponsesToolParam,
)
from openai.types.responses.web_search_preview_tool_param import (
    WebSearchPreviewToolParam,
)
from openai.types.responses.web_search_tool_param import WebSearchToolParam
from openai.types.shared import Reasoning
from openai.types.shared_params import Metadata
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError, with_config

from grasp_agents.llm.cloud_llm import (
    ApiCallParams,
    APIProvider,
    CloudLLM,
    CloudLLMSettings,
)
from grasp_agents.llm_providers.bedrock import BedrockClientConfig
from grasp_agents.llm_providers.openai_completions.completions_llm import (
    AzureClientConfig,
    OpenAICloudPlatform,
    make_bedrock_openai_client,
)
from grasp_agents.tools.base import BaseTool, ToolChoice
from grasp_agents.types.items import InputItem
from grasp_agents.types.llm_errors import LlmError, LlmResponseSchemaError
from grasp_agents.types.llm_events import LlmEvent
from grasp_agents.types.response import Response as InternalResponse

from .error_mapping import map_api_error
from .response_to_provider_inputs import items_to_provider_inputs
from .tool_converters import to_api_tool, to_api_tool_choice

logger = logging.getLogger(__name__)

_STREAM_EVENT_ADAPTER: TypeAdapter[LlmEvent] = TypeAdapter(LlmEvent)
_TERMINAL_EVENT_TYPES = frozenset(
    {"response.completed", "response.incomplete", "response.failed"}
)

# Caller-appended tool-output item types (user / system messages are matched
# by role below). ``function_call_output`` is the only one the framework emits
# (``FunctionToolOutputItem.type``). If other caller-output round-trips are
# ever routed through this provider (computer-use, custom tools, MCP approval),
# add their types here too — otherwise the backward walk stops too early and
# drops a trailing output, which the API rejects.
_NEW_INPUT_ITEM_TYPES = frozenset({"function_call_output"})


def _items_after_last_response(
    api_input: list[ResponseInputItemParam],
) -> list[ResponseInputItemParam]:
    """
    The trailing input items that postdate the model's last output.

    With ``previous_response_id``, the API already holds the prior turns
    server-side, so only the new items may be sent — but *all* of them:
    slicing to a single item drops sibling tool outputs of a parallel
    tool-call batch and the API rejects the request.
    """
    start = len(api_input)
    for i in range(len(api_input) - 1, -1, -1):
        # The union's TypedDicts share no guaranteed "type"/"role" key —
        # probe as a plain mapping.
        item = cast("Mapping[str, Any]", api_input[i])
        item_type = item.get("type", "message")
        is_new_input = item_type in _NEW_INPUT_ITEM_TYPES or (
            item_type == "message"
            and item.get("role") in {"user", "system", "developer"}
        )
        if not is_new_input:
            break
        start = i
    return api_input[start:]


def _to_create_settings(
    api_llm_settings: Mapping[str, Any], output_schema: type | None
) -> dict[str, Any]:
    """
    The settings as ``responses.create`` takes them: ``output_schema`` as the
    strict ``text.format``, and the ``verbosity`` setting as ``text.verbosity``.

    Requests go through ``responses.create``, never the SDK's ``parse`` /
    ``stream`` helpers: those also ``json.loads`` every strict tool call's
    arguments, and a malformed one raises from inside the SDK before
    ``_validate_tool_calls`` can re-sample it.
    """
    settings = dict(api_llm_settings)
    text = dict(settings.get("text") or {})
    verbosity = settings.pop("verbosity", None)
    if verbosity is not None:
        text.setdefault("verbosity", verbosity)
    if output_schema is not None:
        if "format" in text:
            raise TypeError("Cannot combine text.format with an output schema")
        text["format"] = type_to_text_format_param(output_schema)
    if text:
        settings["text"] = text
    return settings


VerbosityLevel = Literal["low", "medium", "high"]
PromptCacheRetention = Literal["in_memory", "24h"]
Truncation = Literal["auto", "disabled"]
ServiceTier = Literal["auto", "default", "flex", "scale", "priority"]


@with_config(ConfigDict(extra="allow"))
class OpenAIResponsesLLMSettings(CloudLLMSettings, total=False):
    reasoning: Reasoning
    verbosity: VerbosityLevel | None
    parallel_tool_calls: bool
    max_output_tokens: int
    max_tool_calls: int | None
    top_logprobs: int | None

    prompt_cache_key: str
    prompt_cache_retention: PromptCacheRetention | None
    prompt_cache_options: ResponsesPromptCacheOptions | None

    context_management: Iterable[ResponsesContextManagement] | None
    truncation: Truncation | None
    include: list[ResponseIncludable] | None

    web_search: WebSearchToolParam | WebSearchPreviewToolParam | None

    text: ResponseTextConfigParam
    stream_options: ResponsesStreamOptionsParam | None
    safety_identifier: str
    moderation: ResponsesModeration | None
    service_tier: ServiceTier | None
    metadata: Metadata | None
    store: bool | None
    user: str


class ResponsesApiCallParams(ApiCallParams, total=False):
    # Per-call server-side-state pointers, threaded next to api_input/api_tools
    # (not via the settings bag) — mutually exclusive at the API level.
    previous_response_id: str | None
    conversation: ResponsesConversation | None


@dataclass(frozen=True)
class OpenAIResponsesLLM(CloudLLM):
    _settings_type: ClassVar[Any] = OpenAIResponsesLLMSettings

    _native_provider_name: ClassVar[str] = "openai"
    _native_api_key_env_vars: ClassVar[tuple[str, ...]] = ("OPENAI_API_KEY",)
    _cloud_platforms: ClassVar[frozenset[str]] = frozenset(
        {"azure", "bedrock", "bedrock_mantle"}
    )

    llm_settings: OpenAIResponsesLLMSettings | None = None
    # "azure" builds an ``AsyncAzureOpenAI`` client — its Responses API
    # requires ``api_version`` >= "2025-03-01-preview" (or the version-less v1
    # surface); "bedrock" and "bedrock_mantle" build an ``AsyncBedrockOpenAI``
    # client at the OpenAI-compatible endpoint of the Bedrock runtime or Bedrock
    # Mantle; ``None`` uses the plain client — pointed by
    # ``api_provider`` at api.openai.com (the default) or at any
    # OpenAI-compatible endpoint.
    platform: OpenAICloudPlatform | None = None
    # Azure client args (see AzureClientConfig; ``model_name`` is the Azure
    # *deployment* name), or Bedrock's (see BedrockClientConfig). May
    # carry secrets — kept out of repr.
    platform_config: AzureClientConfig | BedrockClientConfig | None = field(
        default=None, repr=False
    )
    openai_client_timeout: float = 120.0
    # SDK-level retries default to 0: ``LLM.retry_policy`` is the retry
    # system, and a non-zero value here would multiply with it.
    openai_client_max_retries: int = 0
    extra_openai_client_params: dict[str, Any] | None = None
    client: AsyncOpenAI = field(init=False)

    def __post_init__(self):
        super().__post_init__()

        # Client args common to the OpenAI and Azure clients (so nothing the
        # caller configured is dropped); ``extra_openai_client_params`` has the
        # last word on all of them.
        common: dict[str, Any] = {
            "timeout": self.openai_client_timeout,
            "max_retries": self.openai_client_max_retries,
        }
        if self.http_client is not None:
            common["http_client"] = self.http_client
        if self.default_headers is not None:
            common["default_headers"] = self.default_headers

        config: dict[str, Any] = dict(self.platform_config or {})
        extra: dict[str, Any] = dict(self.extra_openai_client_params or {})

        _client: AsyncOpenAI
        if self.platform == "azure":
            # Anything not supplied here is read from the SDK's Azure env vars.
            # ``model_name`` is the Azure deployment name — left untouched.
            _client = AsyncAzureOpenAI(**{**common, **config, **extra})
            _api_provider = APIProvider(
                name=self.platform,
                base_url=config.get("azure_endpoint") or config.get("base_url"),
                api_key=config.get("api_key"),
            )
        elif self.platform in {"bedrock", "bedrock_mantle"}:
            _client, _api_provider = make_bedrock_openai_client(
                self.platform,
                cast("BedrockClientConfig", config),
                {**common, **extra},
            )
        else:
            # api.openai.com, or any OpenAI-compatible endpoint.
            _api_provider = self.api_provider or self._default_api_provider()
            client_params: dict[str, Any] = {
                "api_key": _api_provider.get("api_key"),
                "base_url": _api_provider.get("base_url"),
                **common,
                **extra,
            }
            _client = AsyncOpenAI(**client_params)

        object.__setattr__(self, "litellm_provider", self._resolve_litellm_provider())
        object.__setattr__(self, "api_provider", _api_provider)
        object.__setattr__(self, "client", _client)

    # --- Input preparation ---

    def _make_api_input(
        self,
        input: Sequence[InputItem],  # ruff: ignore[builtin-argument-shadowing]
        tools: Mapping[str, BaseTool[BaseModel, Any, Any]] | None = None,
        tool_choice: ToolChoice | None = None,
        output_schema: Any | None = None,
        previous_response_id: str | None = None,
        conversation: ResponsesConversation | None = None,
        **extra_llm_settings: Any,
    ) -> ResponsesApiCallParams:
        api_tools: list[ResponsesToolParam] | None = None
        if tools:
            strict = self.apply_tool_call_schema_via_provider
            api_tools = [to_api_tool(tool, strict=strict) for tool in tools.values()]

        api_tool_choice: ResponseToolChoice | None = None
        if tool_choice is not None:
            api_tool_choice = to_api_tool_choice(tool_choice)

        merged: dict[str, Any] = dict(self.llm_settings or {})
        merged.update(extra_llm_settings)

        web_search_tool_param = merged.pop("web_search", None)
        if web_search_tool_param is not None:
            api_tools = api_tools or []
            api_tools.append(web_search_tool_param)

        # Server-side-state pointers are per-call request args, not settings:
        # thread them as first-class params (next to input/tools), so they
        # reach the API call directly rather than via the settings bag.
        api_kwargs: ResponsesApiCallParams = ResponsesApiCallParams(
            api_input=items_to_provider_inputs(input),
            api_tools=api_tools,
            api_tool_choice=api_tool_choice,
            previous_response_id=previous_response_id,
            conversation=conversation,
        )
        if output_schema is not None:
            api_kwargs["api_output_schema"] = output_schema
        if merged:
            api_kwargs["extra_settings"] = merged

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
        api_output_schema: type | None = None,
        previous_response_id: str | None = None,
        conversation: ResponsesConversation | None = None,
        **api_llm_settings: Any,
    ) -> Response:
        # With server-held prior turns (a previous response or a conversation),
        # only the items postdating the model's last output may be sent.
        input_items = (
            _items_after_last_response(api_input)
            if (previous_response_id or conversation)
            else api_input
        )

        return await self.client.responses.create(
            model=self.model_name,
            input=input_items,
            stream=False,
            tools=api_tools or omit,
            tool_choice=api_tool_choice or omit,
            previous_response_id=previous_response_id or omit,
            conversation=conversation or omit,
            **_to_create_settings(api_llm_settings, api_output_schema),
        )

    async def _get_api_stream(
        self,
        api_input: list[Any],
        *,
        api_tools: list[Any] | None = None,
        api_tool_choice: Any | None = None,
        api_output_schema: type | None = None,
        previous_response_id: str | None = None,
        conversation: ResponsesConversation | None = None,
        **api_llm_settings: Any,
    ) -> AsyncIterator[ResponseStreamEvent]:
        # With server-held prior turns (a previous response or a conversation),
        # only the items postdating the model's last output may be sent.
        input_items = (
            _items_after_last_response(api_input)
            if (previous_response_id or conversation)
            else api_input
        )

        _api_llm_settings = dict(api_llm_settings)
        if "stream_options" in _api_llm_settings:
            so = dict(_api_llm_settings.get("stream_options") or {})
            so.pop("include_usage", None)
            _api_llm_settings["stream_options"] = so

        async def iterator() -> AsyncIterator[ResponseStreamEvent]:
            stream = await self.client.responses.create(
                model=self.model_name,
                input=input_items,
                stream=True,
                tool_choice=api_tool_choice or omit,
                tools=api_tools or omit,
                previous_response_id=previous_response_id or omit,
                conversation=conversation or omit,
                **_to_create_settings(_api_llm_settings, api_output_schema),
            )

            async with stream:
                async for response_event in stream:
                    yield response_event

        return iterator()

    # --- Conversion layer ---

    def _convert_api_response(self, raw: Response) -> InternalResponse:
        return InternalResponse.model_validate(
            raw.model_dump(warnings="none", by_alias=True)
        )

    async def _convert_api_stream(
        self, api_stream: AsyncIterator[Any]
    ) -> AsyncIterator[LlmEvent]:
        async for sdk_event in api_stream:
            data = sdk_event.model_dump(warnings="none", by_alias=True)
            event_type = data.get("type")
            try:
                event = _STREAM_EVENT_ADAPTER.validate_python(data)
            except ValidationError as err:
                if event_type in _TERMINAL_EVENT_TYPES:
                    # Skipping it would read as a stream with no final response.
                    raise LlmResponseSchemaError(
                        f"llm {self.model_name}: {event_type} event failed "
                        f"validation: {err}"
                    ) from err
                logger.debug("Skipping unrecognized stream event: %s", event_type)
                continue
            yield event
