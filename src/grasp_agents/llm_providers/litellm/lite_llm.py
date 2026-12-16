import logging
from collections import defaultdict
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import litellm
from litellm.litellm_core_utils.get_supported_openai_params import (
    get_supported_openai_params,  # type: ignore[no-redef]
)
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM
from litellm.llms.vertex_ai.common_utils import (
    VertexAIModelRoute,
    get_vertex_ai_model_route,  # pyright: ignore[reportUnknownVariableType]
)
from litellm.llms.vertex_ai.vertex_ai_partner_models.main import PartnerModelPrefixes
from litellm.types.llms.anthropic import AnthropicThinkingParam
from litellm.utils import (
    supports_parallel_function_calling,
    supports_prompt_caching,
    supports_reasoning,
    supports_response_schema,
    supports_tool_choice,
)
from pydantic import BaseModel, ConfigDict, with_config

from grasp_agents.llm.cloud_llm import ApiCallParams, APIProvider, CloudLLM
from grasp_agents.llm_providers.openai_completions import OpenAILLMSettings
from grasp_agents.llm_providers.openai_completions.response_to_provider_inputs import (
    items_to_provider_inputs,
)
from grasp_agents.llm_providers.openai_completions.tool_converters import (
    to_api_tool,
    to_api_tool_choice,
)
from grasp_agents.tools.base import BaseTool, ToolChoice
from grasp_agents.types.items import InputItem
from grasp_agents.types.llm_errors import LlmError
from grasp_agents.types.llm_events import LlmEvent
from grasp_agents.types.response import Response

from . import (
    LiteLLMCompletion,
    LiteLLMCompletionChunk,
    OpenAIToolChoiceOptionParam,
    OpenAIToolParam,
)
from .error_mapping import map_api_error
from .llm_event_converters import LiteLLMStreamConverter
from .provider_output_to_response import provider_output_to_response

if TYPE_CHECKING:
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

logger = logging.getLogger(__name__)


def _platform_vendor(provider: str | None, model_name: str) -> str | None:
    """
    Vendor whose backend verifies the reasoning of a model LiteLLM serves from
    a cloud platform, as ``platform=`` does for the native clients: Azure
    serves OpenAI's models, and Claude signatures stay valid on Bedrock and
    Vertex AI. ``None`` keeps the platform's own name.
    """
    if provider == "azure":
        return "openai"
    if provider not in {"bedrock", "vertex_ai", "vertex_ai_beta"}:
        return None
    try:
        model, _, _, _ = litellm.get_llm_provider(model_name)  # type: ignore[no-untyped-call]
    except litellm.exceptions.BadRequestError:
        return None
    if provider == "bedrock":
        if BaseAWSLLM.get_bedrock_invoke_provider(model) == "anthropic":
            return "anthropic"
        return None
    route = get_vertex_ai_model_route(model)
    if route is VertexAIModelRoute.GEMINI:
        return "gemini"
    if route is VertexAIModelRoute.PARTNER_MODELS and model.startswith(
        PartnerModelPrefixes.CLAUDE_PREFIX
    ):
        return "anthropic"
    return None


@with_config(ConfigDict(extra="allow"))
class LiteLLMSettings(OpenAILLMSettings, total=False):
    thinking: AnthropicThinkingParam | None


@dataclass(frozen=True)
class LiteLLM(CloudLLM):
    _settings_type: ClassVar[Any] = LiteLLMSettings

    llm_settings: LiteLLMSettings | None = None

    client_timeout: float = 60.0
    # SDK-level retries default to 0: ``LLM.retry_policy`` is the retry
    # system, and a non-zero value here would multiply with it.
    max_client_retries: int = 0

    # Drop unsupported OpenAI params
    drop_params: bool = False
    additional_drop_params: list[str] | None = None
    allowed_openai_params: list[str] | None = None
    # Mock LLM response for testing
    mock_response: str | None = None

    _lite_llm_completion_params: dict[str, Any] = field(
        default_factory=dict[str, Any], init=False, repr=False, compare=False
    )
    _vendor: str | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        super().__post_init__()

        self._lite_llm_completion_params.update(
            {
                "drop_params": self.drop_params,
                "additional_drop_params": self.additional_drop_params,
                "allowed_openai_params": self.allowed_openai_params,
                "mock_response": self.mock_response,
                "num_retries": self.max_client_retries,
                "timeout": self.client_timeout,
            }
        )

        _api_provider = self.api_provider
        if _api_provider is not None:
            # An explicit provider wins: keep it as-is and thread its
            # credentials into every completion call (litellm otherwise
            # resolves keys from the environment only).
            self._lite_llm_completion_params["api_key"] = _api_provider.get("api_key")
            self._lite_llm_completion_params["api_base"] = _api_provider.get("base_url")
        else:
            try:
                _, provider_name, api_key, api_base = litellm.get_llm_provider(  # type: ignore[no-untyped-call]
                    self.model_name
                )
                _api_provider = APIProvider(
                    name=provider_name, api_key=api_key, base_url=api_base
                )
            except Exception as exc:
                raise ValueError(
                    f"Failed to retrieve a LiteLLM supported API provider for model "
                    f"'{self.model_name}' and no custom API provider was specified."
                ) from exc

        if self.apply_output_schema_via_provider and not self.supports_output_schema:
            raise ValueError(
                f"Model '{self.model_name}' does not support response schema "
                "natively. Please set `apply_output_schema_via_provider=False`"
            )

        if self.http_client is not None:
            raise NotImplementedError(
                "Custom HTTP clients are not yet supported when using LiteLLM."
            )

        object.__setattr__(self, "api_provider", _api_provider)
        provider = _api_provider.get("name")
        object.__setattr__(
            self, "_vendor", _platform_vendor(provider, self.model_name) or provider
        )

    @property
    def native_provider_name(self) -> str | None:
        # The provider LiteLLM routes to ("gemini", "anthropic", "openai", or a
        # gateway such as "openrouter"), whose backend verifies the reasoning
        # payloads it returns; on a cloud platform, the model's vendor.
        return self._vendor

    def _resolve_provider_name(self) -> str | None:
        return self.api_provider.get("name") if self.api_provider else None

    def get_supported_openai_params(self) -> list[Any] | None:
        return get_supported_openai_params(  # type: ignore[no-untyped-call]
            model=self.model_name, request_type="chat_completion"
        )

    @property
    def supports_reasoning(self) -> bool:
        return supports_reasoning(model=self.model_name)

    @property
    def supports_parallel_function_calling(self) -> bool:
        return supports_parallel_function_calling(model=self.model_name)

    @property
    def supports_prompt_caching(self) -> bool:
        return supports_prompt_caching(model=self.model_name)

    @property
    def supports_output_schema(self) -> bool:
        return supports_response_schema(model=self.model_name)

    @property
    def supports_tool_choice(self) -> bool:
        return supports_tool_choice(model=self.model_name)

    # --- Error mapping ---

    def _map_api_error(self, err: Exception) -> LlmError | None:
        return map_api_error(err)

    # --- Input preparation ---

    def _make_api_input(
        self,
        input: Sequence[InputItem],  # ruff: ignore[builtin-argument-shadowing]
        tools: Mapping[str, BaseTool[BaseModel, Any, Any]] | None = None,
        tool_choice: ToolChoice | None = None,
        output_schema: Any | None = None,
        **extra_llm_settings: Any,
    ) -> ApiCallParams:
        api_tools: list[OpenAIToolParam] | None = None
        if tools:
            strict = self.apply_tool_call_schema_via_provider
            api_tools = [to_api_tool(tool, strict=strict) for tool in tools.values()]

        api_tool_choice: OpenAIToolChoiceOptionParam | None = None
        if tool_choice is not None:
            api_tool_choice = to_api_tool_choice(tool_choice)

        merged: dict[str, Any] = dict(self.llm_settings or {})
        merged.update(extra_llm_settings)

        api_kwargs: ApiCallParams = {
            "api_input": items_to_provider_inputs(
                input, reasoning_block_format="anthropic"
            ),
            "api_tools": api_tools,
            "api_tool_choice": api_tool_choice,
        }
        if output_schema is not None:
            api_kwargs["api_output_schema"] = output_schema
        if merged:
            api_kwargs["extra_settings"] = merged

        return api_kwargs

    # --- Provider API layer ---

    async def _get_api_response(
        self,
        api_input: list[Any],
        *,
        api_tools: list[Any] | None = None,
        api_tool_choice: Any | None = None,
        api_output_schema: type | None = None,
        **api_llm_settings: Any,
    ) -> LiteLLMCompletion:
        completion = await litellm.acompletion(  # type: ignore[no-untyped-call]
            model=self.model_name,
            messages=api_input,  # type: ignore[arg-type]
            tools=api_tools,
            tool_choice=api_tool_choice,  # type: ignore[arg-type]
            response_format=api_output_schema,
            stream=False,
            **self._lite_llm_completion_params,
            **api_llm_settings,
        )
        # Unmapped models raise here — never fail a successful response over pricing.
        try:
            completion._hidden_params["response_cost"] = litellm.completion_cost(  # type: ignore[no-untyped-call]  # ruff: ignore[private-member-access]
                completion
            )
        except Exception:
            logger.warning(
                "Failed to compute response cost for model %s; cost not tracked",
                self.model_name,
            )

        return completion  # type: ignore[return-value]

    async def _get_api_stream(
        self,
        api_input: list[Any],
        *,
        api_tools: list[Any] | None = None,
        api_tool_choice: Any | None = None,
        api_output_schema: type | None = None,
        **api_llm_settings: Any,
    ) -> AsyncIterator[LiteLLMCompletionChunk]:
        stream_options = dict(api_llm_settings.get("stream_options") or {})
        stream_options["include_usage"] = True
        _api_llm_settings: dict[str, Any] = api_llm_settings | {
            "stream_options": stream_options
        }

        stream: CustomStreamWrapper = await litellm.acompletion(  # type: ignore[no-untyped-call, assignment]
            model=self.model_name,
            messages=api_input,  # type: ignore[arg-type]
            tools=api_tools,
            tool_choice=api_tool_choice,  # type: ignore[arg-type]
            response_format=api_output_schema,
            stream=True,
            **self._lite_llm_completion_params,
            **_api_llm_settings,
        )

        tc_indices: dict[int, set[int]] = defaultdict(set)

        # Need to wrap the iterator to make it work with decorators
        async def iterator() -> AsyncIterator[LiteLLMCompletionChunk]:
            async for completion_chunk in stream:
                # Fix tool call indices to be unique within each choice
                for n, choice in enumerate(completion_chunk.choices):
                    for tc in choice.delta.tool_calls or []:
                        # Tool call ID is not None only when it is a new tool call
                        if tc.id and tc.index in tc_indices[n]:
                            tc.index = max(tc_indices[n]) + 1
                        tc_indices[n].add(tc.index)

                yield completion_chunk

        return iterator()

    # --- Conversion layer ---

    def _convert_api_response(self, raw: Any) -> Response:
        return provider_output_to_response(raw)

    async def _convert_api_stream(
        self, api_stream: AsyncIterator[Any]
    ) -> AsyncIterator[LlmEvent]:
        converter = LiteLLMStreamConverter()
        async for event in converter.convert(api_stream):
            yield event
