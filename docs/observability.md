# Observability

Three independent planes: OpenTelemetry tracing (spans for runs, LLM calls and
tools), stdlib logging (the human-readable diagnostic plane, and the only one
when tracing is off), and usage/cost accounting on the session. Printers and
consoles render the event stream for people.

## Key types

| Name | Module | Role |
|---|---|---|
| `traced`, `SpanKind` | `telemetry/tracing.py` | Span decorator for functions and methods |
| `init_tracing`, `add_exporter`, `add_otlp_http_exporter`, `SessionSpanProcessor` | `telemetry/setup.py` | TracerProvider setup |
| `init_phoenix`, `PhoenixSpanExporter` | `telemetry/phoenix.py` | Phoenix exporter (`phoenix` extra) |
| `FilteringExporter`, `LogScopeExporter`, `NoopExporter` | `telemetry/exporters.py` | Exporter wrappers / debugging |
| OpenTelemetry GenAI names and message conversion | `telemetry/gen_ai.py` | The attribute names spans carry |
| `set_run_span_attributes`, `derive_session_span_context` | `telemetry/tracing.py` | Enrich and correlate spans |
| `enable_verbose_stdout_logging`, `setup_logging` | `grasp_logging.py` (root exports) | Opt-in log output |
| `body_for_log`, `log_context`, `install_log_correlation`, `SecretRedactingFilter` | `grasp_logging.py` | Logging conventions |
| `UsageTracker` | `usage_tracker.py` | Per-agent token and cost totals |
| `Printer` / `print_events`, `EventConsole` / `render_events` | `printer.py`, `ui/console.py` (root exports) | Event rendering |

## Tracing

The library depends on the OpenTelemetry API and SDK, the GenAI helper
(`opentelemetry-util-genai`) and the instrumentation utilities. With no
`TracerProvider` configured, every span is a no-op.

```python
from grasp_agents.telemetry import init_tracing
from grasp_agents.telemetry.phoenix import init_phoenix

init_tracing(project_name="my-app")   # global provider + SessionSpanProcessor; no exporter
init_phoenix(project_name="my-app")   # needs TELEMETRY_COLLECTOR_HTTP_ENDPOINT
```

- `init_tracing` installs a `TracerProvider` (service name set to
  `project_name`) unless one is already set, and returns it.
- `add_exporter(exporter, provider=None, batch=True)` attaches any OTel
  `SpanExporter`. `add_otlp_http_exporter(endpoint=, headers=)` does so for
  OTLP/HTTP; it needs `opentelemetry-exporter-otlp-proto-http`, which is not a
  dependency.
- `init_phoenix(batch=False, project_name=None, collector_endpoint=None)` sends
  spans to `collector_endpoint`, else `TELEMETRY_COLLECTOR_HTTP_ENDPOINT` (it
  logs a warning and does nothing when neither is set), creates the provider
  if needed, and adds an OTLP/HTTP exporter wrapped in `PhoenixSpanExporter`
  and `FilteringExporter`.
  - Spans go to the Phoenix project your provider names in its
    `openinference.project.name` resource attribute, else to `project_name`,
    else to the project named after the provider's service name.
  - The exporter sends `PHOENIX_API_KEY` unless `PHOENIX_BASE_URL` names another
    server than the collector's.
  - Use Phoenix 21.1 or later: older servers do not count
    `gen_ai.usage.cache_write.input_tokens`.
  - `PhoenixSpanExporter` adds the OpenInference names Phoenix reads that the
    GenAI conventions lack. On step spans it moves a one-text input or output
    message to `input.value` / `output.value` (`text/plain`), which Phoenix
    shows as the span's input and output and in Sessions. It copies a tool's
    `gen_ai.tool.call.arguments` to `input.value`, and marks workflow and task
    spans `CHAIN`. On `chat` spans it copies the text of the last input message
    to `input.value` and of the answer to `output.value`, without reasoning,
    with a tool call as `name(arguments)` and an image as `[image]`. It puts
    the images of a tool result in a message of their own, because Phoenix
    shows nothing else of a message with a tool result. It moves
    `grasp.llm.settings` to `llm.invocation_parameters`; Phoenix converts the
    `gen_ai.*` names itself.
  - The filter drops cloud metadata requests.
  - It installs no provider SDK instrumentors: grasp-agents writes the `chat`
    spans itself (see **Model calls** below). An app that also calls a provider
    SDK directly can install an instrumentor for it; inside a `chat` span it is
    suppressed.
  - Calling it twice on one provider is a no-op.

**Spans.** Spans use the OpenTelemetry
[GenAI semantic conventions](https://github.com/open-telemetry/semantic-conventions-genai),
with the attribute names of `opentelemetry-semantic-conventions`
(`opentelemetry.semconv._incubating.attributes.gen_ai_attributes`), so any
backend that reads them shows grasp-agents traces.

`@traced(name=, version=, span_kind=)` wraps `Processor.run_stream`
(`processor`), `AgentLoop` LLM calls (`generate`,
`force_generate_final_answer`), `BaseTool` runs (`tool`) and
`Runner.run_stream` (`runner_run`). The span kind comes from the instance's
`_span_kind` (`agent` for `LLMAgent`, `workflow` for workflows, `task` by
default, `tool` for tools). Agent, workflow and tool spans are named
`<name>.<entity>[<exec_id>]`.

| Span kind | Identity |
|---|---|
| agent | `gen_ai.operation.name = invoke_agent`, `gen_ai.agent.name` |
| workflow | `gen_ai.operation.name = invoke_workflow`, `gen_ai.workflow.name` |
| tool | `gen_ai.operation.name = execute_tool`, `gen_ai.tool.name`, `gen_ai.tool.type = function`, `gen_ai.tool.call.id` |
| task | `grasp.span.kind = task`, `grasp.entity.name` |

With content capture on, step spans also record their input and output:

- **Processor runs** (`processor` spans, whatever their kind):
  `gen_ai.input.messages` is one user message with the run's input: a
  `chat_inputs` string as written, else `in_args` or the input packet's
  payloads (one payload alone, several as a list) as JSON. A run with no
  input, such as one resumed from a checkpoint, records none.
  `gen_ai.output.messages` is one assistant message with the output payloads
  the same way, or the error message when the run fails. The call's arguments
  and the run's last event go to `grasp.entity.input` and
  `grasp.entity.output` as JSON.
- **Tools:** `gen_ai.tool.call.arguments` (the tool input only) and
  `gen_ai.tool.call.result`.
- **Other steps** (`generate`, `force_generate_final_answer`, `runner_run`):
  one user message with the call's arguments as JSON and one assistant message
  with the result as JSON.

Processor runs get this through `@traced(read_input=, read_output=)`:
functions that pick the readable part of the call's arguments and of its
result (a string is used as is, anything else as JSON). Any traced function
can pass them; its arguments and result then also go to `grasp.entity.input`
and `grasp.entity.output`.

Every step span may also carry its version (`gen_ai.agent.version` on agent
spans, `grasp.entity.version` on the others),
`grasp.processor.failed_attempts` (retries of a processor run, with each
exception recorded) and `gen_ai.conversation.id` (the session key, see below).
JSON keeps non-ASCII text as written. In it, a base64 image or file is named by
its type and length, such as `[image/png, 48210 characters]` or `[file, 91200
characters]`: look for the image itself on the `chat` span of the model call
that got it.

**Model calls.** Each attempt at a provider, retries included, is one `chat
{model}` span (kind `CLIENT`) under the step that made it, written with the
`TelemetryHandler` of `opentelemetry-util-genai`. Its message-content setting
(`OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT`) is not used: grasp-agents
writes the messages itself under `GRASP_TRACE_CONTENT`, so the length limits
count per text and per image, and long and non-ASCII messages stay valid JSON.

`LLM` writes the span, so every subclass is traced, your own included. The span
includes the time a call waits for the LLM's `rate_limiter`.

An `LLM` that only passes calls on to other `LLM`s sets
`_writes_chat_span = False`, as `FallbackLLM` does, so a call that falls back
shows the spans of every model tried. Without it, the outer `LLM` writes one
span of its own and the models it calls write none, because instrumentation,
`@traced` included, is suppressed inside a `chat` span.

To record more, override `_build_chat_span_attributes`. `LLM` leaves `provider`
and `output_schema` as `None`; `CloudLLM` fills them in. Each `metadata` entry
becomes a span attribute under its own name, even when `GRASP_TRACE_CONTENT` is
`false`, so keep credentials and personal data out of it:

```python
class LocalLLM(LLM):
    def _build_chat_span_attributes(self, input, **call):
        attributes = super()._build_chat_span_attributes(input, **call)
        attributes["provider"] = "llama.cpp"
        attributes["metadata"] = {"llama_cpp.quantization": "q4"}
        return attributes
```

| Attribute | Value |
|---|---|
| `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model` | `chat`, the provider serving the model (`openai`, `anthropic`, `gcp.gemini`, `gcp.vertex_ai`, `aws.bedrock`, `azure.ai.openai`, `mistral_ai`, `x_ai`, else the configured name, empty when unknown), the requested model |
| `gen_ai.request.max_tokens`, `.temperature`, `.top_p`, `.top_k`, `.seed`, `.frequency_penalty`, `.presence_penalty`, `.stop_sequences`, `.reasoning.level` | when set (`stop_sequences` from `stop_sequences` or `stop`; `reasoning.level` from `reasoning_effort` or `reasoning.effort`) |
| `gen_ai.output.type` | `json` when the call sends an output schema to the provider (`apply_output_schema_via_provider=True`) |
| `gen_ai.request.stream`, `gen_ai.response.time_to_first_chunk` | on streamed calls: `true`, and the seconds until the first event |
| `grasp.llm.settings` | the request's sampling, length, reasoning, output format, caching and service settings as JSON, plus `tool_choice` and, when sent to the provider, the output schema's JSON schema. Settings that can carry credentials, a person's identity or free text (`extra_headers`, `extra_body`, `metadata`, `user`, ...) and settings grasp-agents does not know are left out. Recorded even when `GRASP_TRACE_CONTENT` is `false` |
| `gen_ai.response.model`, `gen_ai.response.id`, `gen_ai.response.finish_reasons` | from the response; the finish reason is `stop`, `tool_call`, `length`, `content_filter`, or `error` when the provider ended the answer for another reason |
| `gen_ai.usage.input_tokens`, `.output_tokens`, `.cache_read.input_tokens`, `.cache_write.input_tokens`, `.reasoning.output_tokens` | token usage; zero counts are left out |
| `gen_ai.system_instructions`, `gen_ai.input.messages`, `gen_ai.output.messages` | the request and the answer in the conventions' message format (content capture). A base64 image, in a message or in a tool result, is recorded as a `blob` part up to `GRASP_TRACE_IMAGE_LIMIT`. Files and images given by URL or file id are named, not copied |
| `gen_ai.tool.definitions` | the tools offered to the model: name, description and parameter schema (content capture) |

A provider error sets the span's status to ERROR, with the SDK exception's
class name first in the message. It also sets `error.type` and records the
exception as a span event. Only the LLM's own work on the call runs with the span
current, so spans a caller opens while consuming a stream are not its children.
Provider SDK and HTTP client instrumentation is suppressed during the call.

Pass `span_name=` / `span_attributes=` to `run` / `run_stream`, or call
`set_run_span_attributes(**attrs)` mid-run (see [Hooks](hooks.md#run-spans)).

**Sessions.** For a `SessionContext` with a non-default `session_key`, the
outermost run span puts the key on the OTel context and `SessionSpanProcessor`
stamps it on every span of the run tree, provider-instrumentation spans
included, under each key in `GRASP_SESSION_ID_ATTRIBUTES` (comma-separated;
default `gen_ai.conversation.id`; empty stamps none). The key travels as a
context value, not baggage, so it is never sent in outbound request headers.
With `session_trace_grouping=True` (default) every run of the session is
parented to a root derived from the key, so all runs form one trace, across
processes. Set it `False` when the backend groups runs itself and expects one
trace per run. `derive_session_span_context(key)` gives the same parent for
your own spans.

**Turning it off.** `tracing_enabled=False` on a processor or tool emits no
spans for it or anything below it, and suppresses provider SDK
instrumentation inside it, so no orphan LLM spans appear.
`tracing_exclude_input_fields` removes input fields from span attributes; both
settings cascade to children.

| Environment variable | Effect |
|---|---|
| `TELEMETRY_COLLECTOR_HTTP_ENDPOINT` | Phoenix collector URL for `init_phoenix` |
| `GRASP_TRACE_CONTENT` | `false` stops recording inputs, outputs and messages on spans; default `true` |
| `GRASP_TRACE_TEXT_LIMIT` | the most characters kept of one recorded text: a longer message content, tool argument or tool result keeps its head and tail. Each text counts on its own, so a long conversation keeps all its messages. Unset or `0`, texts are kept whole |
| `GRASP_TRACE_IMAGE_LIMIT` | the most base64 characters kept of one image, default `200000` (about 150 KB). A longer one is named by its type and length instead, because a cut image cannot be shown; `0` names every image. Each model call records all images of its conversation, so for runs with many images call `init_phoenix(batch=True)`, which sends spans from a background thread |
| `GRASP_SESSION_ID_ATTRIBUTES` | span attribute keys for the session id |

The OpenTelemetry SDK's own `OTEL_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT` and
`OTEL_ATTRIBUTE_VALUE_LENGTH_LIMIT` keep the first characters of every
attribute, a whole conversation included, so a conversation over the limit is
no longer valid JSON. Leave them unset, and limit what grasp-agents records with
the two limits above.

## Logging

Standard `logging`, loggers under `grasp_agents.*`. The library attaches no
handlers; the host decides where records go.

```python
from grasp_agents import enable_verbose_stdout_logging

enable_verbose_stdout_logging()   # grasp_agents logger → stdout at DEBUG, idempotent
```

`enable_verbose_stdout_logging(level=logging.DEBUG, quiet_third_party=True)`
adds one stdout handler to the `grasp_agents` logger only (the root logger is
untouched), with secret redaction and the `exec_id` in the format, and sets
noisy SDK loggers (`httpx`, `openai`, `litellm`, ...) to WARNING.
`setup_logging(logs_file_path, logs_config_path)` applies a YAML `dictConfig`
whose handlers include one named `fileHandler`.

**Levels.**

| Level | Used for |
|---|---|
| INFO | one-line summaries with timing: run, LLM call (`llm <model> → N in / M out tok in 1.2s`), tool call; kernel, MCP and checkpoint-resume lifecycle |
| DEBUG | per-turn detail and content snippets |
| WARNING | retries, timeouts, recoverable degradation |

**Bodies.** Request, response and tool bodies are logged only at DEBUG and
only through `body_for_log(text, full=...)`: a one-line head…tail snippet
(200 + 100 characters) by default, the full body (clipped at 4,000 characters)
when its gate is on. Each gate is independent because the payloads differ
widely in size:

| Env var | Module flag | Body |
|---|---|---|
| `GRASP_LOG_LLM_INPUT` | `LOG_LLM_INPUT` | assembled request |
| `GRASP_LOG_LLM_OUTPUT` | `LOG_LLM_OUTPUT` | response text |
| `GRASP_LOG_TOOL_INPUT` | `LOG_TOOL_INPUT` | tool arguments |
| `GRASP_LOG_TOOL_OUTPUT` | `LOG_TOOL_OUTPUT` | tool results |

The module flags are read at each call site, so they can be flipped at runtime
(`grasp_agents.grasp_logging.LOG_LLM_OUTPUT = True`).

**Redaction.** `SecretRedactingFilter` masks secrets in rendered messages. Both
setup functions attach it; add it to your own handlers when embedding.
`GRASP_LOG_REDACT_SECRETS=0` disables it (read once at import).

**Correlation.** `Processor.run_stream` binds `exec_id` and the processor name
with `log_context(...)`. After `install_log_correlation()` (called by both
setup functions; idempotent) every record carries `exec_id`, `proc`,
`otelTraceID` and `otelSpanID` (`"-"` when absent), usable in any format string
or JSON formatter.

**Error logging.** The layer that swallows or translates an exception logs it
with `exc_info`; re-raising layers do not, so a failure produces one traceback.
`utils/errors.py` → `format_error_chain` renders the cause chain. Store and
persistence failures are not downgraded to warnings: they fail the run.

## Usage and cost

`SessionContext.usage_tracker` (`UsageTracker`) accumulates `ResponseUsage`
(input, output, cached, cache-write and reasoning tokens, `cost`) per agent
name. The agent loop updates it after every LLM response, compaction's summary
requests included, counting both `usage` and `superseded_usage` (attempts
replaced by a retry).

To record usage per response elsewhere (a billing table, for example), register
`@agent.add_usage_hook`: it sees each response the agent pays for, compaction's
summary requests included, which the LLM hooks do not see.

```python
tracker = ctx.usage_tracker
total = tracker.total_usage            # ResponseUsage summed over agents
per_agent = tracker.usages["assistant"]
```

`CloudLLM` stamps `cost` from LiteLLM's pricing data for the endpoint's
pricing identity (see [LLM layer](llm.md#endpoints-platform-vs-api_provider)).
A model LiteLLM does not price logs a warning and leaves `cost` as `None`.
`SessionContext.responses` keeps the most recent responses per agent
(`max_responses_per_agent`, default 16).

## Printers and consoles

- `print_events(stream)` / `Printer`: raw, colored text per message; a
  `Printer` on `SessionContext(printer=...)` prints messages as the loop
  produces them.
- `render_events(stream, show_thinking=, show_tool_args=, ...)` /
  `EventConsole`: Rich rendering with markdown, tool panels and usage; needs
  only the core install.
- The Textual app (`grasp_agents.ui.run_tui`, `run_tui_interactive`; `tui`
  extra): one pane per agent and sub-agent.

Both wrap an event stream and yield every event through. See
[`src/grasp_agents/ui/README.md`](../src/grasp_agents/ui/README.md).

## Contracts

1. The library never configures handlers or a tracer provider on import.
2. Bodies are never logged at INFO, and at DEBUG only via `body_for_log`
   inside an `isEnabledFor(DEBUG)` guard.
3. The session id is a span attribute and context value, never OTel baggage.
4. `tracing_enabled=False` silences the whole subtree, including provider
   instrumentation.

## Limitations

- grasp-agents sets up no metrics or logs export; usage is available
  in-process (`UsageTracker`) and on spans. The OTel GenAI helper behind the
  spans records model-call metrics (duration, tokens, time to first chunk) to
  the global `MeterProvider`, so they appear only if the app registers one.
- Cost is only as current as the installed LiteLLM pricing table.

## See also

- [LLM layer](llm.md), [Hooks](hooks.md), [Evals](evals.md), [Security](security.md).
- Code: `telemetry/`, `grasp_logging.py`, `usage_tracker.py`, `printer.py`, `ui/`.
