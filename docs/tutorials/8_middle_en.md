# Middle-End: Multi-Provider OpenAI Relay

`kimix --middle` runs a standalone OpenAI Chat Completions middle layer in front of N `openai_legacy` upstream providers. The frontend agent (Kimix or any OpenAI-compatible client) talks to one model endpoint (`auto` or a provider alias); the middle layer rotates across providers on failure and translates requests, streams, and errors on the way.

The feature is **independent** from the per-provider multi-API-key rotation. The middle config accepts only one `api_key` string per alias and never reuses the multi-account ledger or rotation code.

## Quick Start

1. Copy `docs/middle.json` to `middle.json` and fill in your upstream providers.
2. Start the middle server:

   ```bash
   kimix --middle --config=middle.json
   ```

   The server listens on `127.0.0.1:4098` by default and prints a ready-to-paste frontend snippet:

   ```text
   kimix middle listening on http://127.0.0.1:4098
     ring: first_model, second_model (auto -> round_robin)
     paste into your FRONTEND config:
       { "model": "auto", "type": "openai_legacy",
         "url": "http://127.0.0.1/v1", "port": 4098 }
   ```

3. Copy `docs/middle_frontend.json`, or create a normal Kimix provider config pointing at it:

   ```json
   {
     "model": "auto",
     "capabilities": ["thinking"],
     "url": "http://127.0.0.1/v1",
     "port": 4098,
     "type": "openai_legacy"
   }
   ```

   Then run `kimix --config=frontend.json` as usual. Use `"model": "first_model"` instead of `"auto"` to pin one alias.

4. Check the middle directly:

   ```bash
   curl http://127.0.0.1:4098/v1/models
   curl http://127.0.0.1:4098/middle/health
   curl http://127.0.0.1:4098/middle/providers
   ```

## CLI Options

```bash
kimix --middle --config=middle.json [options]
```

| Option | Description |
|--------|-------------|
| `--middle` | Run the middle-end relay instead of the interactive agent. Requires `--config` with a middle alias-map config. |
| `--config <path>` | Middle config path (resolved relative to the current working directory). |
| `--host <host>` | Bind host; overrides `_middle.host` (default `127.0.0.1`). |
| `--port <port>` | Bind port (1–65535); overrides `_middle.port` (default `4098`). |
| `--token <token>` | Require `Authorization: Bearer <token>` on every request. |
| `--allow-remote` | Allow binding to a non-loopback address. Also requires `--token`. |
  | `--doctor` | Probe a running middle using the config's host/port and print version, port, aliases, and config hash. |
  | `--reset-state` | Delete the disk state cache before starting. |
  | `--analyze` | Enable analyze mode (agent research instrumentation, off by default). |
  | `--analyze-output <path>` | Write the analysis report to this file (implies `--analyze`). |
  | `--analyze-format <auto\|json\|markdown>` | Report format; `auto` infers from the output extension (`.md`/`.markdown` → markdown, otherwise json). Default `auto`. |

Priority for the listen address is **CLI > `_middle.host`/`_middle.port` > defaults**.

Example remote bind:

```bash
kimix --middle --config=middle.json \
  --host 0.0.0.0 --port 4098 --token "my-secret-token" --allow-remote
```

Non-loopback binds are refused unless both `--allow-remote` and `--token` are supplied. When enabled, the server prints a loud warning. Remote frontend configs must also supply `"api_key": "my-secret-token"` (sent as a Bearer token) and a non-loopback `url` with the correct port.

## Middle Config Format

```json
{
  "first_model": {
    "type": "openai_legacy",
    "model": "deepseek-v4.1-flash",
    "url": "https://api.example.com/v1",
    "api_key": "sk-xxx-first",
    "max_context_size": 1000000,
    "max_tokens": 384000,
    "capabilities": ["thinking", "image_in"],
    "thinking_effort": "high",
    "reasoning_key": "reasoning_content",
    "reasoning_echo": "auto",
    "token_field": "auto",
    "fallback": false,
    "weight": 1
  },
  "second_model": { "...": "..." },
  "_middle": {
    "host": "127.0.0.1",
    "port": 4098,
    "ring": "round_robin"
  }
}
```

Every top-level key other than `_middle` is a provider alias. Rules:

- Upstream `type` must be `openai_legacy`; other upstream protocols are rejected.
- `model` and `url` (or `base_url`) are required. `api_key` must be a single string; arrays are rejected (split accounts into aliases, e.g. `first_model_a` / `first_model_b`).
- Alias `auto` and aliases starting with `_` are reserved. Root keys `model`/`url`/`api_key` are rejected because they look like a single-provider config.
- If `api_key` is empty and the upstream URL is loopback (`127.0.0.1`, `localhost`, `::1`), the placeholder `"local"` is used with a warning. Non-loopback upstreams require a key.
- `max_context_size` defaults to the built-in model defaults; if unknown, `_middle.default_context_size` is used with a warning. `max_tokens` uses model defaults, otherwise `max_context_size // 4`.
- Unknown keys warn and are ignored; `services` is ignored with a warning (model proxy only). Duplicate JSON keys use the last value with a warning.

### Provider Fields

| Field | Default | Meaning |
|-------|---------|---------|
| `type` | `openai_legacy` | Only supported upstream protocol. |
| `model` | — | Real upstream model name sent in the translated request. |
| `url` / `base_url` | — | Upstream base URL; the middle appends `/chat/completions`. |
| `api_key` | — | Single string Bearer key (or loopback placeholder `local`). |
| `max_context_size` | inferred / `128000` | Context window reported by `/v1/models` and used for defaults. |
| `max_tokens` | inferred / `ctx // 4` | Output limit reported by `/v1/models`. |
| `capabilities` | `[]` | Supported inputs: `thinking`, `image_in` (`image_url` / `input_image`), `video_in` (`video_url` / `input_video` / `video`), `audio_in` (`input_audio` / `audio_url` / `audio`). Missing input capabilities fail locally with `400 capability_mismatch`. |
| `thinking_effort` | `null` | Provider default reasoning level when the client gives no hint (`low`, `medium`, `high`, `xhigh`, `max`, `no_think`, ...). |
| `reasoning_key` | `reasoning_content` | Field used for reasoning text in responses and echoed history; empty string disables it. |
| `reasoning_echo` | `auto` | `auto`, `always`, or `never`. Controls whether assistant history carries reasoning text. `auto` guesses from provider/model and learns from upstream 400 hints. |
| `token_field` | `auto` | `auto`, `max_tokens`, or `max_completion_tokens`; maps the client's token cap to the upstream field. |
| `headers` | `{}` | Extra upstream headers, merged last. |
| `fallback` | `false` | When this alias is pinned explicitly and fails, whether the ring may be tried. `auto` always rotates. |
| `support_params` | `null` | Optional whitelist of request parameters to forward. |
| `deny_params` | `[]` | Blacklist; takes precedence over `support_params`. `model`, `messages`, and `stream` are protected. |
| `weight` | `1` | Repeats the alias in the ring order. |
| `prompt_cache_key` | `false` | Forward the client's `prompt_cache_key` only when true. |
| `thinking_style` | `null` | `null` mirrors the Kimix OpenAI-legacy trio (`thinking`, `reasoning`, `chat_template_kwargs`, `reasoning_effort`); `effort` sends `reasoning_effort`; `toggle` sends a boolean field. |
| `thinking_field` | `enable_thinking` | Field name for `thinking_style: "toggle"`. |
| `thinking_split` | `false` | Split a leading `...` block from streamed content into reasoning. |
| `system_only_start` | `false` | Merge multiple system messages into one leading system message. |
| `disabled` | `false` | Skip this provider in selection. |

### `_middle` Settings

| Setting | Default | Meaning |
|---------|---------|---------|
| `host` / `port` | `127.0.0.1` / `4098` | Listen address (overridden by `--host`/`--port`). |
| `ring` | `round_robin` | `round_robin` advances the cursor; `priority` starts from declaration order each selection. |
| `session_pinning` | `true` | Pin auto-mode sessions to the provider that served them. |
| `pin_ttl_s` | `3600` | Pin lifetime in seconds. |
| `pin_max_entries` | `4096` | LRU capacity for the pin table. |
| `cooldown_base_s` / `cooldown_max_s` | `30` / `600` | Base and capped cooldown seconds for server/network/timeout failures (exponential per consecutive failure). |
| `auto_rotate_on` | all six | Failure kinds that rotate: `auth`, `quota`, `rate_limit`, `server`, `network`, `timeout`. |
| `max_attempts` | `2 × providers` | Upper bound on provider attempts per request. |
| `first_byte_timeout_s` | `180` | Upstream connect/response-header and first-stream-byte timeout. |
| `idle_timeout_s` | `0` | Upstream stream idle timeout (`0` disables). |
| `connect_timeout_s` | `10` | HTTP connect timeout. |
| `heartbeat_s` | `15` | SSE keep-alive comment interval (`: keep-alive`). |
| `persist_state` | `true` | Persist auto cursor, pins, cooldowns, and learned memos. |
| `state_path` | `.kimix_cache/middle_state.json` | State file path, resolved relative to the current working directory. |
| `state_flush_ms` | `1000` | Debounce window for state writes. |
| `default_context_size` | `128000` | Fallback context size when the provider model is unknown. |
| `error_detail` | `true` | Include the `error.middle` diagnostic block in error responses. |
| `passthrough_unknown` | `false` | Forward unknown top-level request fields instead of dropping them with a warning. |
| `max_request_bytes` | `67108864` | Maximum request body size (64 MiB). |
  | `max_connections` / `max_keepalive_connections` | `100` / `20` | Upstream HTTP client pool limits. |
  | `analyze` | `false` | Enable analyze mode (CLI `--analyze` overrides). |
  | `analyze_output` | `""` | Report output path; when empty defaults to `.kimix_cache/middle_analyze.json` (`.md` for markdown). |
  | `analyze_format` | `auto` | `auto` / `json` / `markdown`; `auto` infers from the output extension. |
  | `analyze_max_requests` | `200` | Number of most-recent request detail records kept in the report (aggregate counters are unbounded). |
  ## Frontend Config (Kimix as Client)
## Frontend Config (Kimix as Client)

| `url` | `port` | Result |
|-------|--------|--------|
| `http://127.0.0.1` | `4098` | `http://127.0.0.1:4098` (add `/v1` if your client expects the `/v1` prefix) |
| `http://127.0.0.1:4098` | omitted | `http://127.0.0.1:4098` |
| `http://127.0.0.1:4098` | `4098` | unchanged (both match) |
| `http://127.0.0.1:4098` | `5000` | error: port mismatch |
| `http://127.0.0.1` | omitted | unchanged plus a warning: loopback URLs without a port hit port 80/443 |
| `https://host` | omitted | unchanged, no warning |

Notes:

- `port` is a recognized provider key and no longer triggers an “Unrecognized keys” warning.
- For loopback URLs, a missing `api_key` resolves to the placeholder `local` (with a debug message) instead of failing. Non-loopback URLs still require `KIMI_API_KEY`, `KIMIX_API_KEY`, or a config key.
- The middle serves both `/v1/...` and root routes, so `url` with or without `/v1` works.
- When `model` is unknown (for example `auto`) and `max_context_size` is omitted on a loopback URL, Kimix probes `GET {base_url}/models` with a 1.5 s timeout and uses `context_length` / `max_output_tokens`. Results (including misses) are cached per URL/model. On failure it falls back to `128000` / `32000` with a one-time warning. Non-loopback unknown models still fail validation.
- The probe is diagnostic only: a missing `X-Kimix-Middle` header warns, and a `/middle/version` port mismatch only logs debug output.

## Selection, Rotation, and Failure Behavior

- **`auto` mode** picks the next non-cooling provider from the ring. If all remaining candidates are cooling, it picks the one whose cooldown expires earliest.
- Multimodal routing: requests containing image, video, or audio content parts require the matching provider capability (`image_in`, `video_in`, `audio_in`). In `auto` mode (or explicit `fallback: true`), providers missing a required capability are skipped locally without an upstream call or cooldown, and the next capable provider is used (including during a mid-stream hot switch). If no enabled provider supports the modality, the middle returns 400 `capability_mismatch` with zero upstream calls; explicit aliases with `fallback: false` fail immediately without trying other providers. Content parts (URLs, `data:` base64 URIs, `detail`, `format`, etc.) are forwarded verbatim. Top-level output-audio fields (`audio`, `modalities`) are dropped in v1.
- **Session pinning** keeps a session on the provider that last served it. The key is derived in order from: `body.user` → headers `x-kimix-session`, `x-session-id`, `x-opencode-session` → xxhash fingerprint of system prompt + first user message. Pins expire after `pin_ttl_s`; raw session ids and prompts are not stored in state.
- **Explicit alias mode** pins to that provider first (even if cooling on the first attempt). If `fallback: false`, failures are returned without trying other providers; with `fallback: true`, the ring continues from the failed provider.
- **Cooldowns**: auth/quota use `cooldown_max_s`; rate-limit uses `Retry-After` when valid, otherwise `cooldown_base_s`; server/network/timeout use exponential backoff `base × 2^n` capped at `cooldown_max_s`. A success clears that provider's cooldown and consecutive-failure count.
- **Streaming hot switch**: the upstream request is opened before the HTTP 200/SSE response starts. Before any content/reasoning/tool-call delta is emitted, the middle may switch providers once mid-stream; after content is emitted, no retry happens and an SSE error frame + `data: [DONE]` ends the stream. Cancellation closes the upstream silently without cooldown or error frame.
- **Adaptive parameter retry**: on an upstream 400/422 parameter error, the middle strips the unsupported parameter, remembers it in the persisted `param_memo`, and retries on the same provider (up to 3 parameters per provider/request). Protected parameters are never stripped.
- **Reasoning-echo learning**: when `reasoning_echo` is `auto`, a 400/422 hint that history must include `reasoning_content` switches it to `always`; an unknown/extra reasoning-field hint switches it to `never`, then retries once and persists the learned value.

### Error Mapping

| Upstream outcome | Client response |
|------------------|-----------------|
| Auth failures, ≥2 aliases configured | `502 upstream_auth_failed` |
| Auth failure, single alias or explicit `fallback: false` | `401 invalid_api_key` |
| Quota failures | `429 insufficient_quota` with `Retry-After` = earliest cooldown remaining |
| Rate-limit failures | `429 rate_limit_exceeded` with `Retry-After` |
| Server/network/timeout failures | `503 upstream_unavailable` |
| Deterministic 4xx parameter/request error | same 4xx status, prefixed `[provider]`, preserving `code`/`param` |
| Context overflow | `400 context_length_exceeded` (never rotates) |
| Upstream 3xx | `502 upstream_redirect_refused` with redacted `Location` (redirects never followed) |
| Upstream 200 invalid JSON | treated as network failure and rotated |
| Upstream 200 empty `choices` | treated as server failure and rotated; never returned to the client |

Errors are OpenAI-shaped. With `error_detail: true` (default), `error.middle` includes masked `attempts`, a best-effort `ring` snapshot, `available` aliases, and `skipped_reason` for explicit `fallback: false`. Keys are masked everywhere; raw keys never appear in errors, logs, `/middle/providers`, or state.

## HTTP Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/v1/chat/completions`, `/chat/completions` | Chat completions (streaming and non-streaming). |
| `GET` | `/v1/models`, `/models` | OpenAI model list: `auto` plus each alias with `context_length` / `max_output_tokens` and `capabilities`. `auto` uses the minimum context/output across providers and the union of enabled providers' capabilities. |
| `POST` | `/v1/completions` | `501 not_implemented` (use chat completions). |
| `POST` | `/v1/responses`, `/v1/messages`, `/v1/embeddings` | `404 not_supported`. Other `/v1/*` paths also return `404`. |
| `GET` | `/health`, `/middle/health` | Liveness, version, config hash, per-provider cooldown summary. |
| `GET` | `/middle/version` | Version, actual port, config hash, aliases, ring order, `default_stream: true`. |
| `GET` | `/middle/state` | Cursor, cooldowns, pins, param memo, learned reasoning echo, recent failures, save timestamps. |
| `GET` | `/middle/providers` | Alias map with upstream model, host, masked key, health, cooldown, fallback, weight. |
| `POST` | `/middle/rotate` | Manual ring movement: `{"to": "second_model"}` or `{"advance": 1}`. |
  | `DELETE` | `/middle/state` | Delete the state file and reset in-memory auto state. |
  | `GET` | `/middle/analyze` | Return the current analyze report as JSON; `?format=markdown` returns Markdown. When disabled returns `{"enabled": false}`. |
  | `DELETE` | `/middle/analyze` | Clear in-memory analysis counters and rewrite the report file (handy between research runs). |

Responses include `X-Kimix-Middle: <config_hash[:8]>`. Successful chat responses also include `middle-provider` and `middle-upstream-model`. Requests default to `stream: true` when `stream` is omitted.

Streaming responses use `Content-Type: text/event-stream; charset=utf-8`, `Cache-Control: no-cache`, and `X-Accel-Buffering: no`, and periodically send `: keep-alive` comments while waiting.

  ## Analyze Mode (Agent Research Instrumentation)
  Analyze mode is a **passive, off-by-default** observer: it only measures Chat Completions traffic passing through the middle and never changes routing, request/response translation, or error handling. The target file is atomically rewritten after every completed request (success or failure); analyzer errors are isolated and cannot break the relay.

  ### Enabling It
  CLI flags override `_middle` config:
  ```bash
  # JSON report
  kimix --middle --config=middle.json --analyze --analyze-output=reports/run1.json

  # Markdown report (format inferred from the .md extension)
  kimix --middle --config=middle.json --analyze-output=reports/run1.md

  # Explicit format; --analyze alone writes .kimix_cache/middle_analyze.json
  kimix --middle --config=middle.json --analyze --analyze-format=markdown
  ```
  Or configure it in `_middle`:
  ```json
  "_middle": {
    "analyze": true,
    "analyze_output": "reports/run1.json",
    "analyze_format": "json",
    "analyze_max_requests": 200
  }
  ```
  Startup prints `analyze: enabled -> <path> (<format>)`. During a run you can inspect or clear it:
  ```bash
  curl http://127.0.0.1:4098/middle/analyze
  curl "http://127.0.0.1:4098/middle/analyze?format=markdown"
  curl -X DELETE http://127.0.0.1:4098/middle/analyze   # clear counters and rewrite the file
  ```

  ### Report Contents
  Schema version is `1`; top-level keys are `summary`, `tools`, `sessions`, `requests`, and `notes`. Key metrics in `summary`:

  - **requests**: total, ok/failed, in-flight, stream/non-stream counts, plus per-request detail records in `requests[]` (model, provider, stream, status, error_kind/status, finish_reason, latency_ms, usage, estimated input/output tokens, reasoning_blocks, tool_calls, tool_results, new_messages, session).
  - **agent**: `agent_loops` (model turns = successful responses), `tool_call_rounds` (turns containing at least one tool call), `tool_calls` (total tool calls, equal to the sum of per-tool counts), `tool_calls_pending` (calls without a paired tool result yet), `avg_tool_calls_per_loop`.
  - **tokens**:
    - `upstream_usage`: cumulative provider-reported `prompt_tokens` / `completion_tokens` / `total_tokens` / `reasoning_tokens` / `cached_tokens` (zero when upstream omits usage).
    - `estimated.unique_conversation`: deduplicated conversation-content token estimates by category: `system`, `user`, `assistant_text`, `reasoning`, `tool_arguments`, `tool_result`, `tool_definitions`. Echoed messages in later requests are not double counted (the response was already recorded).
    - `estimated.context_total`: full prompt context per request (including repeated history) summed by category — use it to observe context growth/compaction.
    - `estimated.output_total`: generated response content summed by category.
  - **tools**: per-tool `calls`, `completed`, `success`, `failure`, `pending`, `success_rate`, `failure_rate`, `failure_causes`, `schema_errors`, `result_error_kinds`, `argument_tokens_estimated`, `result_tokens_estimated`. Failure causes:
    - `llm_schema_error`: the model produced an invalid call. `schema_errors` breaks down `unknown_tool`, `invalid_json`, `arguments_not_object`, `missing_required_argument`, `invalid_argument_type`, `invalid_enum_value` (basic validation against the request's declared `tools` JSON schema).
    - `tool_error`: the tool itself returned an error. `result_error_kinds` breaks down `tool_error_marker` (`<system>ERROR:` or `ERROR:` prefix), `tool_error_result` (JSON with `is_error: true` / `ok: false` / `success: false`), `tool_error_exit_code` (JSON non-zero `exit_code`/`returncode`), `tool_error_traceback`.
    - When both apply, `llm_schema_error` wins.
  - **reasoning**: `blocks` (assistant response blocks with non-empty reasoning/thinking), `estimated_tokens`, `usage_reasoning_tokens`.
  - **other**: `orphan_tool_results` (tool results with no matching call, e.g. attaching mid-session), `providers_used`, `sessions` count.

  ### Reading a session

  Start with **Sessions** in Markdown or `sessions[session_id]` in JSON. Each request row carries the same hashed ID. For separate benchmark runs that start with identical prompts, send a distinct `x-kimix-session` header per run and keep it stable across turns. If you set `body.user`, that value takes precedence over session headers. Without either, the relay groups requests by the system and first user messages.

  | Question | What to check |
  |---|---|
  | Did the requests finish? | `request_stats` counts successful, failed, in-flight, streamed and non-streamed requests. The success rate excludes in-flight requests. Check `finish_reasons` for `length` or `content_filter` even on successful responses. |
  | Which provider answered? | `models` counts requested aliases, including `auto`. `providers_used` counts successful responses. `fallback_successes` in `request_stats` counts successes after a failed or skipped provider. `error_providers`, `error_kinds` and `error_statuses` describe terminal errors where those details are available. |
  | Where did time go? | `duration_ms` spans the first request to the latest request start or completion, including gaps. `latency_ms` covers completed requests, including failures. `first_output_ms` measures time to the first streamed content, reasoning or tool call. Both timing summaries include sample count, total, minimum, mean, maximum and `slowest_request_index`. |
  | How much usage was reported? | Compare `tokens.responses_with_usage` with `request_stats.ok`. For example, 2 of 5 means the provider totals cover only two responses. `cached_prompt_fraction` divides cached tokens by prompt tokens. `completion_tokens_per_second` divides reported completion tokens by the summed end-to-end latency of responses with usage. Missing denominators give `null` in JSON and a dash in Markdown. |
  | Did the prompt grow? | `context` shows first, last and peak estimated prompt tokens, newly observed user messages and history rewrites. A rewrite means the previous input was shortened or changed. Edits and compaction can both cause this. Compare `tokens.estimated.context_total` with `unique_conversation` to see repeated input by category. |
  | Which tools caused trouble? | `tools` provides the same per-tool breakdown as the run report. Compare `tool_call_rounds` with calls, check pending calls and `orphan_tool_results`, then use **Tokens and tools by request** to locate the request that brought back each result. |

  The relay fills in missing cache and reasoning token counts with zero. A zero cache share can also mean the provider omitted cache details.

  Session totals include requests that have dropped out of the detail table, so the slowest request may no longer have a row. `DELETE /middle/analyze` resets both.

  ### Notes and Limits
  - Token estimates use a language-aware character heuristic (ASCII ≈ 4 chars/token, CJK ≈ 1 char/token, mixed ≈ 3.5 chars/token), not an exact tokenizer; use `upstream_usage` for billing/quota.
  - Messages are deduplicated within a session by fingerprint prefix diff; when history is heavily rewritten (e.g. compaction), already-counted message fingerprints are not counted again.
  - Reports never store raw prompts, model output text, raw tool arguments, or keys — only metrics and small metadata (message role/category/estimated tokens).
  - Request detail records are capped at the most recent `analyze_max_requests` (default 200); aggregate counters are unaffected.
  - Analyze settings are excluded from `config_hash`, so toggling analysis does not invalidate an existing `middle_state.json`.
  - Streaming responses are reassembled (content / reasoning / tool_call fragments plus trailing usage) before metrics are recorded.
  ## State Persistence

Auto-mode state is written to `_middle.state_path` (default `.kimix_cache/middle_state.json`) with schema version `1`: cursor, pin table (hashed keys), cooldowns, parameter memo, and learned reasoning-echo policies. Nothing sensitive (prompts, messages, response bodies, raw keys, Authorization headers) is persisted.

- Reload happens once at startup; chat requests never read the state file.
- Writes are debounced (`state_flush_ms`), atomic, and guarded by `config_hash` and `saved_at` checks to avoid older or foreign-config runtime overwrites.
- A corrupt state file is renamed to `middle_state.json.bak-<timestamp>` and startup continues empty.
- `persist_state: false` keeps state in memory only.
- `--reset-state` deletes the file before startup; `DELETE /middle/state` clears disk and in-memory state at runtime.

## Doctor and Troubleshooting

```bash
kimix --middle --doctor --config=middle.json
```

The doctor calls `GET /middle/version` with a 2 s timeout (adding the bearer token if configured), prints the peer version/port/aliases/config hash, exits `1` on connection failure or port mismatch, and warns but exits `0` when only the config hash differs.

Common checks:

- **Port in use**: the server prints `port <n> already in use (try --port <n+1>)` and exits without a traceback.
- **Connection refused / wrong port**: make sure the middle config, CLI `--port`, and frontend `url`/`port` agree. A loopback URL without a port hits port 80/443.
- **Model not found**: check `GET /v1/models`; `error.middle.available` lists `auto` and all aliases.
- **Verify the peer**: compare the `X-Kimix-Middle` header, `GET /middle/version`, and `GET /middle/state`.
- **Reset auto choices**: `kimix --middle --config=middle.json --reset-state` or `curl -X DELETE http://127.0.0.1:4098/middle/state`.

## Relationship to Multi-API-Key Rotation

These are two separate features:

- **Multi-API-key**: one provider URL/endpoint, multiple keys in `api_key` arrays, rotated inside the client process and tracked in the usage ledger.
- **Middle-end**: multiple providers/URLs/models behind one OpenAI endpoint, rotated at the HTTP layer in a separate process.

The middle layer does not read, write, or import the multi-API-key modules. To get multiple accounts for one upstream endpoint, split them into aliases:

```json
{
  "first_model_a": { "url": "https://api.example.com/v1", "model": "model-x", "api_key": "sk-a" },
  "first_model_b": { "url": "https://api.example.com/v1", "model": "model-x", "api_key": "sk-b" }
}
```

## Limitations (v1)

- Upstreams must speak OpenAI Chat Completions (`openai_legacy`); Messages, Responses, Embeddings, and legacy Completions are not proxied.
- `n > 1` is clamped to `1` with a warning.
- The middle stores no conversation state; clients must replay the full history each turn.
- Host/Origin validation is enforced for loopback binds; redirects from upstreams are always refused.
- Only one mid-stream hot switch is allowed per streamed response.
