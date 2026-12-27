# Kimix Quick Start

This guide covers environment setup, installation, and basic CLI usage.

---

## Install

From the project root (the directory containing `pyproject.toml`), run:

```bash
python install.py
```

`install.py` handles the full setup: dependency sync, native runtime download, and command-line tool registration. Once finished, the `kimix` command is ready to use.

---

## Environment Variables

Configure API keys before running. Priority: JSON config `api_key` field > `KIMI_API_KEY` > `KIMIX_API_KEY`.

| Variable | Description |
|----------|-------------|
| `KIMI_API_KEY` | Kimi API key |
| `KIMIX_API_KEY` | Fallback API key |

**Linux / macOS:**
```bash
export KIMI_API_KEY=your-api-key
```

**Windows PowerShell:**
```powershell
$env:KIMI_API_KEY="your-api-key"
```

---

## CLI Usage

### Subcommands

| Subcommand | Description | Common Options |
|------------|-------------|----------------|
| `serve` | Start HTTP server (OpenCode style) | `--host` (default `127.0.0.1`), `--port` (default `4096`) |
| `ssecli` | SSE CLI debugger for `kimix serve`. Supports `/new`, `/abort`, `/status`, `/sessions`, `/messages`, `/clear`, `/compact[:N]`, `/export[:path]`, `/help`; press `Ctrl+C` or send EOF (`Ctrl+D` / `Ctrl+Z`) to exit | `--host`, `--port`, `--debug` (saves raw event log as `sse_log_<YYYYMMDD_HHMMSS>.txt`) |

**Examples:**

```bash
# Start HTTP server
kimix serve --port 4096

# Use SSE CLI debugger
kimix ssecli --host 127.0.0.1 --port 4096 --debug
```

### LLM Config Initialization

If no `--config` is provided, the built-in default (`src/kimix/default_config.json`) is used.

Run `/init` in the interactive terminal to create the default config interactively:
```
/init
```

**Config fields:**

| Field | Required | Description |
|-------|----------|-------------|
| `type` | Yes | Provider type — see [Supported Providers](#supported-providers) below |
| `model` | Yes | Model name for API requests |
| `url` | Yes | API base URL |
| `max_context_size` | Yes | Max context length (`128k`, `200k`, `256k`, `512k`, `1M`) |
| `capabilities` | No | Model capabilities: `thinking`, `always_thinking`, `image_in`, `video_in` |
| `api_key` | No | API key (falls back to env vars) |
| `custom_headers` | No | Custom HTTP headers |
| `oauth` | No | OAuth config, e.g. `{"storage": "file", "key": "my-key"}` |
| `loop_control` | No | Loop params: `max_steps_per_turn`, `max_retries_per_step`, `reserved_context_size`, `compaction_trigger_ratio` |
| `max_tokens` | No | Max tokens per request |
| `show_thinking_stream` | No | Stream the full reasoning text. Default `false`: a compact `thinking...` line with one liveness dot every 3 seconds, then one summary line (`1200 tokens, 68.3 tps`) when the reasoning block ends — the token count covers that block, and the rate is timed on this client from the moment the request was sent (before the provider's prefill) to the block's last chunk, so the time-to-first-token is included and only local rendering is excluded. That summary is the only place throughput is printed; no extra line follows the response |
| `thinking_effort` | No | `off`, `low`, `medium`, `high`, `xhigh`, `max` |
| `temperature` | No | Sampling temperature `[0.0, 2.0]` |
| `background` | No | Background task settings |
| `notifications` | No | Notification settings |
| `mcp` | No | MCP (Model Context Protocol) config |
| `env` | No | Extra env vars (dict) |

### Supported Providers

`type` accepts the provider identifiers grouped below (mirroring `kimi_cli/llm.py`):

**Core providers**

| `type` | Notes |
|--------|-------|
| `kimi` | Moonshot / Kimi |
| `xai` | xAI (Grok) |
| `openai_legacy` | OpenAI Chat Completions |
| `openai_responses` | OpenAI Responses API |
| `anthropic` | Anthropic Claude |
| `google_genai` | Google GenAI (legacy alias for `gemini`) |
| `gemini` | Google Gemini (Google AI Studio) |
| `vertexai` | Google Vertex AI (legacy alias for `vertex`) |
| `vertex` | Google Vertex AI |

**OpenAI-compatible providers (Hermes-ported)**

`ai-gateway`, `alibaba`, `alibaba-coding-plan`, `arcee`, `azure-foundry`, `copilot`, `custom`, `deepinfra`, `deepseek`, `fireworks`, `gmi`, `huggingface`, `kilocode`, `kimi-coding`, `nous`, `novita`, `nvidia`, `ollama-cloud`, `opencode-zen`, `openrouter`, `qwen-oauth`, `stepfun`, `upstage`, `xiaomi`, `zai`

**Special-mode providers**

| `type` | Notes |
|--------|-------|
| `actual` | Actual Computer (Codex-style API) |
| `bedrock` | AWS Bedrock (Converse API) |
| `minimax` | MiniMax (Anthropic-compatible) |
| `openai-codex` | OpenAI Codex (ChatGPT backend) |
| `copilot-acp` | GitHub Copilot ACP subprocess (external agent; no in-process LLM) |

> When `api_key` / `url` are omitted, the provider registry falls back to each provider's standard environment variables (e.g. `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY`, `XIAOMI_API_KEY`, `GLM_API_KEY`/`ZAI_API_KEY`, `MINIMAX_API_KEY`). See `kimi-cli/src/kosong/providers/__init__.py` for the full per-provider list.

Load custom config:
```bash
kimix --config=<path>
```

### Launch Options

| Flag | Description |
|------|-------------|
| `-c`, `--clean` | Auto-delete cache on exit |
| `--no_think` | Disable thinking mode |
| `--no_yolo` | Disable YOLO mode |
| `--no_color` | Disable colored output |
| `--manually-cot` | Enable manual CoT (may use multiple sessions) |
| `-s`, `--skill-dir` | Custom skill directory (repeatable) |
| `--config` | JSON config path. Searches: cwd parents, package parents, `PATH` |
| `--sub_agent` | JSON config path for the `sub_agent` sub-provider (same lookup as `--config`; overrides the `sub_agent` entry in `--config`, inherits missing provider fields from the main config) |
| `--planner` | JSON config path for the `planner` sub-provider (same lookup and inheritance rules as `--sub_agent`) |
| `--researcher` | JSON config path for the `researcher` sub-provider (same lookup and inheritance rules as `--sub_agent`) |
| `--connect[=PID]` | Forward stdin to another running Kimix CLI instead of starting a new agent |
| `--middle` | Run the standalone middle-end OpenAI relay instead of the interactive agent; requires a middle config via `--config` (see [tutorial 8](8_middle_en.md)) |
| `--host` / `--port` | Middle listen address; override `_middle.host` / `_middle.port` (defaults `127.0.0.1:4098`) |
| `--token` | Require `Authorization: Bearer <token>` on middle requests |
| `--allow-remote` | Allow binding middle to a non-loopback address (also requires `--token`) |
  | `--doctor` | Probe a running middle from its config and verify version/port/config hash |
  | `--reset-state` | Delete the middle state cache before starting |
  | `--analyze` | Enable middle analyze mode (agent research instrumentation, off by default) |
  | `--analyze-output <path>` | Write the analyze report to this file (implies `--analyze`) |
  | `--analyze-format <auto\|json\|markdown>` | Analyze report format (default auto by file extension) |

> **Auto-loading skill directories**: On startup, Kimix also reads `.kimix/skill.json` in the current directory. If it contains a `skill_dir` field (string or array of strings) and the directories exist, they are automatically appended to the default skill search paths.

#### IPC Connect Mode

Every normal interactive Kimix CLI automatically starts an authenticated loopback IPC server and registers itself as `.kimix_cache/pid_<pid>`. No separate server command is required. The running CLI accepts local terminal input and remote input through the same queue, so injected prompts and `/` commands behave as if they were typed into that CLI.

Run the connect client from the **same project working directory** as the target CLI:

```bash
# Send one prompt to the first available CLI in this project
printf 'Explain this project\n' | kimix --connect

# Send two separate inputs to a specific CLI process
printf '/context\nSummarize the current task\n' | kimix --connect=12345
```

Use `--connect=<PID>` (or `--connect <PID>`) to select a particular server; omit the PID to select the first valid registration. The PID is part of each registration filename and can also be obtained from your operating system's process manager.

- **Redirected stdin:** the complete input is sent in one request. The server splits LF and CRLF lines and queues each line as a separate prompt or command. Requests are limited to 16 MiB.
- **Interactive stdin:** each line entered is forwarded immediately. Press `Ctrl+C` or send EOF to stop the client.
- **Client-only process:** connect mode does not load provider configuration, create a session, or run an agent loop. It only forwards input; agent responses remain in the target CLI's terminal rather than being returned to the client.

Discovery accepts only live Python/Kimix processes registered for the current project. Stale registrations are removed during discovery, and a normal CLI exit removes its own registration.

### Interactive Commands

| Command | Description |
|---------|-------------|
| `<path>` | Load file. `.py` files are executed directly (`__file__` points to the file); other files are read entirely as a single prompt |
| `/file:<path>` | Read entire file as a single prompt |
| `/todo:<path>` | Scan code files for TODO comments and prompt the agent to implement them. Supports `.py`, C/C++ family (`.c/.cpp/.h/.java/.js/.ts/.go/.rs`, etc.), Shell (`.sh/.bash/.zsh`), HTML/XML, Pascal, Lisp, SQL, and more |
| `/clear` | Clear current context |
| `/summarize` | Summarize context to memory |
| `/exit` | Exit |
| `/help` | Show help |
| `/context` | Print context usage |
| `/fix:<command>` | Run command, auto-retry on error |
| `/txt` (or `/t`) | Multi-line text mode (end with `/end` or `/e`, cancel with `/cancel` or `/cl`) |
| `/goal` (or `/g`) | Run one multiline request with verification in the current session. Finish with `/end` or `/e`. Cancel with `/cancel` or `/cl`. |
| `/init` | Interactive LLM config initialization (resets session) |
| `/compact` | Compact the current session's conversation context |
| `/distill[:dry-run\|draft\|active\|base=<rev>\|<focus>]` | Distill the current conversation plus Git evidence into revision-anchored RepoMem memories (saved as `draft` by default — promote to `active` to serve them to the agent). Git repositories only; see [tutorial 9](9_repomem_en.md) |
| `/export:<path>` | Export the current session's messages to the specified file |
| `/resume:<id>` | Close current session and resume a session by ID |
| `/store:<id>` | Copy the current session to a new named session |
| `/load:<id>` | Copy a named session into a new anonymous session |
| `/reflection` | Reflect on the current conversation context, find misunderstandings caused by the current agent design, and change the source code to improve the project (requires a non-empty context; writes a change report to `docs/reflection_report_*.md`) |
| `/supervisor` (or `/super`) | Enter multi-line input mode to create a session with the Supervisor role and execute one task (end with `/end` or `/e`, cancel with `/cancel` or `/cl`) |
| `/plan` / `/plan:<file>` | Use the TodoMaker Agent to generate a task plan. Task requirements are provided via multi-line input (end with `/end` or `/e`); `<file>` specifies the plan output file path, and will be overwritten if it already exists. After generation, you can review and modify the plan, then confirm to execute; a review prompt is appended after execution |
| `/cmd:<command>` | Execute system command |
| `/code:<path> [args...]` | Run a script file (`.py` or other executables) with optional arguments |

### Queue multiple goals

Regular prompts let the model decide when to finish. Each `/goal` enables verification for one request, including reminders about unfinished todos and unverified code changes. Inside `/txt`, each new `/goal` starts a separate request. Use a single `/end` to submit the batch.

```text
/txt
/goal
Fix empty input handling in the parser.
Cover the regression with a test.
/goal
Update the CLI to show the parser error.
Check its exit code.
/end
```

The goals run in order in the same conversation. The next ordinary prompt uses regular mode.

In regular mode, the chosen provider controls tool use, reasoning effort and when to finish. Piping input does not enable adaptive reasoning. `/goal` turns on bounded verification and task reminders for that request.

Both modes detect tool loops and runaway reasoning or text by default. In `loop_control`, set `tool_loop_guard_enabled` or `stream_loop_guard_enabled` to `false` to disable the corresponding detector. `KIMIX_LOOP_DETECTION_ENABLED=0` or `1` overrides the stream setting. The Python client attempts recovery up to twice after a stream loop. Set `stream_loop_recovery_rounds` to `0` to stop immediately on detection.

Both modes enable five context settings by default. Set any of these to `false` in `loop_control` to turn it off, including during `/goal`.

| Setting | What it does |
| --- | --- |
| `git_context_enabled` | Adds Git status at the start of a new main or explore session in a repository. |
| `prefix_change_notices_enabled` | Reports tool and skill changes while the prompt prefix is cached. |
| `constraint_ledger_enabled` | Carries user constraints through compaction and into subagent prompts. |
| `todo_compact_injection_enabled` | Preserves unfinished todos in compaction summaries. |
| `working_state_injection_enabled` | Adds missing working-state evidence to compaction summaries. |

Automatic memory retrieval (`auto_memory_retrieval_enabled`), background notifications to the model (`llm_notifications_enabled`) and extra workflow instructions (`worker_guidance_enabled`) remain off by default. Start a new session to change the cached system prompt.

---

## MCP (Model Context Protocol)

Kimix can act as both an MCP client and an MCP server.

### Using MCP Servers

Add an MCP server to Kimix so that its tools, resources, and prompts are available to the agent:

```bash
# stdio server
kimix mcp add --transport stdio my-server -- npx -y @example/mcp-server

# streamable HTTP server
kimix mcp add --transport http my-server https://api.example.com/mcp

# list configured servers
kimix mcp list

# test a connection
kimix mcp test my-server
```

Project-level servers can also be committed to version control in `.kimix/mcp.json`. Kimix automatically merges global (`~/.kimi/mcp.json`), project (`.kimix/mcp.json`), and explicitly supplied configs, with explicit configs taking highest priority.

### Serving Kimix as an MCP Server

Expose the current Kimix runtime to external MCP clients such as Claude Desktop or Cursor:

```bash
# stdio (for clients that spawn a subprocess)
kimix mcp serve --transport stdio

# streamable HTTP
kimix mcp serve --transport http --host 127.0.0.1 --port 4097
```

By default the server exposes:

- **tools**: every tool in the active agent toolset
- **resources**: `AGENTS.md`, `README.md`, and project files under the work directory
- **prompts**: the agent's system prompt

Use `--no-resource` or `--no-prompt` to disable resources or prompts. Use `--agent-file` to load a specific agent specification.


