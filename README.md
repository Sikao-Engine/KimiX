# Kimi-CLI-X

> [中文文档](README_zh.md)

## Install

```bash
python install.py
```

`install.py` handles the whole setup: dependency sync, native runtime download, and tool registration. On Windows it also makes sure PowerShell 7.x (`pwsh`) is available — via `winget`, or by unpacking the latest GitHub release into `~/.kimi/bin` (`python install.py --install-powershell-local` runs just the local zip install without winget or prompts). If PowerShell 7 is still missing when the `pwsh` tool first starts a process, the tool offers to download and install it into that local directory using `install.py`; if you decline, it warns and runs commands through the PowerShell 5.1 compatibility layer (`powershell.exe` with PS7 syntax downgraded).

If `uv sync` cannot reach a package index (a mirror answers `403 Forbidden`, or
`pypi.org` aborts the TLS handshake), the installer probes the well-known PyPI
endpoints and retries the sync/tool install against every reachable one, then
falls back to a lock-only and finally a cache-only sync. Override it when you
know which index works in your network:

```bash
python install.py --index-url https://pypi.tuna.tsinghua.edu.cn/simple  # alias: --mirror
python install.py --offline                 # reuse the uv cache, no network
python install.py --insecure-host mirrors.aliyun.com  # corporate MITM proxy
python install.py --no-index-fallback       # never probe/retry other mirrors
```

> **Note:** This repo supports not only KIMI LLM but also various API keys! Like OpenAI, Anthropic, etc. Default config templates are in `docs/`; use `kimix --config=xx.json` after setup.

![teasor](kimix_en.png)

## Why Kimi-CLI-X?

Kimi-CLI-X is a deep optimization of the original Kimi-CLI, focusing on **prompt efficiency**, **tool reliability**, and **extensibility**, plus new tools for real-world development.

### Optimizations

1. **Lean system prompts** — Compressed initial prompts and tool descriptions down to ~2000 tokens while covering nearly all built-in tools.
2. **Hardened permissions & validation** — Properly handles Shell and other tool validations to reduce retry loops from failures.
3. **Better subprocess output** — Redirects large outputs to temp files and filters redundant logs for easier backend retrieval.
4. **Simpler concurrency** — Streamlined design for subprocesses, sub-agents, and background tasks.
5. **Programmable prompts** — Allows custom system prompt injection at the upper layer for flexible scenarios.
6. **Explicit conversation management** — Clearer multi-task orchestration and state tracking.
7. **Write-and-validate** — Auto format checks and warnings on strict config files to prevent model-hallucinated errors.
8. **Multi-API support** — Import custom configs compatible with OpenAI, Anthropic, and more.
9. **Verified backends** — Tested against kimi, xai, anthropic, openai_legacy, openai_responses, google_genai/gemini, vertexai/vertex, plus 25+ Hermes-ported providers (deepseek, openrouter, xiaomi, zai, minimax, bedrock, ...). See `kimi-cli/tests/core/test_create_llm.py` and the [Supported Providers](docs/tutorials/1_quick_start_en.md#supported-providers) list.

### New Capabilities

| Capability | Description |
|------------|-------------|
| **Interactive shell tools** | Start and continue `Bash`/`Powershell`/`Run` sessions via `task_id`, with optional `wait_for_pattern`. |
| **Docx / PDF conversion** | Built-in document conversion without external deps. |
| **Python script execution** | Agent can run Python scripts directly. |
| **Error logging** | Records tool-call errors for model backtracking and improvement. |
| **Script system** | Combines prompts with Python logic to orchestrate complex tasks. |
| **Enhanced web fetch (fetch_url)** | Headless-browser-based Markdown output (not plain text), supports `output_path` and auto-truncation for超长 content; zero external service dependency. |
| **Best-of-N sampling (`AgentSwarm` `parallel_sample`)** | Run the SAME task N times in isolated workspaces (git worktree / temp copy), pick the winner via `self_eval` or `majority` selection, then apply and verify the winning diff — never a silent accept. |
| **Middle-end multi-provider relay** | Run `kimix --middle --config=middle.json` as a standalone OpenAI Chat Completions endpoint in front of N `openai_legacy` upstreams, with ring rotation, session pinning, cooldowns, streaming hot-switch, and persistent auto state. Independent from multi-API-key rotation. See [tutorial 8](docs/tutorials/8_middle_en.md). |
| **Git-based memory (RepoMem)** | `/distill` turns the current conversation plus Git evidence into revision-anchored, anti-rot memories stored in `.git/repomem/memory.db`; the agent reads and maintains them through the second-class `repomem_query` / `repomem_mutate` tools, and Git hooks keep anchors fresh. See [tutorial 9](docs/tutorials/9_repomem_en.md). |

### Scriptable Workflows (Core Advantage)

Unlike traditional CLI interaction where you type commands one by one, **Kimi-CLI-X lets you write Python scripts to orchestrate entire workflows**. You can combine prompts, loops, conditionals, and tool calls into fully automated, reproducible task pipelines:

```python
from kimix import *
from pathlib import Path

clear_default_context()

for i in Path('docs').glob('*.md'):
    prompt(f'''According to the new git commits, update document `{i}`''')
```

Benefits:

- **Batch automation**: Use native Python syntax (`for` loops, file globbing) to fire tasks at multiple files at once.
- **Complex orchestration**: Freely compose mode switches, tool calls, and logic into multi-stage, multi-branch workflows.
- **Reproducible & maintainable**: Workflows live as version-controlled scripts, not ephemeral chat history.

---

### Context Memory Architecture

Kimi-CLI-X embeds an **automatic context memory system** inside the `KimiSoul` core loop, keeping long conversations coherent without manual intervention. Three layers work together:

#### 1. Conversation History Index (HistoryIndex)

Root, subagent, temporary, forked, and SDK sessions persist dense append-only `context.jsonl` files, with a sibling `history.jsonl` archive. Each message or control record occupies one line. Prompt changes, checkpoints, reverts, resets, and compaction are replayed to reconstruct the active view; obsolete bytes are not rewritten. Clearing or compaction therefore does **not** securely erase old content—physical session deletion is the secure-erasure path.

Every user/assistant/tool message is indexed incrementally into an in-memory **BM25 postings index** with Latin/code terms, CJK bigrams, and literal short-query fallback. The full durable history is retained without a 500-turn cap. Restarting streams `history.jsonl` once to rebuild the index; warm searches use memory only and never rescan the file.

#### 2. Automatic Context Compaction (SimpleCompaction)

Triggered when context token ratio hits `compaction_trigger_ratio` or free space falls below `reserved_context_size`:

- **Retention policy**: Recent N rounds kept verbatim (depth adapted by `adaptive_preserve_depth` — deepened on errors, thinking, multi-file edits, etc.); first message always kept (primacy effect).
- **LLM summarization**: Old messages compressed into structured summaries via a lightweight LLM call; thinking blocks discarded.
- **Cascade handling**: When already-compacted content is compressed again (depth ≥3), switches to `COMPACT_CASCADE` prompt to prevent information degradation.
- Post-compaction, all rounds marked `is_compacted` in HistoryIndex for future retrieval.

#### 3. Persistent Git-Anchored Memory (RepoMem)

Context memory keeps one session coherent; RepoMem makes knowledge survive across sessions and clones. It lives in the repository's Git metadata (`.git/repomem/memory.db`, shared by every worktree, never committed) and requires an initialized Git repository. `/distill[:dry-run|draft|active|base=<rev>|<focus>]` builds a secret-redacted TaskEvidencePackage from the Git diff and the session's tool outputs, has the model answer with a `repomem-distill-v1` bundle of Curator deltas (SKIP / ADD / PATCH_DELTA / SUPERSEDE / LINK_ONLY) plus feedback signals, then applies the whole bundle in one transaction. New memories stay `draft` by default; `active` promotes only `test_verified` items that carry an `applies_to`/`tested_by` anchor, and trust levels are clamped so distillation can never mint human trust. Anchors record the verified revision and content hashes, so memory freshness is computed (`fresh` / `drifted` / `broken`) and code changes yield `H0`–`H4` impact hints instead of silently stale advice. The agent reaches memory through two second-class tools — `repomem_query` (search, reverse_lookup, get, related, history, diff, evaluate_change, status) and `repomem_mutate` (add, patch with `base_version`, link/unlink, rebind, verify, archive/restore, resolve_impacts, feedback; hard delete is blocked for agents) — which it discovers via `tool_search`. Git hooks (`python -m kimix.memory hooks install`) record LLM-free reproject markers on commit/merge/checkout/rewrite. See [tutorial 9](docs/tutorials/9_repomem_en.md).

---

### Agent Harness: Self-Regulation & Reminders

Regular prompts let the model decide when to finish. Use `/goal` for a multiline request that needs verification. End it with `/end`, or queue several `/goal` blocks inside one `/txt` batch.

- **Goal verification** gives the agent bounded reminders about unfinished todos, unmet acceptance criteria and code edits that lack a passing check. The next regular prompt returns to the default behavior.
- **Loop protection** runs by default in both modes. It detects repeated tool calls, identical failures and runaway reasoning or text. A high call count alone triggers a reminder only in `/goal`.
- **Session context** is enabled by default in both modes. KimiX includes Git status at startup, reports tool and skill changes, and preserves constraints, unfinished todos and working-state evidence across compaction. Automatic memory retrieval, background notifications to the model and extra workflow instructions remain opt-in.
- **Todo reminders** give the agent a final opportunity to address unfinished items in a goal.
- **Budget reminders** (opt-in) — wrap-up warnings as the per-turn step/time budget runs out, so the agent finishes gracefully instead of being cut off.
- **Decision-aware compaction** — compaction summaries preserve a `Decisions & Conclusions` and a `Verification Status` section, so early decisions and verified work survive.
- **Context pruning** — stale tool outputs, thinking blocks, and near-duplicate content are automatically elided to reclaim context space.

### todo_list
The `todo_list` tool tracks multi-step plans — one tool, one item shape:
- Read (omit `todos`), upsert (`mode='merge'`, default), whole-tree write (`mode='replace'`), `mode='clear'`, with per-todo notes.
- Nested sub-todos via `parent=`/`scope=`; `complete=true` finishes a subtree in one call, `rename_to` renames in place.
- Re-declaring an existing title with different numbering, punctuation, case or word order is refused instead of duplicating it (`on_conflict='reuse'|'append'` to opt out).

### Best-of-N Sampling

`AgentSwarm`'s `parallel_sample` mode runs the **same task N times** in isolated workspaces (git worktree / temp copy), picks the winner by model self-evaluation or majority vote, then applies and verifies the winning diff. Failures are explicit errors — never silently accepted.

---

## Documentation Index

### Tutorials

| Document | Description |
|----------|-------------|
| [`docs/tutorials/1_quick_start_en.md`](docs/tutorials/1_quick_start_en.md) | Quick start guide: one-command install, CLI args, and interactive commands. |
| [`docs/tutorials/2_long_task_en.md`](docs/tutorials/2_long_task_en.md) | Long task strategy in KimiX. |
| [`docs/tutorials/3_builtin_tools_en.md`](docs/tutorials/3_builtin_tools_en.md) | Complete built-in tool guide: file I/O, search, code execution, process management, doc conversion, plan mode, sub-agents, plus prompt strategies and best practices. |
| [`docs/tutorials/4_skills_en.md`](docs/tutorials/4_skills_en.md) | Custom skill authoring: design principles, directory structure, `SKILL.md` spec, resource organization, testing, packaging, and installation. |
| [`docs/tutorials/5_server_en.md`](docs/tutorials/5_server_en.md) | HTTP server tutorial: FastAPI + SSE, OpenCode-compatible REST API, session management, event streaming, SSE CLI debugger, dummy mode, and client implementation. |
| [`docs/tutorials/6_multi_provider_en.md`](docs/tutorials/6_multi_provider_en.md) | Multi-provider configuration: route sub-agents and planner to different LLM providers with role-tagged `sub_providers`. |
| [`docs/tutorials/7_builtin_tool_injection_en.md`](docs/tutorials/7_builtin_tool_injection_en.md) | Built-in tool injection: extend read/write/edit via per-session JSON-RPC servers declared in `.kimix/config.json`, with `tools/kimix_lsp.py` as the reference implementation. |
| [`docs/tutorials/8_middle_en.md`](docs/tutorials/8_middle_en.md) | Middle-end multi-provider relay: run `kimix --middle` as an OpenAI-compatible gateway over N `openai_legacy` providers, covering config, routing, streaming hot-switch, persistence, admin endpoints, and remote security. |
| [`docs/tutorials/9_repomem_en.md`](docs/tutorials/9_repomem_en.md) | Git-based memory (RepoMem): distill conversation context with `/distill`, the memory model (kinds, lifecycles, trust, anchors, freshness, `H0`–`H4` impact hints), the human CLI, and how to let the agent use and maintain memories with `repomem_query` / `repomem_mutate`. |

### Config Reference

| File | Description |
|------|-------------|
| [`docs/config.json`](docs/config.json) | Sample model config with `model`, `url`, `api_key`, `capabilities`, etc. |
| [`docs/middle.json`](docs/middle.json) | Sample middle-end config: an alias-to-provider map plus `_middle` settings for `kimix --middle --config=middle.json`. |
| [`docs/middle_frontend.json`](docs/middle_frontend.json) | Sample frontend config pointing at a local middle-end (`model: "auto"`, loopback URL + `port`, no `api_key` needed on loopback). |
| [`docs/sub_provider_link.json`](docs/sub_provider_link.json) | Sample config that registers a sub-provider from another JSON file via `{"role": "sub_agent", "json": "subagent.json"}` (searched up the parent directories; links are not recursive). |
| [`docs/subagent.json`](docs/subagent.json) | Linked sub-provider config referenced by `docs/sub_provider_link.json` (its root fields become one sub-provider; any sub-providers it declares itself are ignored). |
| [`.kimix/config.json`](.kimix/config.json) | Workspace behavior config: `protected_write_paths`, `protected_read_paths`, `forbidden_commands`, etc. |
| [`.kimix/skill.json`](.kimix/skill.json) | Workspace skill directory config: `skill_dir` field (string or array) for extra skill directories, resolved relative to workspace. |
