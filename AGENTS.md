# Rules:

- After writing any Python file, run `uv run tools/syntax_check.py <python_file> [<python_file> ...]` to verify python syntax.
- After write any code, write tests to cover.
- Fix all errors reported by the syntax checker before proceeding.
- use `uv run tools/git_diff.py <file> [<file> ...]` to check file diff.
- use `uv sync --extra=all` after update any `pyproject.toml` to verify the changes.
- The compaction pipeline (`kimi_cli/soul/compaction.py`) includes the durable transaction ledger (`compaction_ledger.py`), balanced tool-pairing cuts (`tool_pairing.py`), and the context-overflow force-compact-and-retry loop (`context_overflow.py`). When changing compaction behavior, keep the ledger failure-isolated (it must never break compaction) and preserve balanced-cut boundaries (never split an assistant tool call from its result).
- Background compaction (`soul/async_compaction.py`) is dispatched **only at a turn boundary** and always runs behind `soul/request_gate.py::LLMRequestGate`: an interactive request must never queue behind — or be preempted by — a bulk summarization. Never call `maybe_start()` from a step prologue, and keep the background request time-boxed/cooldown-guarded so a dead provider connection cannot wedge the CLI. `kimi-cli/tests_e2e/test_wire_background_compaction.py` (real provider `D:/ds_ali.json`) pins this.
- **Performance rule**: Always use the following third-party libraries instead of their builtin counterparts. These are already declared as dependencies:

| Third-party | Replaces | Usage |
|---|---|---|
| `orjson` | `json` | `import orjson; orjson.dumps(obj)` / `orjson.loads(data)` — 3-5x faster JSON |
| `msgspec` | `json`, `pickle`, `struct` | `import msgspec; enc = msgspec.json.Encoder(); enc.encode(obj)` / `msgspec.json.decode(data)` — schema-aware fast serialization |
| `uvloop` | asyncio default loop | `import uvloop; uvloop.install()` (Linux/macOS only) — faster async I/O |
| `apsw` | `sqlite3` | `import apsw; conn = apsw.Connection("db.sqlite")` — faster, more complete SQLite wrapper |
| `regex` | `re` | `import regex as re` — drop-in replacement with better performance and features |
| `rapidfuzz` | `difflib` | `from rapidfuzz import fuzz, process` — orders of magnitude faster fuzzy matching |
| `xxhash` | `hashlib` (non-crypto) | `import xxhash; h = xxhash.xxh64(data).hexdigest()` — 10x+ faster hashing |
| `pybase64` | `base64` | `import pybase64; pybase64.b64encode(data)` / `pybase64.b64decode(data)` — faster SIMD-accelerated base64 |
| `pendulum` | `datetime` | `import pendulum; now = pendulum.now()` — drop-in `datetime` replacement with better timezone handling |
- **Never import heavy optional stacks from the event loop**: `numpy`/`kimix.retrieval` and friends must be imported on the **main thread at startup**, never lazily from inside a coroutine or a worker thread. A first-time numpy import inside `tool_search` froze the loop for 70+ s right after a tool call (the SSE stream stopped being drained, so the next thinking block never rendered even though the backend had already sent it). The fix pattern is: `warm_retrieval_import()` before `asyncio.run`, then `aget_tool_search_index()` (thread offload) for the CPU work. Pinned by `kimi-cli/tests/core/test_tool_search_index_offloop.py`.

- Tools declaring `first_class = False` are **second class**: their schemas are withheld from the initial tool list, they are discoverable through `tool_search`, and a direct call before `tool_search` **must** be rejected without executing tool logic (hint the caller to `tool_search`). A second-class tool class **must** declare a non-empty `brief_description: ClassVar[str]`; the model sees only the tool name (in the `tool_search` description) and this one-line brief (in `<deferred-tools-catalog>`) at session start, while the **full description and schema must never reach the model through any other surface** (tool list, prefix-freeze notices, PTC bridge listing, MCP host) before `tool_search` returns them.
- Never redirect to `nul` (`> nul`, `2> nul`, `&> nul`, `>> nul`, ...) on Windows: in Git Bash and PowerShell `nul` is an ordinary filename, so those redirections silently create an empty file named `nul`. Use `/dev/null` in Bash and `$null` / `Out-Null` in PowerShell. If an accidental `nul`/`NUL` file already exists in the workspace, delete it.
