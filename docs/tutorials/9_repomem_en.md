# Git-Based Memory (RepoMem): Distill Context, Query from the Agent

RepoMem is KimiX's **persistent, Git-anchored memory system**. While the built-in context memory (HistoryIndex + SimpleCompaction) only keeps a *single session* coherent, RepoMem writes reusable knowledge — pitfalls, lessons, decisions, verification evidence — into a per-repository store so later sessions (and later agents) start with what earlier sessions learned.

Three properties make it "Git-based" rather than "a chat log in a database":

- **Git-only gate** — RepoMem refuses to open outside an initialized Git repository (`NotAGitRepoError`). There is no fallback "global" memory.
- **Revision-anchored** — every memory can be bound to real code (file, line range, symbol, glob, test ref) *at a specific revision* (`commit:<sha>` or worktree snapshot `ws:<hash>`), with content hashes recorded on bind.
- **Anti-rot** — anchors are re-projected on demand against the current tree, each memory gets a freshness value (`fresh` / `drifted` / `broken` / `unknown`), and changed code produces impact hints (`H0`–`H4`) with suggested dispositions instead of silently stale advice.

Storage lives inside the repository's Git metadata: `<git-common-dir>/repomem/memory.db` (SQLite, WAL). It is shared by all worktrees of the same repo, never committed, and never touches your working tree.

---

## 1. Quick Start

```bash
# Inside a Git repository
kimix                 # interactive session

# ... do some work, then persist what you learned:
/distill

# Later sessions: the agent queries RepoMem through its tools
# (repomem_query / repomem_mutate, see section 4)
```

Optional but recommended — keep anchors fresh automatically:

```bash
python -m kimix.memory --work-dir . hooks install
```

---

## 2. Memory Model

### 2.1 Kinds, lifecycles, trust

| Field | Values |
|-------|--------|
| `kind` | `task_summary` (historical record of one task), `lesson`, `experience`, `pitfall`, `decision`, `fact` |
| `lifecycle` | `draft` (written but not served by default search), `active` (served), `superseded` (replaced by a newer memory), `archived` (soft-deleted) |
| `trust_level` | `human_verified`, `test_verified`, `agent_inferred`, `untrusted_import` |

Notes:

- Default search only returns `lifecycle = active`. Drafts stay invisible to the agent until you promote them.
- `test_verified` should only be claimed when a passing verification command exists in real tool output; agents cannot mint `human_verified` (`/distill` clamps it down to `agent_inferred`).
- `locked_by_human` marks human-owned memories; agents are told not to modify them.
- Bodies are normalized per kind. `lesson` / `experience` / `pitfall` bodies carry the structured fields `when`, `symptom`, `rule` (or `steps[]`), `why`, `dont`, `verify`, `not_applicable_when`. `task_summary` bodies carry `goal`, `constraints`, `root_cause`, `approach`, `final_change_summary`, `failed_attempts[]`, `verification[]`.

### 2.2 Anchors

An anchor binds a memory to code. It stores the path, the optional line span, the revision it was verified at, and hashes of the bound blob / range / normalized text (plus a truncated `code_excerpt_at_verified`).

| Field | Values |
|-------|--------|
| `kind` | `range`, `file`, `path_glob`, `symbol`, `test_ref` |
| `watch_scope` | `range`, `symbol`-signature, `file`, `path_glob` — what change invalidates the anchor |
| `rel` (memory↔anchor relation) | `applies_to`, `evidence_at`, `demonstrated_by`, `tested_by`, `counterexample` |
| `role` | `primary`, `context`, `example`, `anti_example`, `test` |
| `strength` | `explicit`, `symbol`, `inferred` |

`rel` matters semantically: `applies_to` / `tested_by` anchors are the ones that let the lifecycle policy of `/distill` promote an item to `active`. `counterexample` records a *rejected* approach at the place it failed.

Memory-to-memory links use `supports`, `contradicts`, `supersedes`, `related`, `derived_from`, `part_of`.

### 2.3 Freshness and the anti-rot impact hints

Freshness of a memory is derived from its anchors by comparing the verified revision with the current one:

| Freshness | Meaning |
|-----------|---------|
| `fresh` | Anchor text/hash still matches |
| `drifted` | File/range/symbol changed since verification |
| `broken` | File deleted, symbol gone, or match ambiguous |
| `unknown` | Not computable yet |

`evaluate_change(base, target)` walks a revision range and returns *candidates* with a hint level:

| Hint | Trigger (ordered by priority) | Typical disposition |
|------|-------------------------------|---------------------|
| `H4_CONTRADICTED` | Negative feedback (`misleading` / `irrelevant` / `test_failed`) exists on the memory | `patch` / `supersede` / `archive` |
| `H3_MISSING` | File deleted, symbol missing, or anchor match state is `deleted` / `moved_candidate` / `ambiguous` | `rebind` / `archive` |
| `H2_MODIFIED` | Watched range/file/signature hash changed | `patch` / `rebind` / `archive` |
| `H0_RELOCATED` | Range merely shifted (same text, new lines) or file renamed | `keep` or `rebind` |
| `H1_CONTEXT` | Only surrounding context changed | `keep` |

The hint does not mutate anything. Only an explicit action (`verify` / `keep`, `rebind`, `patch`, `supersede`, `archive`, `defer`) applies a decision — report them through `resolve_impacts` (or `python -m kimix.memory review`). Each candidate also carries a computed `freshness`: the same conditions that produce `H3_MISSING` (file deleted, symbol missing, `deleted` / `moved_candidate` / `ambiguous`) always report `broken`, so the hint level and the freshness value never disagree.

---

## 3. Distilling Your Context into Memory (`/distill`)

`/distill` is the user-facing entry point: it turns the **current conversation** — plus the Git evidence of what actually changed — into versioned memory deltas.

### 3.1 Syntax

```text
/distill[:dry-run|draft|active|base=<rev>|<focus>]
```

| Argument | Effect |
|----------|--------|
| (none) | Standard run. New memories are saved as `lifecycle = draft` for your review. |
| `draft` | Same as default, explicit. |
| `active` | Ask the policy to promote eligible items straight to `active` (see 3.5). |
| `dry-run` | Build the evidence package and print the distillation prompt without calling the LLM and without writing anything. |
| `base=<rev>` | Override the base revision of the diff evidence. Default: `HEAD` when the worktree is dirty, else `HEAD~1` when it exists, else `HEAD` (or `UNBORN` in a repository with no commit yet). |
| `<focus>` | Free-text focus hint for the distillation (e.g. `/distill:active anchor hashing edge cases`). |

### 3.2 Guards

`/distill` aborts with a clear message when:

- there is no active session, or the context is empty;
- the session working directory is not inside an initialized Git repository (`RepoMem /distill is only supported inside an initialized Git repository.`).

### 3.3 What the pipeline does

1. **Build a `TaskEvidencePackage`** — deterministic and secret-redacted:

   | Field | Content |
   |-------|---------|
   | `repo_id`, `branch`, `worktree_id` | Repository identity |
   | `base_rev_id`, `result_rev_id` | `commit:<sha>` or worktree snapshot `ws:<hash>` |
   | `changed_files` | `git diff` name/status entries since `base` |
   | `diff_summary` | Unified diff, redacted, capped (default 16000 chars) |
   | `referenced_paths` | Paths touched by tool calls in the session |
   | `verification` | Test/typecheck/lint commands run in the session with exit codes and a redacted output summary |
   | `failed_attempts` | Erroring commands with their redacted signal |
   | `completion_report` | The soul's completion summary, if any |
   | `similar_memories` | Top existing memories matching the focus / changed file stems (id, version, kind, title, rule preview, anchors) |
   | `used_memory_ids` | `mem_...` IDs the session actually touched |
   | `focus` | Your `<focus>` hint |

2. **Prompt the LLM** with the contract: inspect the full conversation context *and* the evidence package, do not modify source files, and emit exactly one fenced block tagged `repomem-distill-v1`:

   ```repomem-distill-v1
   {"schema_version": 1,
    "task_summary": {"title": "...", "body": {"goal": "..."}, "trust_level": "agent_inferred",
                     "anchors": [{"path": "src/x.py", "start_line": 1, "end_line": 20, "rel": "evidence_at"}]},
    "items": [{"action": "ADD", "kind": "pitfall", "title": "...", "body": {"when": "...", "rule": "..."},
               "trust_level": "agent_inferred",
               "anchors": [{"path": "src/x.py", "start_line": 5, "end_line": 12, "rel": "applies_to"}]}],
    "feedback": [{"memory_id": "mem_...", "signal": "helpful"}]}
   ```

   Rules stated to the model: at most **one** `task_summary`; **zero to N** reusable lessons (zero is explicitly ideal for trivial tasks — no invented noise); every lesson body must fill `when`, `symptom`, `rule`/`steps`, `why`, `dont`, `verify`, `not_applicable_when`; `trust_level = test_verified` only when backed by a passing command in tool output; never store secrets. The block may be omitted entirely (`task_summary: null`, `items: []`).

3. **Parse and validate the bundle** (`parse_distill_bundle`) — accepts a ```` ```repomem-distill-v1 ```` fence, a `<repomem-distill-v1>` tag, or a bare JSON object. Invalid JSON, an unsupported `schema_version`, an unknown Curator action, a missing `target_memory_id` / `base_version` / `changes` / `title` is a hard rejection: nothing is written.

4. **Apply as Curator deltas** inside one transaction, then print:

   ```text
   /distill applied: created=3 patched=1 superseded=0 skipped=2
   New memory IDs: mem_..., mem_..., mem_...
   ```

   Any `warnings` from the store (e.g. duplicate candidates) are printed as warnings.

### 3.4 Curator actions

| Action | Required fields | Effect |
|--------|-----------------|--------|
| `SKIP` | — | Nothing written; recorded in `skipped` with the model's reason |
| `ADD` | `kind`, `title`, `body` (or the flat lesson fields) | New memory (`dedupe="off"`; duplicates are the model's job, guided by `similar_memories`) |
| `PATCH_DELTA` | `target_memory_id`, integer `base_version`, non-empty `changes` (or `body_patch`) | Field-level delta patch; optional `anchors[]` are then linked to the new version |
| `SUPERSEDE` | `target_memory_id`, `base_version`, new `title`/`body`/`kind` | Old memory marked `superseded` by a new memory |
| `LINK_ONLY` | `target_memory_id`, plus `link={dst_id, rel}` and/or `anchors[]` | Only adds links/anchors to an existing memory |

`feedback[]` entries (`helpful` / `misleading` / `irrelevant` / `test_failed`) are applied to the referenced memories; a missing ID is ignored.

### 3.5 Lifecycle, trust, and idempotency policy

These rules are enforced by the handler, not by the model's promises:

- **Draft by default.** Without `active`, every new item (including `task_summary`) is saved with `lifecycle = draft`. It only enters agent search results after you review and promote it (`python -m kimix.memory edit ... --set 'lifecycle="active"'`); `verify` re-binds anchors but does not change the lifecycle.
- **Selective promotion under `active`.** An item is promoted to `active` only when `_item_promotable` holds: `trust_level == "test_verified"` **and** at least one anchor with a `path` whose `rel` is `applies_to` or `tested_by`. Everything else stays `draft`.
- **Trust clamping.** Any `task_summary` whose `trust_level` is not one of `test_verified` / `agent_inferred` / `untrusted_import` is clamped to `agent_inferred`. For items, `human_verified` is downgraded to `agent_inferred` as well — `/distill` can never mint human trust.
- **Idempotency.** Every write carries a key rooted at `distill:<session_id>:<base_rev_id>:<result_rev_id>`: `…:task_summary` for the summary, `…:item:<index>` for each item, and `…:item:<index>:anchor:<anchor_index>:<rel>:<path>:<start_line>` for each anchor link. Re-running the same distillation over the same range cannot duplicate memories, and two anchors that share a path and start line (e.g. an `applies_to` and a `tested_by` anchor on the same line) stay distinct because index and `rel` are part of the key.
- **Atomicity.** The whole bundle is applied in one transaction (`Store.tx()` on SQLite, `tx_begin` / `tx_commit` / `tx_rollback` on the native backend); a failure rolls the bundle back.
- **Re-validation.** `apply_distill_bundle` re-parses the bundle it receives, so direct callers cannot inject malformed structures.

### 3.6 Reviewing and promoting drafts

```bash
python -m kimix.memory --work-dir . search "cursor" --mode experience   # default hides drafts
python -m kimix.memory --work-dir . show mem_... --json                 # full body + anchors
python -m kimix.memory --work-dir . edit mem_... --version 1 --set 'lifecycle="active"' --reason "reviewed"
python -m kimix.memory --work-dir . verify mem_... --version 2          # refresh anchors at the current tree
```

Memory search is hybrid (FTS/BM25 + identifier/symbol/path channels, RRF-fused, freshness-weighted, packed to a token budget). Two modes:

| Mode | Purpose | Freshness filter default |
|------|---------|--------------------------|
| `experience` (default) | Lessons worth reusing right now | `fresh`, `unknown`, `drifted` |
| `history` | Historical task records (`task_summary` survives even when `broken`) | all four values |

---

## 4. How the Agent Uses Memory

The agent does **not** get memories pushed into its context. It reads and maintains them through two tools declared in `src/kimix/agent_worker.json`:

```json
"tools": [ ..., "kimix.memory.tools:repomem_query", "kimix.memory.tools:repomem_mutate" ],
"second_class_tools": [ ..., "repomem_query", "repomem_mutate" ]
```

Both are **second-class tools**: at session start the model only sees their names and one-line briefs in the `<deferred-tools-catalog>` (`Query RepoMem Git-anchored lessons and code memories.` / `Mutate RepoMem memories with versioned delta patches.`). The full description and parameter schema are returned only after the model calls `tool_search`, and a direct call before `tool_search` is rejected. This keeps the two tools' schemas out of the initial prompt while leaving memory available whenever the model looks for it.

Both tools open RepoMem on the *session working directory*. Outside a Git repository they return a tool error (`RepoMem is only supported inside an initialized Git repository.`) instead of failing the turn.

### 4.1 `repomem_query` (read-only)

| `action` | Key parameters | Returns |
|----------|----------------|---------|
| `status` | — | `repo_id`, `root`, `db_path`, `branch`, `head_sha`, `worktree_id`, `backend`, schema version |
| `search` | `query`, `keywords[]`, `symbols[]`, `paths[]`, `path`, `start_line`+`end_line`, `rev`, `mode` (`experience`/`history`), `freshness[]`, `top_k` (1–50), `token_budget` (100–50 000) | Ranked memory **cards** (`id`, `kind`, `title`, `rule_preview`, `version`, `lifecycle`, `freshness`, `why_matched[]`, `anchors[]`, `warnings[]`, `score`), packed to the token budget |
| `reverse_lookup` | `path`, `start_line`, `end_line`, `rev`, `include_indirect`, `context_lines` (0–500), `top_k` | Memories anchored to those lines, plus context-window and file/glob-ranked matches |
| `get` | `memory_id` or batch `ids[]`, `rev` | Full memory records with bodies, anchors, links |
| `related` | `memory_id`, `depth` (1–6) | Graph neighbours |
| `history` | `memory_id` | Audit trail of versions/events |
| `diff` | `memory_id`, `from_version`, `to_version` | Field-level diff between two versions |
| `evaluate_change` | `base` / `rev`, `target` | Impact candidates with `H0`–`H4` hint levels; never mutates anchors |

Every returned memory body is labelled **untrusted reference data**, not instructions — a memory can never tell the agent to run something.

### 4.2 `repomem_mutate` (versioned CRUD)

| `action` | Required | Effect |
|----------|----------|--------|
| `add` | `kind`, `title`, `body` | Creates a memory (default `lifecycle=draft`, `trust_level=agent_inferred`) |
| `patch` | `memory_id`, **`base_version`**, `changes` | Field-level delta only; whole-memory rewrites are rejected. Optimistic lock on `base_version` (`ConflictError` on mismatch) |
| `link` / `unlink` | `memory_id` + `dst_id` or `anchor`, `rel` | Add/remove memory-to-memory links or code anchors |
| `rebind` | `memory_id`, `updates` (`path`/`start_line`/`end_line`), `rev` | Re-aim an anchor at the moved code |
| `verify` (alias `keep`) | `memory_id`, `rev` | Re-bind anchors to the current revision and refresh the hashes |
| `archive` | `memory_id` | Soft delete |
| `restore` | `memory_id` | Undo an archive |
| `resolve_impacts` | `decisions[]` | Apply upper-layer dispositions (`keep` / `rebind` / `patch` / `supersede` / `archive` / `defer`) from a prior `evaluate_change` |
| `feedback` | `memory_id`, `signal` (`helpful`/`misleading`/`irrelevant`/`test_failed`), `note` | Record usefulness; negative signals drive `H4_CONTRADICTED` |

Agent-side safeguards:

- `delete` / `hard_delete` are **blocked for agent actors** (`Hard delete is disabled for agent actors by default; use action='archive' (soft delete).`).
- Memories with `locked_by_human` are off-limits to agents.
- Every write records an audit reason and actor (`agent:tool`), readable later via `history` / `diff`.

### 4.3 The loop the agent is expected to follow

```text
1. repomem_query  action=evaluate_change  base=HEAD target=worktree   # which memories does my change affect?
2. repomem_query  action=search           query="<task terms>"       # or: action=reverse_lookup path=... start_line=.. end_line=..
3. repomem_query  action=get              ids=["mem_..."]            # read the full rule + why + verify
4. repomem_query  action=related          memory_id="mem_..."        # contradiction / superseding neighbours
5. ... inspect the code, run the verification the memory prescribes ...
6. repomem_mutate action=feedback         memory_id="mem_..." signal=helpful|misleading|test_failed
7. repomem_mutate action=patch|rebind|verify|archive ...             # keep the store true to the code
8. repomem_mutate action=resolve_impacts  decisions=[...]            # close out the impact batch
```

### 4.4 Steering the agent in your prompt

Because the tools are second-class, a little nudge goes a long way:

```text
Before changing `src/kimix/memory/distill.py`, query RepoMem for lessons about it
(`tool_search` for repomem_query, then search and reverse_lookup on the file and lines
you are about to edit). Follow any lesson whose anchors are fresh, and record a
`misleading` feedback signal for any that are wrong. After the fix passes tests,
record what you learned with repomem_mutate (patch an existing memory if one already
covers the topic; add a new pitfall only if it is genuinely new).
```

Practical tips:

- Phrase the trigger in the task's own vocabulary — memory search fuses keywords, symbols, paths, and body text.
- Tell the agent to **patch** rather than re-add: `PATCH_DELTA` needs `base_version`, so the agent must `get` the memory first.
- Ask the agent to bind anchors to the exact lines (`rel='applies_to'`, `rel='tested_by'` for the test that proves the rule), otherwise the memory cannot be promoted or re-verified.
- For pure reference reading, `mode='history'` exposes `task_summary` records of past tasks on the same module.

---

## 5. Human CLI

RepoMem ships its own CLI (`python -m kimix.memory` or `python -m kimix.memory.cli`). **Global flags must come before the subcommand**: `--work-dir` (default `.`), `--db` (SQLite override), `--json`, `--native auto|1|0`.

| Command | Purpose |
|---------|---------|
| `status` | Repository identity, DB path, backend (`python`/`cpp`), schema version |
| `search [query] [--path P] [--kind K] [--top-k N] [--budget N] [--mode experience\|history] [--freshness F]` | Hybrid search; text output prints `id [kind/freshness] title` + rule preview |
| `at path:START-END [--top-k N] [--context-lines N] [--include-indirect]` | Reverse lookup: what do we know about this code location |
| `show ID [--code verified\|live] [--rev R]` | Full record (optionally with the verified excerpt or the live code) |
| `graph ID [--depth N]` | Related-memory graph |
| `add --kind K --title T --body JSON [--from-file F] [--trigger T] [--lifecycle draft\|active] [--trust L] [--anchor path:START-END]...` | Create a memory by hand (`--from-file` takes a full JSON record instead) |
| `edit ID --version N --set field=json ... [--body-patch JSON] [--reason R]` | Field-level patch (optimistic lock on `--version`) |
| `link SRC --dst DST / --anchor path:START-END [--rel R] [--version N]` | Link to another memory or an anchor |
| `unlink SRC --dst DST \| --anchor-id ID [--rel R]` | Remove a link |
| `rebind ID [--path P] [--start N] [--end N] [--rev R] [--version N]` | Move an anchor onto the relocated code |
| `verify ID [--rev R] [--version N]` | Re-verify anchors against the current tree |
| `rm ID... [--hard --yes] [--purge-history] [--dry-run]` | Archive by default; hard delete requires `--hard --yes` after a preview |
| `restore ID [--version N]` | Undo an archive |
| `log ID` / `diff ID --from V --to V` | Audit trail / version diff |
| `impact BASE..TARGET [--persist-inbox]` / `impact BASE TARGET` | Impact report with `H0`–`H4` hints (`..` optional; target defaults to the worktree) |
| `review [--auto-keep-h0]` | Evaluate `HEAD..worktree`, persist the candidate batch, and (with `--auto-keep-h0`) batch-`keep` every `H0_RELOCATED` candidate |
| `export [--format jsonl\|md] [--out FILE]` | Portable dump (memory + anchors + links per record) |
| `import FILE [--dry-run] [--update]` | Import JSONL / Markdown projection back into a store |
| `rebuild-fts` | Rebuild the full-text index |
| `hooks install\|uninstall\|status` | Manage the Git hooks block |
| `gc-obs [--max-snapshots N]` | Trim anchor observation history (default 32 snapshots) |

Examples:

```bash
# A hand-written pitfall bound to lines 20-40 of a file
python -m kimix.memory --work-dir . add \
  --kind pitfall --title "Cursor cache trap" \
  --body '{"when":"editing the cursor cache","rule":"always recompute bounds","verify":"pytest tests/memory"}' \
  --trust test_verified --lifecycle active --anchor src/kimix/memory/search.py:20-40

# After a commit: which memories did my change touch?
python -m kimix.memory --work-dir . review
python -m kimix.memory --work-dir . review --auto-keep-h0

# Share memory with a teammate
python -m kimix.memory --work-dir . export --format md --out repomem.md
python -m kimix.memory --work-dir . import repomem.md --dry-run
```

Note on `--anchor`: the CLI parses `path:START-END` (or `path:START-END:<rel>` when the relation name is purely alphabetic). When in doubt, pass `--anchor path:START-END` — the relation defaults to `applies_to`.

---

## 6. Keeping Memory Fresh

### 6.1 Git hooks

```bash
python -m kimix.memory --work-dir . hooks install      # post-commit, post-merge, post-rewrite, post-checkout
python -m kimix.memory --work-dir . hooks status
python -m kimix.memory --work-dir . hooks uninstall
```

`install` appends a marked block (`# >>> kimix-repomem >>>` … `# <<< kimix-repomem <<<`) to each hook, idempotently, and respects `core.hooksPath`. The handler (`python -m kimix.memory.cli hooks-event …`) is deterministic and LLM-free: it records a lightweight `reproject` marker in the store's `outbox` and exits 0 unconditionally, so a hook can never block a commit, checkout, or merge.

### 6.2 Review after commits

`impact` / `review` compares a revision range, projects every anchor onto the target snapshot, and reports candidates. `review` persists the batch and (with `--auto-keep-h0`) batch-applies `keep` to purely relocated anchors. `H2_MODIFIED` / `H3_MISSING` / `H4_CONTRADICTED` candidates are meant for a human or an agent to inspect and then `patch`, `rebind`, `supersede`, or `archive`.

### 6.3 Human ownership and hygiene

- Mark memories you own with `locked_by_human` (agents must not edit them).
- Use `feedback` (`misleading`, `test_failed`) instead of deleting: negative feedback is what raises `H4_CONTRADICTED` later.
- Prefer `archive` over hard delete, and run `gc-obs` periodically to keep observation history bounded.
- `/distill` redacts secrets from the evidence package (`diff_summary`, verification output, `completion_report`) and forbids storing credentials, but review exported memory before sharing it (`export --format md`).

---

## 7. Limits and Gotchas

- **Git only.** No Git repository → `NotAGitRepoError`; `/distill` and both tools refuse to run.
- **The store is per clone.** `<git-common-dir>/repomem/memory.db` is shared between worktrees of one clone but is *not* tracked by Git. Use `export` / `import` to move memory between clones or machines.
- **Drafts are invisible to the agent.** After `/distill`, promote what is worth keeping (`lifecycle=active`); otherwise the agent's search will not return it.
- **Path and `--anchor` quirks.** Global CLI flags precede the subcommand; `--anchor` takes `path:START-END` (optionally `:rel`).
- **Anchors never move by themselves.** Freshness is a computed observation; only `verify`, `rebind`, `resolve_impacts(keep)`, or `review --auto-keep-h0` advance an anchor's verified revision.
- **`patch` needs `base_version`.** A stale version raises `ConflictError` — re-`get` the memory and re-apply the delta.
- **Native parity.** The C++ backend (`bin/kimix_native/memory.py` + `_memory_compat.py`) implements the same kernel semantics; `status` reports `backend: cpp` with `native_active: true` when it is in use, and Python is the reference implementation.

---

## 8. Related

- Tutorial 3 — Built-in tools guide (tool overview and prompt strategies).
- Tutorial 8 — Middle-end relay (an unrelated but comparable "multi-provider" layer).
- `docs/NATIVE_INTEGRATION.md` — how the optional native runtime is synced and loaded.
- Source: `src/kimix/memory/` (`service.py` is the API surface, `distill.py` the `/distill` pipeline, `search.py` hybrid search, `impact.py` the `H0`–`H4` anti-rot logic, `tools.py` the two agent tools).
