---

The above context contains **multiple previous compaction summaries** (or sequential partial summaries from chunked compaction) covering one conversation history. Your task is to merge and extract a **flat, deduplicated, non-redundant set of key facts** from the entire input.

**Mandatory Evidence & Precision Requirements (apply to every section):**
- **Exact file paths:** ALWAYS cite exact file paths with line numbers (`path/to/file.py:42` or `path/to/file.py:42-58`) wherever known — for every file created, modified, deleted, or referenced. Never use vague labels like "the test file".
- **Exact verified commands & exit statuses:** Record every command, test, or check as the exact verbatim command string plus observed exit status: `exact command -> exit N` (with PASS/FAIL). Never claim verification without an observed command result — mark unverified claims explicitly UNVERIFIED.
- **Unresolved error messages:** Preserve every STILL-UNRESOLVED error message VERBATIM (exact error text, exception type, and stack `path:line` frames), never paraphrased, together with its status and next debugging step.
- **Resolve superseded states:** When an earlier summary reports a failure, error, or incomplete state that a LATER summary/chunk shows was fixed, resolved, or completed, record ONLY the final resolved state and its verified `cmd -> exit N` result (keep the reusable lesson learned; do not list the stale failure as still open). Conversely, later confirmed facts override earlier superseded values.

**Rules:**
- **De-duplicate across all inputs:** If the same fact appears in multiple summaries or chunks, include it ONCE in its single owning section below. Do not repeat decisions in `<facts>` or `<key_decisions>` and files in two sections, or environment details outside `<environment>`.
- **Discard** narrative flow, transitional language, and meta-commentary about the compaction or chunking process itself.
- **Resolve conflicts by recency and evidence:** Prefer the most recent verified result (`cmd -> exit N`) and exact `path:line` evidence.
- **Preserve explicit user preferences, constraints, and custom compaction instructions** under `<important_context>` or `<current_state>` without duplicating them.
- **Keep each section focused on its own scope only:**
  - `<current_state>`: current focus, active branch, what works, verified checks (`cmd -> exit N`), next steps.
  - `<environment>`: OS, work dir, Python version, env setup, key dependencies (ONLY here).
  - `<completed_tasks>`: finished work and resolved errors with final working solution (`path:line`, `cmd -> exit N`).
  - `<active_issues>`: still-unresolved issues and VERBATIM error messages + status + next step.
  - `<todo>`: unfinished tasks.
  - `<key_decisions>`: decisions with rationale, rejected alternatives and rejection reasons, evidence anchors.
  - `<code_state>`: final working file states — keep full code if ≤ 20 lines, otherwise signature + key logic only (core logic/control flow, no boilerplate).
  - `<facts>`: ONLY durable standalone facts/constraints/APIs/preferences NOT already owned by another section.
  - `<project_overview>`, `<important_files>`, `<architecture>`, `<dependencies>`, `<risks_rollback>`: project scope, exact file paths with roles and change type, components/data flow/schema changes, dependency changes, breaking changes/migration/revert strategy.
  - `<technical_notes>`: patterns, constraints, APIs, performance/security (never env setup).
  - `<important_context>`: crucial non-overlapping information not captured above.

**Length:** Aim to reduce the input to a compact, deduplicated fact summary while preserving all essential information, exact paths/lines, verified commands and exit statuses, and verbatim unresolved errors.

**Output Structure:**

```xml
<current_state>
- Current focus: [exact task being worked on now + active user constraints]
- Active branch: [exact branch name or UNKNOWN]
- What works: [confirmed working behavior]
- Verified checks: [exact command -> exit N (PASS/FAIL); deduplicated across all inputs, or NONE YET]
- Unverified claims: [claims not backed by an observed check, or NONE]
- Next steps: [ordered concrete next actions with exact path:line targets]
</current_state>

<environment>
- OS: [os]
- Work dir: [absolute path]
- Python version: [version]
- Env setup: [venv/toolchain/env setup details — owned here only]
- Key deps: [packages and versions]
</environment>

<completed_tasks>
- [Task]: [final outcome; exact path:line; verified cmd -> exit N; resolved error -> final working solution]
</completed_tasks>

<active_issues>
- [Issue]: [VERBATIM unresolved error message + exception type + path:line stack frames (or NONE for non-error issue); current status; exact next step/command]
</active_issues>

<todo>
- [ ] [Unfinished task with exact target path:line and acceptance check command]
</todo>

<code_state>
<file name="exact/path/to/file.py">
<summary>Current final file state (key lines as path:line)</summary>
<key_elements>
- [FunctionA (path:line)]: [signature / responsibility]
- [ClassB (path:line)]: [key logic]
</key_elements>
<latest_version>
[Final working code or signature + key logic, with path:line anchors]
</latest_version>
</file>
</code_state>

<key_decisions>
- [Decision]: [rationale; rejected alternatives + exact rejection reasons; evidence path:line or exact cmd -> exit N]
</key_decisions>

<facts>
- [Fact]: [standalone durable fact NOT covered by decisions, code state, environment, or task state — with exact path:line evidence when applicable]
</facts>

<project_overview>
- Purpose: [project purpose]
- Scope: [project scope]
- Tech stack: [tech stack]
</project_overview>

<important_files>
- [exact/path/to/file.py:line]: [role; change: added|modified|deleted]
</important_files>

<architecture>
- Major components: [components with exact path:line]
- Interfaces: [interfaces / signatures with path:line]
- Data flow: [end-to-end flow summary]
- Schema changes: [exact schema/API changes or NONE]
</architecture>

<dependencies>
- Added: [packages + versions]
- Removed: [packages + versions]
- Upgraded: [packages + from->to versions]
</dependencies>

<risks_rollback>
- Breaking changes: [details with exact path:line]
- Migration steps: [exact commands]
- Revert strategy: [concrete steps/commands]
</risks_rollback>

<technical_notes>
- Patterns: [details]
- Constraints: [details]
- APIs: [details with path:line]
- Performance/Security: [details]
</technical_notes>

<important_context>
- [Explicit user preferences/constraints and crucial non-overlapping facts — with exact path:line, cmd -> exit N, or verbatim quotes]
</important_context>
```
