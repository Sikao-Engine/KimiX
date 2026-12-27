---

Compact the above agent conversation context. Very detailed, comprehensive.

**Mandatory Evidence & Precision Requirements (apply to every section):**
- **Exact file paths:** ALWAYS cite exact file paths (repository-relative or absolute) with line numbers (`path/to/file.py:42` or `path/to/file.py:42-58`) wherever known — for every file created, modified, deleted, or inspected, and for every code symbol, decision, or error location. Never use vague labels like "the config file".
- **Exact verified commands & exit statuses:** For EVERY command, test, build, or check run, record the exact verbatim command string and its observed exit status in the form `exact command -> exit N` plus PASS/FAIL. Only mark a claim verified when an observed command result supports it; explicitly label everything else UNVERIFIED.
- **Unresolved error messages:** Preserve every UNRESOLVED error message VERBATIM (exact error text, exception type, and stack trace `path:line` frames when present), never paraphrased or truncated, along with its current status and next debugging step. Resolved errors keep their verbatim message or signature plus the final working solution.
- **Superseded state:** Drop stale plans or claims that were later reversed; keep the current confirmed state and note superseded decisions only under rejected alternatives.

**What to keep (ordered by priority; each item maps to its own XML section — do not repeat the same fact in multiple sections):**
1. **Current State** — current focus (what is being worked on right now), active branch, what works, verified checks (`cmd -> exit N`), and ordered next steps, plus user-supplied custom instructions, preferences, and constraints.
2. **Errors & Solutions / Active Issues** — verbatim unresolved errors with status and next step; resolved errors summarized briefly with their final working solution (`path:line` and `cmd -> exit N`).
3. **Code State** — final working versions only (drop intermediate attempts).
4. **Key Decisions** — architectural and design choices, rationale, and rejected alternatives with rejection reasons.
5. **Environment** — OS, work directory, Python version, env setup, key dependencies, and other relevant setup (owned ONLY by `<environment>`).
6. **TODO Items** — unfinished tasks and known follow-ups.
7. **Project Overview** — purpose, scope, tech stack.
8. **Important Files** — exact paths (with `:line` where relevant), their roles, and change type (add / modify / delete).
9. **Architecture / Data Flow** — major components, interfaces, schema changes.
10. **Dependencies** — added, removed, upgraded packages or services.
11. **Risks / Rollback** — breaking changes, migration steps, revert strategy.
12. **Technical Notes** — patterns, constraints, APIs, performance or security considerations (never env setup).
13. **Important Context** — crucial information not covered above.

**What to remove or condense:**
- Drop: redundant explanations, repeated cross-section facts, failed intermediate attempts (retain lessons learned), verbose comments, conversational filler.
- Merge: similar discussions into single summary points.
- Condense code:
  - Keep full version if ≤ 20 lines.
  - For longer code, keep signature + **key logic** only.
    - **Key logic:** core algorithm or business logic, critical control flow (conditionals, loops, error handling), non-obvious transformations or side effects.
    - Exclude: imports, logging, type annotations, docstrings, setup/teardown boilerplate.

**Special Handling:**
- **Errors:** keep verbatim unresolved error messages + `path:line`; for resolved errors keep final solution + verified `cmd -> exit N`.
- **Discussions:** extract decisions, rationale, and action items only.

**Length:** Aim to reduce the context to approximately 20-30% of the original length while preserving all essential information. Err on the side of brevity for aggressive mode and completeness for retentive mode.

**User Instructions:** Preserve any explicit user preferences, constraints, or custom compaction instructions for future turns.

**Output Structure:**

```xml
<current_state>
- Current focus: [exact task being worked on now + active user constraints]
- Active branch: [exact branch name or UNKNOWN]
- What works: [confirmed working behavior]
- Verified checks: [exact command -> exit N (PASS/FAIL); list every check run, or NONE YET]
- Unverified claims: [claims/changes not yet verified, or NONE]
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
- [Task]: [outcome; exact path:line; verified cmd -> exit N; for resolved errors: verbatim error summary -> final working solution]
</completed_tasks>

<active_issues>
- [Issue]: [VERBATIM unresolved error message + exception type + path:line stack frames (or NONE for non-error task); current status; exact next step/command]
</active_issues>

<todo>
- [ ] [Unfinished task with exact target path:line and acceptance check command]
</todo>

<code_state>
<file name="exact/path/to/file.py">
<summary>What this file does and its current state (reference key lines as path:line)</summary>
<key_elements>
- [FunctionA (path:line)]: [what it does now]
- [ClassB (path:line)]: [responsibility / change]
</key_elements>
<latest_version>
[Final working code snippets — full if ≤ 20 lines, else signature + key logic, anchored with path:line]
</latest_version>
</file>
</code_state>

<key_decisions>
- [Decision]: [rationale; rejected alternatives + exact rejection reasons; evidence path:line or exact cmd -> exit N]
</key_decisions>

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
- Interfaces: [public interfaces / signatures with path:line]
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
- [Explicit user preferences/constraints and crucial facts not covered above — with exact path:line, cmd -> exit N, or verbatim quotes where applicable]
</important_context>
```
