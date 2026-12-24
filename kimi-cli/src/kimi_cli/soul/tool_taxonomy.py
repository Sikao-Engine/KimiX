"""Shared tool classification constants.

Single source of truth for "which tools edit files" and "which tools can
run verification", so the target-churn provider (P1) and the verification
gate never drift apart.
"""

from __future__ import annotations

# Tools whose primary effect is modifying a file's content.
EDIT_TOOLS: frozenset[str] = frozenset(
    {
        "write",
        "edit",
        "apply_patch",
        "ApplyPatch",
        "HashEdit",
        "write_plan",
        "edit_plan",
        # Pre-rename spellings of the plan tools: a session recorded before
        # the rename still counts its edits.
        "WritePlan",
        "EditPlan",
        # Aliases used by other tool naming schemes.
        "Write",
        "Edit",
        "Replace",
        "StrReplace",
    }
)

# Plan-editing tools: their target is a plan document, never source code, so
# they do not trigger the "run tests after editing code" verification nudge.
PLAN_EDIT_TOOLS: frozenset[str] = frozenset(
    {"write_plan", "edit_plan", "WritePlan", "EditPlan"}
)

# Tools that execute arbitrary shell commands.
SHELL_TOOLS: frozenset[str] = frozenset({"bash", "pwsh", "Run"})

# Tools that execute code/commands (shells plus the Python tool).
EXECUTION_TOOLS: frozenset[str] = SHELL_TOOLS | frozenset({"python", "Python"})

# Retired todo tool names, built from parts so they never appear literally.
RETIRED_TODO_TOOL_NAMES: frozenset[str] = frozenset(
    f"todo_{verb}" for verb in ("write", "update")
)

# Tools that can act as verification signals for the gate capability check
# (`_can_verify`): execution tools (shells + python) can run the project's own
# tests/checks; todo tools exist for condition 1 (unfinished todos) only and
# are deliberately NOT counted as code-edit verification by the classifier.
TODO_TOOL_HINTS: frozenset[str] = frozenset({"todo_list"}) | RETIRED_TODO_TOOL_NAMES
VERIFICATION_TOOL_HINTS: frozenset[str] = EXECUTION_TOOLS | TODO_TOOL_HINTS

# Source/config extensions whose edits require verification. Markdown/txt and
# other prose formats are docs-only edits and must not trigger a test nudge.
CODE_EDIT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".pyi",
        ".pyw",
        ".js",
        ".mjs",
        ".cjs",
        ".jsx",
        ".ts",
        ".tsx",
        ".mts",
        ".cts",
        ".go",
        ".rs",
        ".java",
        ".kt",
        ".kts",
        ".scala",
        ".c",
        ".cc",
        ".cpp",
        ".cxx",
        ".h",
        ".hh",
        ".hpp",
        ".hxx",
        ".cs",
        ".fs",
        ".vb",
        ".rb",
        ".php",
        ".swift",
        ".m",
        ".mm",
        ".lua",
        ".pl",
        ".pm",
        ".r",
        ".jl",
        ".dart",
        ".ex",
        ".exs",
        ".erl",
        ".clj",
        ".sh",
        ".bash",
        ".zsh",
        ".ksh",
        ".fish",
        ".ps1",
        ".psm1",
        ".bat",
        ".cmd",
        ".sql",
        ".proto",
        ".graphql",
        ".gql",
        ".vue",
        ".svelte",
        ".astro",
        ".html",
        ".htm",
        ".css",
        ".scss",
        ".sass",
        ".less",
        ".json",
        ".jsonc",
        ".json5",
        ".yaml",
        ".yml",
        ".toml",
        ".xml",
        ".ini",
        ".cfg",
        ".conf",
        ".env",
        ".gradle",
        ".cmake",
        ".mk",
        ".dockerfile",
    }
)

# Prose/documentation extensions: edits to only these files need no test run.
DOC_EDIT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".md",
        ".mdx",
        ".markdown",
        ".txt",
        ".rst",
        ".adoc",
        ".asciidoc",
        ".tex",
        ".org",
        ".log",
        ".csv",
        ".tsv",
    }
)

# Extensionless / special file names treated as prose documents.
_DOC_FILE_NAMES: frozenset[str] = frozenset(
    {
        "readme",
        "license",
        "licence",
        "changelog",
        "changes",
        "authors",
        "contributors",
        "notice",
        "todo",
    }
)

# Argument keys that carry the target file path for edit tools.
PATH_PARAM_KEYS: tuple[str, ...] = ("path", "file_path", "filename")

# Argument keys that carry the command string for shell tools.
COMMAND_PARAM_KEYS: tuple[str, ...] = ("command", "cmd", "code")


def is_docs_only_path(path: str | None) -> bool:
    """True when *path* names a prose/documentation file (no tests needed).

    An unknown or missing path is never docs-only: we only suppress the
    verification nudge when every edited file is provably a document.
    """
    if not path:
        return False
    from pathlib import Path

    p = Path(str(path).replace("\\", "/"))
    suffix = p.suffix.lower()
    if suffix in DOC_EDIT_EXTENSIONS:
        return True
    if suffix in CODE_EDIT_EXTENSIONS:
        return False
    return p.name.lower() in _DOC_FILE_NAMES


_SCRATCH_PATH_SEGMENTS: frozenset[str] = frozenset(
    {".bench-tmp", ".kimix_cache", "__pycache__"}
)


def is_scratch_path(path: str | None) -> bool:
    """True when *path* names a scratch/temp file (repro script, cache)."""
    if not path:
        return False
    normalized = str(path).replace("\\", "/").strip()
    if not normalized:
        return False
    if normalized.startswith(("/tmp/", "tmp/", "/var/tmp/")):
        return True
    parts = [p for p in normalized.split("/") if p]
    return any(part in _SCRATCH_PATH_SEGMENTS for part in parts)


def is_code_edit_path(path: str | None, *, tool_name: str | None = None) -> bool:
    """True when an edit targets source/config code (requires verification)."""
    if tool_name in PLAN_EDIT_TOOLS:
        return False
    if is_scratch_path(path):
        return False
    if not path:
        # Unknown target: conservative (unless it is a known plan tool).
        return True
    return not is_docs_only_path(path)
