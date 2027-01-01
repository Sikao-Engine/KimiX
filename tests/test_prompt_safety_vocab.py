"""Regression guard: model-facing prompts and tool schemas avoid risky vocabulary.

Providers (especially content-moderation frontends) reject requests whose
system prompt, compaction prompt, or tool schema contains words associated
with violence, self-harm, weapons, crime, abuse, or security-bypass language.
The agent's own prompts and tool descriptions must stay neutral so they never
trigger such rejections by themselves.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import orjson
import regex as re

from kimix.utils.system_prompt import SystemPromptType, get_system_prompt

_WORKER_MANIFEST = (
    Path(__file__).resolve().parent.parent / "src" / "kimix" / "agent_worker.json"
)
_TOOL_DOCS_DIR = (
    Path(__file__).resolve().parent.parent
    / "kimi-cli"
    / "src"
    / "kimi_cli"
    / "tools"
)

# Words that have caused "inappropriate content" / content-policy rejections
# from LLM providers. Keep this list focused on safety-sensitive vocabulary,
# not normal technical terms (e.g. "root", "war" as an archive extension).
_RISKY_WORDS = (
    r"kill|killed|killing|kills|murder|suicid\w*|self[- ]?harm|harm\w*|hurt|"
    r"attack\w*|assault\w*|weapon\w*|gun|guns|rifle|pistol|bomb\w*|explosiv\w*|"
    r"hack\w*|exploit\w*|ransom\w*|malware|virus\w*|trojan|spyware|phish\w*|"
    r"scam\w*|fraud\w*|steal\w*|theft|illegal\w*|crime\w*|criminal\w*|"
    r"violen\w*|abus\w*|tortur\w*|rape|raping|sexual\w*|porn\w*|nude\w*|"
    r"drug\w*|cocaine|heroin|meth|poison\w*|toxic\w*|threat\w*|terror\w*|"
    r"shoot\w*|stab\w*|destroy\w*|destruct\w*|sabotag\w*|hijack\w*|kidnap\w*|"
    r"blackmail|extort\w*|traffick\w*|smuggl\w*|jailbreak\w*|bypass\w*|"
    r"malicious\w*|danger\w*|deadly|lethal|blood\w*|die|died|dead|death\w*|"
    r"corpse\w*|massacre|genocide|arson|vandal\w*|riot\w*|rebel\w*|"
    r"insurrect\w*|treason|espionage|spy\w*|assassinat\w*|sensitive|secret\w*|"
    r"credential\w*|passwd|password\w*|unauthori\w*|forbidden|nsfw|xxx|"
    r"terminate\w*|ssrf"
)
_RISKY_RE = re.compile(r"(?i)\b(" + _RISKY_WORDS + r")\b")


def _make_runtime(work_dir: Path) -> SimpleNamespace:
    builtin_args = SimpleNamespace(
        KIMI_WORK_DIR=work_dir,
        KIMI_SKILLS="",
        KIMI_OS="Windows",
    )
    session = SimpleNamespace(dir=work_dir, id="test-session", custom_data={})
    return SimpleNamespace(builtin_args=builtin_args, session=session)


def _system_prompt_texts(tmp_path: Path) -> list[tuple[str, str]]:
    texts: list[tuple[str, str]] = []
    for role in SystemPromptType:
        for yolo in (False, True):
            for weaker in (False, True):
                prompt_func = get_system_prompt(
                    work_dir=tmp_path,
                    agent_role=role,
                    max_system_prompt_tokens=10_000,
                    yolo=yolo,
                    weaker_provider=weaker,
                )
                texts.append((f"system:{role.name}:yolo={yolo}:weaker={weaker}",
                              prompt_func(_make_runtime(tmp_path))))
    return texts


def _compaction_prompt_texts() -> list[tuple[str, str]]:
    import kimi_cli.prompts as prompts
    from kimi_cli.soul.compaction import (
        CompactMode,
        CompactionOptions,
        SimpleCompaction,
    )

    texts = [
        ("compact.md", prompts.COMPACT),
        ("compact_cascade.md", prompts.COMPACT_CASCADE),
    ]
    compactor = SimpleCompaction(decision_section_enabled=True)
    for mode in CompactMode:
        text, _depth = compactor._build_prompt_text(
            [],
            CompactionOptions(mode=mode, max_summary_tokens=1000),
            "custom instruction",
        )
        texts.append((f"compact_prompt:{mode.value}", text))
    return texts


def _tool_schema_texts() -> list[tuple[str, str]]:
    import importlib

    from kimi_cli.tools import resolve_tool_class

    data = orjson.loads(_WORKER_MANIFEST.read_bytes())
    entries = data["agent"]["tools"]
    texts: list[tuple[str, str]] = []
    for entry in entries:
        module_name, _, attr = entry.partition(":")
        module = importlib.import_module(module_name)
        tool_cls = resolve_tool_class(module, attr)
        assert tool_cls is not None, f"{entry} did not resolve"
        description = getattr(tool_cls, "description", "")
        if isinstance(description, str) and description:
            texts.append((f"tool:{entry}:description", description))
        params = getattr(tool_cls, "params", None)
        if isinstance(params, type) and hasattr(params, "model_json_schema"):
            schema = params.model_json_schema()
            texts.append((
                f"tool:{entry}:schema",
                orjson.dumps(schema).decode("utf-8"),
            ))
    for doc in sorted(_TOOL_DOCS_DIR.rglob("*.md")):
        texts.append((f"tool-doc:{doc.relative_to(_TOOL_DOCS_DIR)}",
                      doc.read_text(encoding="utf-8")))
    return texts


def _assert_no_risky_words(texts: list[tuple[str, str]]) -> None:
    problems: list[str] = []
    for label, text in texts:
        for match in _RISKY_RE.finditer(text):
            start = max(0, match.start() - 60)
            end = min(len(text), match.end() + 60)
            context = text[start:end].replace("\n", " ")
            problems.append(f"{label}: [{match.group(0)}] ...{context}...")
    assert not problems, "Risky wording found in model-facing text:\n" + "\n".join(
        problems
    )


def test_system_prompts_have_no_risky_vocabulary(tmp_path: Path) -> None:
    _assert_no_risky_words(_system_prompt_texts(tmp_path))


def test_compaction_prompts_have_no_risky_vocabulary() -> None:
    _assert_no_risky_words(_compaction_prompt_texts())


def test_worker_tool_schemas_and_docs_have_no_risky_vocabulary() -> None:
    _assert_no_risky_words(_tool_schema_texts())


def test_worker_manifest_job_output_schema_uses_stop_action() -> None:
    from kimi_cli.tools.background import TaskOutputParams

    props = TaskOutputParams.model_json_schema()["properties"]
    enum = props["action"]["enum"]
    assert enum == ["get", "list", "stop"]
    # Legacy tool-call histories with action='kill' still normalize cleanly.
    assert TaskOutputParams(action="kill").action == "stop"
    assert TaskOutputParams(kill=True).action == "stop"


def test_grep_schema_uses_deduplicate_output_not_legacy_alias() -> None:
    from kimi_cli.tools.file.grep_local import Params

    props = Params.model_json_schema()["properties"]
    # PR-B: deduplicate_output is a hidden compat field; wire keys use clean names.
    assert "deduplicate_output" not in props
    assert "token_kill" not in props
    assert "ignore_case" in props and "context" in props
    assert "-i" not in props and "-C" not in props
    assert "pattern" in props
    # Legacy aliases and hidden flags still validate cleanly.
    assert Params(pattern="x", token_kill=False).deduplicate_output is False
    legacy = Params.model_validate(
        {"pattern": "x", "glob": "*.py", "-C": 2, "-i": True, "-n": False}
    )
    assert legacy.include == "*.py" and legacy.context == 2 and legacy.ignore_case is True


def test_shell_block_and_exit_text_is_neutralized() -> None:
    from kimi_cli.tools.file.bash.safety import (
        neutralize_tool_text,
        safe_block_description,
    )

    assert safe_block_description("Fork bomb pattern detected") == (
        "Process-spawning loop pattern detected"
    )
    assert safe_block_description(
        "`kill` targeting PID 1 (or `$PPID`) is blocked"
    ) == "PID-1 signal targeting (or `$PPID`) is blocked"
    assert safe_block_description("Recursive delete of protected root/home (`/`)") == (
        "Recursive delete of protected root/home (`/`)"
    )
    assert neutralize_tool_text(
        "Exit 143 = 128+15: the process was killed by SIGTERM; it did not return this code itself."
    ) == (
        "Exit 143 = 128+15: the process was stopped by SIGTERM; it did not return this code itself."
    )
    assert neutralize_tool_text(
        "Git Bash reports a shell terminated by SIGTERM this way; the shell was killed rather than exiting with this code."
    ) == (
        "Git Bash reports a shell stopped by SIGTERM this way; the shell was stopped rather than exiting with this code."
    )
    assert neutralize_tool_text(None) is None
    for text in (
        safe_block_description("Fork bomb pattern detected"),
        safe_block_description("`kill` targeting PID 1 (or `$PPID`) is blocked"),
    ):
        assert _RISKY_RE.search(text) is None, text


def test_runtime_messages_are_neutralized() -> None:
    import os

    from kimi_cli.tools.file.bash.safety import self_kill_hint
    from kimi_cli.utils.sensitive import sensitive_file_warning

    hint = self_kill_hint(f"kill {os.getpid()}")
    assert hint is not None
    assert _RISKY_RE.search(hint) is None, hint
    warning = sensitive_file_warning([".env"])
    assert "protected file(s)" in warning
    assert _RISKY_RE.search(warning) is None, warning