from __future__ import annotations

import contextlib
import json
import os
import queue
import re
import shlex
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

TRACE_ENV = "KIMI_TEST_TRACE"
WIRE_COMMAND_ENV = "KIMI_E2E_WIRE_CMD"
DEFAULT_TIMEOUT = 5.0
_PATH_REPLACEMENTS: dict[str, str] = {}
_RTK_TMP_RE = re.compile(r"\.kimix_cache[/\\]tmp_\d+")
# Shell tool metadata embeds the wall-clock run time; scrub the float so
# snapshots stay deterministic across runs.
_SESSION_META_ELAPSED_RE = re.compile(r"^(elapsed_seconds: )\d+(?:\.\d+)$", re.MULTILINE)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _print_trace(label: str, text: str) -> None:
    if os.getenv(TRACE_ENV) == "1":
        print("-----")
        print(f"{label}: {text}")


def make_home_dir(tmp_path: Path) -> Path:
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    register_path_replacements(tmp_path=tmp_path, home_dir=home_dir)
    return home_dir


def make_work_dir(tmp_path: Path) -> Path:
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    register_path_replacements(tmp_path=tmp_path, work_dir=work_dir)
    return work_dir


def make_env(home_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["HOME"] = str(home_dir)
    env["USERPROFILE"] = str(home_dir)
    env["KIMI_SHARE_DIR"] = str(share_dir(home_dir))
    return env


def share_dir(home_dir: Path) -> Path:
    return home_dir / ".kimi"


def register_path_replacements(
    *,
    tmp_path: Path | None = None,
    home_dir: Path | None = None,
    work_dir: Path | None = None,
) -> None:
    _add_replacement(tmp_path, "<tmp>")
    _add_replacement(home_dir, "<home_dir>")
    _add_replacement(work_dir, "<work_dir>")


def _add_replacement(path: Path | None, token: str) -> None:
    if path is None:
        return
    _PATH_REPLACEMENTS[str(path)] = token
    resolved = path.resolve()
    _PATH_REPLACEMENTS[str(resolved)] = token


def write_scripts_file(tmp_path: Path, scripts: list[str], name: str = "scripts.json") -> Path:
    scripts_path = tmp_path / name
    scripts_path.write_text(json.dumps(scripts), encoding="utf-8")
    return scripts_path


def write_scripted_config(
    tmp_path: Path,
    scripts: list[str],
    *,
    model_name: str = "scripted",
    provider_name: str = "scripted_provider",
    capabilities: list[str] | None = None,
    loop_control: dict[str, Any] | None = None,
) -> Path:
    scripts_path = write_scripts_file(tmp_path, scripts)
    model_config: dict[str, Any] = {
        "model": model_name,
        "max_context_size": 100000,
    }
    if capabilities:
        model_config["capabilities"] = capabilities

    config_data: dict[str, Any] = {
        "model": model_config,
        "provider": {
            "type": "_scripted_echo",
            "base_url": "",
            "api_key": "",
            "env": {"KIMI_SCRIPTED_ECHO_SCRIPTS": str(scripts_path)},
        },
    }
    # Scripted echoes cannot react to the verification gate's nudges
    # (unfinished todos / edit-without-verify), which would force extra LLM
    # steps and exhaust the script.  Disable the gate for wire e2e tests by
    # default; callers may override via loop_control.
    merged_loop_control: dict[str, Any] = {"verification_gate_enabled": False}
    if loop_control:
        merged_loop_control.update(loop_control)
    config_data["loop_control"] = merged_loop_control
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config_data), encoding="utf-8")
    return config_path


def shell_tool_name() -> str:
    """Shell tool name the spawned CLI enables on this machine.

    Both shell tools are now gated on real executables rather than on the
    platform: ``bash`` when a bash is found, ``pwsh`` when a PowerShell
    executable exists.  Prefer ``pwsh`` only when Bash is unavailable, which
    keeps the wire tests on the same shell the CLI would pick by default.
    """
    from kimi_cli.tools.file.bash import bash_tool as _bt
    from kimi_cli.tools.file.bash import pwsh_tool as _pt

    return "pwsh" if _bt.find_bash() is None and _pt.find_pwsh() is not None else "bash"


def write_shell_agent_file(tmp_path: Path) -> Path:
    """Agent file with the default agent's tools plus the platform shell tool.

    The default agent intentionally ships without a shell tool, while several
    wire e2e tests exercise shell approvals/display.  ``extend`` replaces the
    tools list, so materialize default tools + shell explicitly.
    """
    import yaml
    from kimi_cli.agentspec import DEFAULT_AGENT_FILE

    spec = yaml.safe_load(DEFAULT_AGENT_FILE.read_text(encoding="utf-8"))
    tools = list(spec["agent"]["tools"])
    shell = shell_tool_name()
    tools.append(f"kimi_cli.tools.file.bash:{shell}")
    agent_path = tmp_path / "agent_with_shell.yaml"
    agent_path.write_text(
        yaml.safe_dump({"version": 1, "agent": {"extend": "default", "tools": tools}}),
        encoding="utf-8",
    )
    return agent_path


def write_second_class_agent_file(
    tmp_path: Path,
    *,
    second_class_tools: list[str],
    first_class_tools: tuple[str, ...] = ("kimi_cli.tools.file:read",),
) -> Path:
    """Agent file: the given first-class tools + the given second-class tool entries.

    ``extend: default`` replaces the tools list, so this materializes exactly the
    requested set — the cheap way to test second-class withholding without the
    whole worker manifest.
    """
    import yaml

    tools = list(first_class_tools) + list(second_class_tools)
    agent_path = tmp_path / "agent_second_class.yaml"
    agent_path.write_text(
        yaml.safe_dump({"version": 1, "agent": {"extend": "default", "tools": tools}}),
        encoding="utf-8",
    )
    return agent_path


def build_shell_tool_call(tool_call_id: str, command: str) -> str:
    payload = {
        "id": tool_call_id,
        "name": shell_tool_name(),
        "arguments": json.dumps({"command": command}),
    }
    return f"tool_call: {json.dumps(payload)}"


def build_todo_call(tool_call_id: str, todos: list[dict[str, str]]) -> str:
    payload = {
        "id": tool_call_id,
        "name": "TodoList",
        "arguments": json.dumps({"todos": todos}),
    }
    return f"tool_call: {json.dumps(payload)}"


def build_ask_user_tool_call(tool_call_id: str, questions: list[dict[str, Any]]) -> str:
    """Build a scripted tool call line for the AskUserQuestion tool."""
    payload = {
        "id": tool_call_id,
        "name": "AskUserQuestion",
        "arguments": json.dumps({"questions": questions}),
    }
    return f"tool_call: {json.dumps(payload)}"


def build_question_response(request_msg: dict[str, Any], answers: dict[str, str]) -> dict[str, Any]:
    """Build a QuestionResponse JSON-RPC response (mirrors build_approval_response)."""
    request_id = request_msg.get("id")
    payload = request_msg.get("params", {}).get("payload", {})
    question_id = payload.get("id")
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "result": {"request_id": question_id, "answers": answers},
    }


class LineReader:
    def __init__(self, stream: IO[str]) -> None:
        # Use a background reader so Windows pipes don't rely on select().
        self._stream = stream
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            for line in self._stream:
                self._queue.put(line)
        except Exception:
            self._queue.put(None)
            return
        self._queue.put(None)

    def read_line(self, timeout: float) -> str | None:
        return self._queue.get(timeout=timeout)

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._stream.close()
        self._thread.join(timeout=0.5)


@dataclass
class WireProcess:
    process: subprocess.Popen[str]
    reader: LineReader

    def send_json(self, payload: dict[str, Any]) -> None:
        assert self.process.stdin is not None
        line = json.dumps(payload)
        _print_trace("STDIN", line)
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()

    def send_raw(self, line: str) -> None:
        assert self.process.stdin is not None
        _print_trace("STDIN", line)
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()

    def read_json(self, timeout: float = DEFAULT_TIMEOUT) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Timed out waiting for wire output")
            try:
                line = self.reader.read_line(timeout=remaining)
            except queue.Empty:
                continue
            if line is None:
                raise EOFError("Wire process closed output stream")
            line = line.strip()
            if not line:
                continue
            _print_trace("STDOUT", line)
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(msg, dict):
                return msg

    def close(self) -> None:
        if self.process.stdin is not None:
            with contextlib.suppress(Exception):
                self.process.stdin.close()
        self.reader.close()
        if self.process.stdout is not None:
            with contextlib.suppress(Exception):
                self.process.stdout.close()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


def start_wire(
    *,
    config_path: Path | None,
    config_text: str | None,
    work_dir: Path,
    home_dir: Path,
    extra_args: list[str] | None = None,
    yolo: bool = False,
    mcp_config_path: Path | None = None,
    skills_dirs: list[Path] | None = None,
    agent_file: Path | None = None,
) -> WireProcess:
    cmd = _wire_base_command()
    if yolo:
        cmd.append("--yolo")
    if config_path is not None:
        cmd.extend(["--config-file", str(config_path)])
    if config_text is not None:
        cmd.extend(["--config", config_text])
    if mcp_config_path is not None:
        cmd.extend(["--mcp-config-file", str(mcp_config_path)])
    for sd in skills_dirs or []:
        cmd.extend(["--skills-dir", str(sd)])
    if agent_file is not None:
        cmd.extend(["--agent-file", str(agent_file)])
    if extra_args:
        cmd.extend(extra_args)
    cmd.extend(["--work-dir", str(work_dir)])

    process = subprocess.Popen(
        cmd,
        cwd=repo_root(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=make_env(home_dir),
    )
    assert process.stdout is not None
    reader = LineReader(process.stdout)
    return WireProcess(process=process, reader=reader)


def send_initialize(
    wire: WireProcess,
    *,
    external_tools: list[dict[str, Any]] | None = None,
    capabilities: dict[str, Any] | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {"protocol_version": "1.1"}
    if external_tools:
        params["external_tools"] = external_tools
    if capabilities is not None:
        params["capabilities"] = capabilities
    wire.send_json({"jsonrpc": "2.0", "id": "init", "method": "initialize", "params": params})
    return read_response(wire, "init")


def read_response(wire: WireProcess, response_id: str) -> dict[str, Any]:
    while True:
        msg = wire.read_json()
        if msg.get("id") == response_id:
            return msg


def collect_until_response(
    wire: WireProcess,
    response_id: str,
    *,
    request_handler: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    messages: list[dict[str, Any]] = []
    while True:
        msg = wire.read_json()
        if msg.get("method") in {"event", "request"}:
            messages.append(msg)
        if msg.get("method") == "request" and request_handler is not None:
            wire.send_json(request_handler(msg))
        if msg.get("id") == response_id:
            return msg, messages


def collect_until_request(
    wire: WireProcess,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    messages: list[dict[str, Any]] = []
    while True:
        msg = wire.read_json()
        if msg.get("method") in {"event", "request"}:
            messages.append(msg)
        if msg.get("method") == "request":
            return msg, messages


def build_approval_response(request_msg: dict[str, Any], response: str) -> dict[str, Any]:
    request_id = request_msg.get("id")
    payload = request_msg.get("params", {}).get("payload", {})
    approval_id = payload.get("id")
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "result": {"request_id": approval_id, "response": response},
    }


def build_tool_result_response(
    request_msg: dict[str, Any],
    *,
    output: str,
    is_error: bool = False,
) -> dict[str, Any]:
    payload = request_msg.get("params", {}).get("payload", {})
    tool_call_id = payload.get("id")
    return {
        "jsonrpc": "2.0",
        "id": request_msg.get("id"),
        "result": {
            "tool_call_id": tool_call_id,
            "return_value": {
                "is_error": is_error,
                "output": output,
                "message": "ok" if not is_error else "error",
                "display": [],
            },
        },
    }


def normalize_value(value: Any, *, replacements: Mapping[str, str] | None = None) -> Any:
    active_replacements = _PATH_REPLACEMENTS if replacements is None else replacements
    if isinstance(value, dict):
        normalized = {
            k: normalize_value(v, replacements=active_replacements) for k, v in value.items()
        }
        normalized = _normalize_shell_display(normalized)
        normalized = _normalize_error_data(normalized)
        normalized = _normalize_tool_result_extras(normalized)
        return normalized
    if isinstance(value, list):
        return [normalize_value(v, replacements=active_replacements) for v in value]
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, str):
        value = _replace_paths(value, active_replacements)
        value = _normalize_line_endings(value)
        value = _normalize_path_separators(value, active_replacements)
        value = _normalize_rtk_tmp_paths(value)
        value = _normalize_session_metadata_elapsed(value)
        value = _normalize_echo_error_message(value)
        try:
            uuid.UUID(value)
        except (ValueError, AttributeError, TypeError):
            return value
        return "<uuid>"
    return value


def _normalize_shell_display(value: dict[str, Any]) -> dict[str, Any]:
    if value.get("type") != "shell":
        return value
    language = value.get("language")
    if isinstance(language, str) and language.lower() in {"powershell", "pwsh"}:
        value["language"] = "bash"
    return value


def _normalize_error_data(value: dict[str, Any]) -> dict[str, Any]:
    error = value.get("error")
    if isinstance(error, dict) and "data" not in error:
        error["data"] = None
    if "code" in value and "message" in value and "data" not in value:
        value["data"] = None
    return value


def _normalize_tool_result_extras(value: dict[str, Any]) -> dict[str, Any]:
    return_value = value.get("return_value")
    if isinstance(return_value, dict) and "extras" not in return_value:
        return_value["extras"] = None
    return value


def _normalize_line_endings(value: str) -> str:
    return value.replace("\r\n", "\n").replace("\r", "\n")


def _normalize_path_separators(value: str, replacements: Mapping[str, str]) -> str:
    if not replacements:
        return value
    tokens = set(replacements.values())
    if not tokens:
        return value
    if any(token in value for token in tokens):
        return value.replace("\\", "/")
    return value


def _replace_paths(value: str, replacements: Mapping[str, str]) -> str:
    if not replacements:
        return value
    for old, new in sorted(replacements.items(), key=lambda item: len(item[0]), reverse=True):
        if old and old in value:
            value = value.replace(old, new)
    if "\\" in value or "/" in value:
        # Retry with separator-normalized forms: some payloads render paths
        # with forward slashes while the registered keys use native separators.
        normalized = value.replace("\\", "/")
        for old, new in sorted(replacements.items(), key=lambda item: len(item[0]), reverse=True):
            old_norm = old.replace("\\", "/")
            if old_norm and old_norm in normalized:
                normalized = normalized.replace(old_norm, new)
        value = normalized
    return value


def _normalize_rtk_tmp_paths(value: str) -> str:
    """Replace per-process rtk cache dirs (``.kimix_cache/tmp_<pid>``) with a stable token.

    Shell tool results embed the rtk output-export path, which contains the
    spawned CLI's PID and therefore differs on every test run.
    """
    return _RTK_TMP_RE.sub("<rtk_tmp>", value)


def _normalize_session_metadata_elapsed(value: str) -> str:
    """Replace the volatile ``elapsed_seconds`` float in shell metadata blocks.

    The shell tool's session metadata block reports the wall-clock duration of
    the command, which differs on every run (e.g. ``0.11`` vs ``0.12``).
    Normalize it to ``null`` so snapshots stay deterministic; the value itself
    is covered by kimix-side unit tests.
    """
    return _SESSION_META_ELAPSED_RE.sub(r"\1null", value)


def _normalize_echo_error_message(value: str) -> str:
    if not value.startswith("Invalid echo DSL at line") and not value.startswith(
        "Unknown echo DSL kind"
    ):
        return value
    if ": " not in value:
        return value
    prefix, raw = value.rsplit(": ", 1)
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in {"'", '"'}:
        raw = raw[1:-1]
    return f"{prefix}: '{raw}'"


_VOLATILE_TIMING_FIELDS = ("stream_seconds", "tokens_per_second", "time_to_first_token")


def _scrub_volatile_payload(event_type: Any, payload: Any) -> Any:
    """Replace run-volatile payload fields with stable placeholders.

    ``LLMRequest`` carries the full ``system_prompt`` text and its hash; both
    embed the current date/time (minute precision) and so differ on every
    test run.  Their content is covered by dedicated unit tests
    (e.g. ``test_system_prompt_stability.py``), so scrub them here.

    ``StatusUpdate`` carries per-turn timing floats (``stream_seconds``,
    ``tokens_per_second``, ``time_to_first_token``) that vary every run;
    replace numeric values with ``"<FLOAT>"`` while preserving ``None``.

    The in-flight ``StatusUpdate.mcp_status`` (``loading=True``) is racy: the
    first wire frame may be captured either before or after MCP discovery
    completes, so its tool counts and per-server tool lists / status differ
    run to run.  Normalize those to stable placeholders; the settled
    ``loading=False`` status is left intact for the assertion to cover.
    """
    if event_type == "StatusUpdate" and isinstance(payload, dict):
        scrubbed = dict(payload)
        for field in _VOLATILE_TIMING_FIELDS:
            value = scrubbed.get(field)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                scrubbed[field] = "<FLOAT>"
        mcp_status = scrubbed.get("mcp_status")
        if isinstance(mcp_status, dict) and mcp_status.get("loading") is True:
            status = dict(mcp_status)
            status["tools"] = "<N>"
            servers = []
            for server in status.get("servers", []):
                if isinstance(server, dict):
                    s = dict(server)
                    s["tools"] = ["<TOOL>"]
                    s["status"] = "<STATUS>"
                    servers.append(s)
            status["servers"] = servers
            scrubbed["mcp_status"] = status
        return scrubbed
    if event_type != "LLMRequest" or not isinstance(payload, dict):
        return payload
    scrubbed = dict(payload)
    if "system_prompt" in scrubbed:
        scrubbed["system_prompt"] = "<SYSTEM_PROMPT>"
    if "system_prompt_hash" in scrubbed:
        scrubbed["system_prompt_hash"] = "<SYSTEM_PROMPT_HASH>"
    return scrubbed


def summarize_messages(
    messages: list[dict[str, Any]], *, replacements: Mapping[str, str] | None = None
) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for msg in messages:
        method = msg.get("method")
        if method not in {"event", "request"}:
            continue
        params = msg.get("params", {})
        entry = {
            "method": method,
            "type": params.get("type"),
            "payload": _scrub_volatile_payload(
                params.get("type"),
                normalize_value(params.get("payload"), replacements=replacements),
            ),
        }
        summary.append(entry)
    return _normalize_message_order(summary)


def _normalize_server_version(value: Any) -> Any:
    """Normalize the server version in initialize response to '<VERSION>'."""
    if isinstance(value, dict):
        value = {k: _normalize_server_version(v) for k, v in value.items()}
        if value.get("name") == "Kimi Code CLI" and "version" in value:
            value = {**value, "version": "<VERSION>"}
    elif isinstance(value, list):
        value = [_normalize_server_version(v) for v in value]
    return value


def normalize_response(
    msg: dict[str, Any], *, replacements: Mapping[str, str] | None = None
) -> dict[str, Any]:
    if "result" in msg:
        result = normalize_value(msg["result"], replacements=replacements)
        result = _normalize_server_version(result)
        return {"result": result}
    if "error" in msg:
        normalized = {"error": normalize_value(msg["error"], replacements=replacements)}
        return _normalize_server_version(normalized)
    return _normalize_server_version(normalize_value(msg, replacements=replacements))


def base_command() -> list[str]:
    override = os.getenv(WIRE_COMMAND_ENV)
    if override is not None:
        override = override.strip()
    parts = shlex.split(override, posix=os.name != "nt") if override else ["uv", "run", "kimi"]
    return [part for part in parts if part != "--wire"]


def _wire_base_command() -> list[str]:
    # Wire stdio is the default (and only) UI mode since commit 3dae608; the
    # standalone ``--wire`` CLI flag no longer exists. base_command() already
    # strips a legacy ``--wire`` from the WIRE_COMMAND env override.
    return base_command()


def _normalize_message_order(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = list(messages)
    step_boundaries = {"StepBegin", "TurnBegin", "CompactionBegin"}
    idx = 0
    while idx < len(normalized):
        if normalized[idx].get("type") != "StepBegin":
            idx += 1
            continue
        start = idx
        end = start + 1
        while end < len(normalized):
            msg_type = normalized[end].get("type")
            if msg_type in step_boundaries:
                break
            end += 1
        block = normalized[start:end]
        normalized[start:end] = _normalize_step_block(block)
        idx = end
    return normalized


def _normalize_step_block(block: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not block or block[0].get("type") != "StepBegin":
        return block
    head = block[:1]
    tail = block[1:]
    if not tail:
        return block
    stream_events: list[dict[str, Any]] = []
    status_updates: list[dict[str, Any]] = []
    requests: list[dict[str, Any]] = []
    approvals: list[dict[str, Any]] = []
    tool_results: list[dict[str, Any]] = []
    other: list[dict[str, Any]] = []
    tool_call_order: list[str] = []
    for msg in tail:
        msg_type = msg.get("type")
        method = msg.get("method")
        if msg_type == "ToolCall":
            payload = msg.get("payload")
            tool_call_id = payload.get("id") if isinstance(payload, dict) else None
            if isinstance(tool_call_id, str) and tool_call_id not in tool_call_order:
                tool_call_order.append(tool_call_id)
        if msg_type in {"ContentPart", "ToolCall", "ToolCallPart"}:
            stream_events.append(msg)
        elif msg_type == "StatusUpdate":
            status_updates.append(msg)
        elif method == "request":
            requests.append(msg)
        elif msg_type == "ApprovalResponse":
            approvals.append(msg)
        elif msg_type == "ToolResult":
            tool_results.append(msg)
        else:
            other.append(msg)
    tool_results = _order_tool_results(tool_results, tool_call_order)
    return head + stream_events + status_updates + requests + approvals + tool_results + other


def _order_tool_results(
    tool_results: list[dict[str, Any]], tool_call_order: list[str]
) -> list[dict[str, Any]]:
    if not tool_call_order:
        return tool_results
    by_id: dict[str, list[dict[str, Any]]] = {}
    unknown: list[dict[str, Any]] = []
    for msg in tool_results:
        payload = msg.get("payload")
        tool_call_id = payload.get("tool_call_id") if isinstance(payload, dict) else None
        if isinstance(tool_call_id, str) and tool_call_id in tool_call_order:
            by_id.setdefault(tool_call_id, []).append(msg)
        else:
            unknown.append(msg)
    ordered: list[dict[str, Any]] = []
    for tool_call_id in tool_call_order:
        ordered.extend(by_id.get(tool_call_id, []))
    ordered.extend(unknown)
    return ordered
