"""Second-class (deferred) builtin tools over the wire, with the **mock** provider.

Uses ``_scripted_echo`` (``write_scripted_config``) — never a live provider.

What this pins end to end:

* a ``first_class = False`` tool never reaches the initial ``LLMToolsSnapshot``,
  and ``tool_search`` appears *only* because such a tool is loaded;
* the discovery channel is the ``tool_search`` **schema description** (it names the
  withheld tool), not a prompt unit — so a host that never renders
  ``<deferred-tools-catalog>`` still learns the tool exists;
* a direct call before ``tool_search`` is rejected with the hint and executes
  nothing;
* after ``tool_search`` the tool is callable and reports ``activated``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from tests_e2e import wire_helpers
from tests_e2e.wire_helpers import (
    collect_until_response,
    make_home_dir,
    make_work_dir,
    send_initialize,
    start_wire,
    write_scripted_config,
    write_second_class_agent_file,
)

_SESSION_ID = "second-class-session"

_LIST_AGENTS = "kimi_cli.tools.subagent:list_agents"


@pytest.fixture(autouse=True)
def _preload_numpy_in_wire_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """Spawn the CLI with numpy preloaded.

    ``tool_search`` builds its index through ``kimix.retrieval``, which imports
    numpy lazily.  CPython 3.15 on Windows deadlocks when the *first* numpy import
    runs in the main thread while the wire's stdin feeder thread is blocked on a
    read (reproducible outside this repo: ``threading.Thread(target=os.read,
    args=(0, 1)); import numpy``), which would wedge the very first
    ``tool_search`` call.  Preloading it keeps these tests deterministic; it does
    not change what the wire tests assert.
    """
    bootstrap = (
        "import numpy\n"  # preload before the wire's stdin feeder starts
        "from kimi_cli.__main__ import main\n"
        "main()\n"
    )

    def _command() -> list[str]:
        return [sys.executable, "-c", bootstrap]

    monkeypatch.setattr(wire_helpers, "base_command", _command)
    monkeypatch.setattr(wire_helpers, "_wire_base_command", _command)


def _wire_file(work_dir: Path, session_id: str = _SESSION_ID) -> Path:
    # Mirrors WorkDirMeta.sessions_dir (<work dir>/.kimix_cache).
    return work_dir / ".kimix_cache" / session_id / "wire.jsonl"


def _read_events(wire_file: Path) -> list[dict[str, Any]]:
    """Read the persisted wire log as ``[{"type": ..., "payload": {...}}]``.

    ``wire.jsonl`` stores ``{"timestamp": ..., "message": {"type": ..., "payload":
    ...}}`` records; the metadata header line is skipped.
    """
    events: list[dict[str, Any]] = []
    for line in wire_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        message = record.get("message")
        if not isinstance(message, dict) or "type" not in message:
            continue
        events.append(message)
    return events


def _tools_snapshot(events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Return ``{tool name: tool schema}`` of the first ``LLMToolsSnapshot``."""
    for event in events:
        if event.get("type") != "LLMToolsSnapshot":
            continue
        schemas = event.get("payload", {}).get("tools", [])
        return {schema["name"]: schema for schema in schemas}
    raise AssertionError("no LLMToolsSnapshot was recorded")


def _event_payloads(events: list[dict[str, Any]], event_type: str) -> list[dict[str, Any]]:
    return [
        event.get("payload", {}) for event in events if event.get("type") == event_type
    ]


def _brief(return_value: dict[str, Any]) -> str:
    """The ``brief`` of a wire tool result travels as a ``brief`` display block."""
    for block in return_value.get("display") or []:
        if isinstance(block, dict) and block.get("type") == "brief":
            return str(block.get("text") or "")
    return ""


def _prompt_and_close(wire, prompt_id: str = "prompt-1") -> None:
    wire.send_json(
        {
            "jsonrpc": "2.0",
            "id": prompt_id,
            "method": "prompt",
            "params": {"user_input": "hi"},
        }
    )
    collect_until_response(wire, prompt_id)


def _run_session(
    tmp_path: Path,
    *,
    scripts: list[str],
    agent_file: Path,
    session_id: str = _SESSION_ID,
) -> list[dict[str, Any]]:
    config_path = write_scripted_config(tmp_path, scripts)
    work_dir = make_work_dir(tmp_path)
    home_dir = make_home_dir(tmp_path)
    wire = start_wire(
        config_path=config_path,
        config_text=None,
        work_dir=work_dir,
        home_dir=home_dir,
        extra_args=["--session", session_id],
        agent_file=agent_file,
        yolo=True,
    )
    try:
        send_initialize(wire)
        _prompt_and_close(wire)
    finally:
        wire.close()
    return _read_events(_wire_file(work_dir, session_id))


def test_second_class_schemas_are_not_sent_initially(tmp_path) -> None:
    from kimi_cli.tools.subagent import AgentList

    agent_file = write_second_class_agent_file(
        tmp_path, second_class_tools=[_LIST_AGENTS]
    )
    events = _run_session(tmp_path, scripts=["text: hi"], agent_file=agent_file)

    tools = _tools_snapshot(events)
    assert "read" in tools
    assert "tool_search" in tools
    assert "list_agents" not in tools
    # The discovery channel is the schema, not the prompt: the description names
    # the withheld tool even if a host renders no catalog block.
    assert "list_agents" in tools["tool_search"]["description"]
    assert "before `tool_search` is rejected" in tools["tool_search"]["description"]

    # ... and its *description* never reaches any model-facing wire payload: not
    # in the tool table, not in a system prompt, not in an LLM request record.
    marker = AgentList.description[:60]
    assert marker.strip()
    assert marker not in json.dumps(tools)
    requests = _event_payloads(events, "LLMRequest")
    for payload in requests:
        assert marker not in json.dumps(payload.get("system_prompt") or "")
        assert marker not in json.dumps(payload)

    # The brief summary is the exception: it reaches the model at session start
    # (in `<deferred-tools-catalog>`) so the model knows the tool exists.
    brief = AgentList.brief_description
    assert brief
    assert any(
        brief in json.dumps(payload.get("system_prompt") or "")
        for payload in requests
    ), "second-class brief description never reached the LLM request"


def test_direct_second_class_call_is_rejected_with_tool_search_hint(tmp_path) -> None:
    agent_file = write_second_class_agent_file(
        tmp_path, second_class_tools=[_LIST_AGENTS]
    )
    tool_call = json.dumps(
        {
            "id": "tc-1",
            "name": "list_agents",
            "arguments": json.dumps({}),
        }
    )
    events = _run_session(
        tmp_path,
        scripts=["\n".join(["text: call it", f"tool_call: {tool_call}"]), "text: done"],
        agent_file=agent_file,
    )

    results = _event_payloads(events, "ToolResult")
    assert len(results) == 1, results
    returned = results[0]["return_value"]
    assert returned["is_error"] is True
    assert _brief(returned) == "Call tool_search first"
    assert "tool_search" in returned["message"]
    assert returned["output"] == ""


def test_second_class_tool_is_callable_after_tool_search(tmp_path) -> None:
    agent_file = write_second_class_agent_file(
        tmp_path, second_class_tools=[_LIST_AGENTS]
    )
    search_call = json.dumps(
        {
            "id": "tc-1",
            "name": "tool_search",
            "arguments": json.dumps({"exact_name": "list_agents"}),
        }
    )
    list_call = json.dumps(
        {
            "id": "tc-2",
            "name": "list_agents",
            "arguments": json.dumps({}),
        }
    )
    events = _run_session(
        tmp_path,
        scripts=[
            "\n".join(["text: search first", f"tool_call: {search_call}"]),
            "\n".join(["text: now call it", f"tool_call: {list_call}"]),
            "text: done",
        ],
        agent_file=agent_file,
    )

    results = {result["tool_call_id"]: result["return_value"] for result in _event_payloads(events, "ToolResult")}
    assert set(results) == {"tc-1", "tc-2"}

    search_result = results["tc-1"]
    assert search_result["is_error"] is False
    payload = json.loads(search_result["output"])
    assert payload["activated"] == ["list_agents"]
    assert payload["tools"][0]["tier"] == "second_class"

    list_result = results["tc-2"]
    assert list_result["is_error"] is False
    assert list_result["output"] == "[]"


def test_no_second_class_tool_means_no_tool_search(tmp_path) -> None:
    agent_file = write_second_class_agent_file(tmp_path, second_class_tools=[])
    events = _run_session(tmp_path, scripts=["text: hi"], agent_file=agent_file)

    tools = _tools_snapshot(events)
    assert "read" in tools
    assert "tool_search" not in tools
    assert "mcp_invoke" not in tools


def test_single_second_class_agent_is_not_stranded(tmp_path) -> None:
    """An agent whose *only* tool is second class still learns it exists."""
    agent_file = write_second_class_agent_file(
        tmp_path,
        second_class_tools=[_LIST_AGENTS],
        first_class_tools=(),
    )
    events = _run_session(tmp_path, scripts=["text: hi"], agent_file=agent_file)

    tools = _tools_snapshot(events)
    assert set(tools) == {"tool_search"}
    assert "list_agents" in tools["tool_search"]["description"]
