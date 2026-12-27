from __future__ import annotations

import hashlib
import json
import sys
import textwrap
from pathlib import Path

from inline_snapshot import snapshot

from tests_e2e.wire_helpers import (
    build_approval_response,
    collect_until_response,
    make_home_dir,
    make_work_dir,
    send_initialize,
    share_dir,
    start_wire,
    summarize_messages,
    write_scripted_config,
)


def _session_dir(home_dir: Path, work_dir: Path, session_id: str) -> Path:
    digest = hashlib.md5(str(work_dir).encode("utf-8")).hexdigest()
    return share_dir(home_dir) / "sessions" / digest / session_id


def _read_user_texts(context_file: Path) -> list[str]:
    texts: list[str] = []
    for line in context_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if payload.get("role") != "user":
            continue
        content = payload.get("content", "")
        if isinstance(content, str):
            texts.append(content)
            continue
        if isinstance(content, list):
            text = "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
            texts.append(text)
    return texts


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def test_mcp_tool_call(tmp_path) -> None:
    server_path = tmp_path / "mcp_server.py"
    server_path.write_text(
        textwrap.dedent(
            """
            from fastmcp.server import FastMCP

            server = FastMCP("test-mcp")

            @server.tool
            def ping(text: str) -> str:
                return f"pong:{text}"

            if __name__ == "__main__":
                server.run(transport="stdio", show_banner=False)
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    mcp_config = {
        "mcpServers": {
            "test": {
                "command": sys.executable,
                "args": [str(server_path)],
            }
        }
    }
    mcp_config_path = tmp_path / "mcp.json"
    mcp_config_path.write_text(json.dumps(mcp_config), encoding="utf-8")

    tool_args = json.dumps({"text": "hi"})
    tool_call = json.dumps({"id": "tc-1", "name": "ping", "arguments": tool_args})
    scripts = [
        "\n".join(
            [
                "text: call mcp",
                f"tool_call: {tool_call}",
            ]
        ),
        "text: done",
    ]
    config_path = write_scripted_config(tmp_path, scripts)
    work_dir = make_work_dir(tmp_path)
    home_dir = make_home_dir(tmp_path)

    wire = start_wire(
        config_path=config_path,
        config_text=None,
        work_dir=work_dir,
        home_dir=home_dir,
        mcp_config_path=mcp_config_path,
        yolo=False,
    )
    try:
        send_initialize(wire)
        wire.send_json(
            {
                "jsonrpc": "2.0",
                "id": "prompt-1",
                "method": "prompt",
                "params": {"user_input": "call mcp"},
            }
        )
        resp, messages = collect_until_response(
            wire,
            "prompt-1",
            request_handler=lambda msg: build_approval_response(msg, "approve"),
        )
        assert resp.get("result", {}).get("status") == "finished"
        assert summarize_messages(messages) == snapshot(
            [
                {
                    "method": "event",
                    "type": "TurnBegin",
                    "payload": {"user_input": "call mcp"},
                },
                {
                    "method": "event",
                    "type": "StatusUpdate",
                    "payload": {
                        "context_usage": None,
                        "context_tokens": None,
                        "max_context_tokens": None,
                        "token_usage": None, "stream_seconds": None, "tokens_per_second": None, "time_to_first_token": None, "message_id": None,
                        "mcp_status": {
                            "loading": True,
                            "connected": 0,
                            "total": 1,
                            "tools": "<N>",
                            "servers": [{"name": "test", "status": "<STATUS>", "tools": ["<TOOL>"], "resources": [], "prompts": []}],
                        }, "usage_recorded": None, "budget_tokens_used": None, "budget_tokens_limit": None},
                },
                {"method": "event", "type": "MCPLoadingBegin", "payload": {}},
                {
                    "method": "event",
                    "type": "StatusUpdate",
                    "payload": {
                        "context_usage": None,
                        "context_tokens": None,
                        "max_context_tokens": None,
                        "token_usage": None, "stream_seconds": None, "tokens_per_second": None, "time_to_first_token": None, "message_id": None,
                        "mcp_status": {
                            "loading": False,
                            "connected": 1,
                            "total": 1,
                            "tools": 1,
                            "servers": [{"name": "test", "status": "connected", "tools": ["mcp__test__ping"], "resources": [], "prompts": []}],
                        }, "usage_recorded": None, "budget_tokens_used": None, "budget_tokens_limit": None},
                },
                {"method": "event", "type": "MCPLoadingEnd", "payload": {}}, {
    "method": "event",
    "type": "MCPToolsDiscovered",
    "payload": {
        "server_name": "test",
        "hash": "d59f60ed2628e7a957de61faaa9b37e60dade3fcc6eb302e652e6387af44fd83",
        "tools": [
            {
                "name": "ping",
                "description": "",
                "parameters": {
                    "additionalProperties": False,
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                    "type": "object",
                },
            }
        ],
        "enabled_names": ["mcp__test__ping"],
        "collisions": [],
    },
}, {"method": "event", "type": "StepBegin", "payload": {"n": 1}},
                {
                    "method": "event",
                    "type": "ContentPart",
                    "payload": {"type": "text", "text": "call mcp"},
                },
                {
                    "method": "event",
                    "type": "ToolCall",
                    "payload": {
                        "type": "function",
                        "id": "tc-1",
                        "function": {"name": "ping", "arguments": '{"text": "hi"}'},
                        "extras": None,
                    },
                }, {
    "method": "event",
    "type": "StatusUpdate",
    "payload": {
        "context_usage": None,
        "context_tokens": None,
        "max_context_tokens": None,
        "token_usage": None,
        "stream_seconds": "<FLOAT>",
        "tokens_per_second": None,
        "time_to_first_token": "<FLOAT>",
        "message_id": None,
        "mcp_status": None,
        "usage_recorded": None,
        "budget_tokens_used": None,
        "budget_tokens_limit": None,
    },
}, {
    "method": "request",
    "type": "ApprovalRequest",
    "payload": {
        "id": "<uuid>",
        "tool_call_id": "tc-1",
        "sender": "mcp__test__ping",
        "action": "mcp:test:ping",
        "description": "Call MCP tool `ping` on server `test`.",
        "source_kind": "foreground_turn",
        "source_id": "<uuid>",
        "agent_id": None,
        "subagent_type": None,
        "source_description": None,
        "display": [],
    },
}, {
    "method": "event",
    "type": "ApprovalResponse",
    "payload": {"request_id": "<uuid>", "response": "approve", "feedback": ""},
}, {
    "method": "event",
    "type": "ToolResult",
    "payload": {
        "tool_call_id": "tc-1",
        "return_value": {
            "is_error": False,
            "output": [{"type": "text", "text": "pong:hi"}],
            "message": "",
            "display": [],
            "extras": None,
        },
    },
}, {
    "method": "event",
    "type": "LLMToolsSnapshot",
    "payload": {
        "hash": "3812447e0c488f49de9f8da59245856fd6d3b4da9f75907188958c302d65fc3d",
        "tools": [
            {
                "name": "bash",
                "description": "Execute a bash command, ALWAYS native POSIX syntax. For long sessions: mode='send' or mode='interactive', then task_id=<id> to continue; wait_for_pattern to block; job_output to monitor; send 'exit' to close.",
                "parameters": {
                    "description": "Parameters for the Bash tool — execute a bash command.",
                    "properties": {
                        "command": {
                            "default": "",
                            "description": "Bash command or path to an existing `.sh` script file (executed via bash).",
                            "type": "string",
                        },
                        "mode": {
                            "default": "execute",
                            "description": "'execute': run now. 'send': background. 'interactive': REPL.",
                            "enum": ["execute", "send", "interactive"],
                            "type": "string",
                        },
                        "timeout": {
                            "default": 30,
                            "description": "Timeout in seconds.",
                            "maximum": 1200,
                            "minimum": 1,
                            "type": "integer",
                        },
                        "task_id": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "description": "Continue existing session. When set, sends 'cmd' to stdin.",
                        },
                        "wait_for_pattern": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "description": "Pattern to wait for in the tool output.",
                        },
                        "max_lines": {
                            "anyOf": [
                                {"minimum": 3, "type": "integer"},
                                {"type": "null"},
                            ],
                            "default": None,
                            "description": "Max lines to return. None = unlimited.",
                        },
                        "match_expectation": {
                            "anyOf": [
                                {"enum": ["present", "absent"], "type": "string"},
                                {"type": "null"},
                            ],
                            "default": None,
                            "description": "Assert a standalone foreground grep/rg must match or must find no matches.",
                        },
                    },
                    "type": "object",
                },
            },
            {
                "name": "edit",
                "description": "Edit an existing UTF-8 text file by replacing literal text. Auto-generated files (e.g. zz_generated.*, *.pb.go, *_pb2.py, or an '@generated' / 'Code generated by …' header) are refused by default; pass allow_auto_generated=True to override.",
                "parameters": {
                    "description": "Parameters for the multi-mode edit tool.",
                    "properties": {
                        "mode": {
                            "default": "auto",
                            "description": "'auto', 'replace', or 'sloppy'.",
                            "enum": ["auto", "replace", "sloppy"],
                            "type": "string",
                        },
                        "file_path": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "description": "File path. Accepts `file_path` or `path`.",
                        },
                        "edits": {
                            "anyOf": [
                                {
                                    "description": "A single literal replace edit.",
                                    "properties": {
                                        "old_string": {
                                            "description": "String to replace.",
                                            "type": "string",
                                        },
                                        "new_string": {
                                            "description": "Replacement text.",
                                            "type": "string",
                                        },
                                        "replace_all": {
                                            "default": False,
                                            "description": "Replace all occurrences.",
                                            "type": "boolean",
                                        },
                                        "max_replacements": {
                                            "anyOf": [
                                                {"minimum": 1, "type": "integer"},
                                                {"type": "null"},
                                            ],
                                            "default": None,
                                            "description": "Max replacements.",
                                        },
                                        "match_mode": {
                                            "default": "fuzzy",
                                            "description": "'fuzzy' (default) or 'exact'.",
                                            "enum": ["exact", "fuzzy"],
                                            "type": "string",
                                        },
                                    },
                                    "required": ["old_string", "new_string"],
                                    "type": "object",
                                },
                                {
                                    "items": {
                                        "description": "A single literal replace edit.",
                                        "properties": {
                                            "old_string": {
                                                "description": "String to replace.",
                                                "type": "string",
                                            },
                                            "new_string": {
                                                "description": "Replacement text.",
                                                "type": "string",
                                            },
                                            "replace_all": {
                                                "default": False,
                                                "description": "Replace all occurrences.",
                                                "type": "boolean",
                                            },
                                            "max_replacements": {
                                                "anyOf": [
                                                    {"minimum": 1, "type": "integer"},
                                                    {"type": "null"},
                                                ],
                                                "default": None,
                                                "description": "Max replacements.",
                                            },
                                            "match_mode": {
                                                "default": "fuzzy",
                                                "description": "'fuzzy' (default) or 'exact'.",
                                                "enum": ["exact", "fuzzy"],
                                                "type": "string",
                                            },
                                        },
                                        "required": ["old_string", "new_string"],
                                        "type": "object",
                                    },
                                    "type": "array",
                                },
                                {"type": "null"},
                            ],
                            "default": None,
                            "description": "Literal replace edit(s). Accepts `edit` or `edits`.",
                        },
                        "old_string": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "description": "Shorthand old text.",
                        },
                        "new_string": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "description": "Shorthand new text.",
                        },
                        "replace_all": {
                            "default": False,
                            "description": "Shorthand flag.",
                            "type": "boolean",
                        },
                        "input": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "description": "Sloppy mode input.",
                        },
                        "justification": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "description": "Approval reason.",
                        },
                    },
                    "type": "object",
                },
            },
            {
                "name": "fetch_url",
                "description": "Fetch a URL and extract main text.",
                "parameters": {
                    "properties": {
                        "url": {
                            "description": "URL to fetch content from.",
                            "type": "string",
                        },
                        "timeout": {
                            "default": 30.0,
                            "description": "Request timeout in seconds (1-300).",
                            "maximum": 300.0,
                            "minimum": 1.0,
                            "type": "number",
                        },
                        "method": {
                            "default": "GET",
                            "description": "HTTP method to use.",
                            "enum": ["GET", "POST"],
                            "type": "string",
                        },
                        "headers": {
                            "anyOf": [
                                {
                                    "additionalProperties": {"type": "string"},
                                    "type": "object",
                                },
                                {"type": "null"},
                            ],
                            "default": None,
                            "description": "Custom HTTP headers (e.g., {'Authorization': 'Bearer token'}).",
                        },
                        "body": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "description": "Request body for POST requests.",
                        },
                        "follow_redirects": {
                            "default": True,
                            "description": "Automatically follow HTTP redirects.",
                            "type": "boolean",
                        },
                        "max_redirects": {
                            "default": 5,
                            "description": "Maximum number of redirects to follow (0-20).",
                            "maximum": 20,
                            "minimum": 0,
                            "type": "integer",
                        },
                    },
                    "required": ["url"],
                    "type": "object",
                },
            },
            {
                "name": "glob",
                "description": """\
Find files by glob (no "/" matches basename at any depth). Returns file paths in mtime order, up to 100 (full list saved elsewhere).
Use `read` to open matches (up to 1000; omitted count in `message`).
Windows: `path` accepts native (`C:/Users/foo`) and POSIX-style (`/c/Users/foo`) paths. Results use backslashes — convert to forward slashes for shell commands.
""",
                "parameters": {
                    "properties": {
                        "pattern": {
                            "description": "Glob pattern (e.g. `**/*.ts`).",
                            "type": "string",
                        },
                        "path": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "description": "Directory (default workspace).",
                        },
                        "include_dirs": {
                            "default": False,
                            "description": "Include directories.",
                            "type": "boolean",
                        },
                        "respect_gitignore": {
                            "default": True,
                            "description": "Skip ignored files (default true).",
                            "type": "boolean",
                        },
                        "verbose": {
                            "default": False,
                            "description": "Verbose metadata.",
                            "type": "boolean",
                        },
                        "timeout": {
                            "default": 10,
                            "description": "Timeout seconds.",
                            "minimum": 1,
                            "type": "integer",
                        },
                        "fold": {
                            "default": 500,
                            "description": "Max lines (0 = unlimited).",
                            "minimum": 0,
                            "type": "integer",
                        },
                    },
                    "required": ["pattern"],
                    "type": "object",
                },
            },
            {
                "name": "grep",
                "description": "Search file contents with a ripgrep regular expression. Returns matching lines with line numbers, grouped by file. Use read on a matched file for surrounding context. Multiline patterns match across line boundaries.",
                "parameters": {
                    "properties": {
                        "pattern": {
                            "description": "Regex pattern (ripgrep syntax).",
                            "type": "string",
                        },
                        "path": {
                            "anyOf": [
                                {"type": "string"},
                                {"items": {"type": "string"}, "type": "array"},
                            ],
                            "default": ".",
                            "description": "File/dir to search.",
                        },
                        "include": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "description": "Glob filter (e.g. `*.ts`).",
                        },
                        "output_mode": {
                            "default": "files_with_matches",
                            "description": "'files_with_matches', 'count_matches', or 'content'.",
                            "enum": ["files_with_matches", "count_matches", "content"],
                            "type": "string",
                        },
                        "-C": {
                            "anyOf": [{"type": "integer"}, {"type": "null"}],
                            "default": None,
                            "description": "Lines around match.",
                        },
                        "-n": {
                            "default": True,
                            "description": "Show line numbers.",
                            "type": "boolean",
                        },
                        "-i": {
                            "default": False,
                            "description": "Case-insensitive search.",
                            "type": "boolean",
                        },
                        "type": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "description": "File type filter.",
                        },
                        "head_limit": {
                            "anyOf": [
                                {"minimum": 0, "type": "integer"},
                                {"type": "null"},
                            ],
                            "default": 500,
                            "description": "Max results (0 = unlimited).",
                        },
                    },
                    "required": ["pattern"],
                    "type": "object",
                },
            },
            {
                "name": "job_output",
                "description": "Read a background job. Stream jobs return only output since the previous read; final-output jobs return their result after settlement. Every response ends with `[status: ...]`. Reads are non-blocking unless `wait: true`, which waits up to the configured cap. Jobs that already finished stay retrievable from a history of the last 25 completed jobs.",
                "parameters": {
                    "description": "Parameters for job_output (TaskOutput).",
                    "properties": {
                        "job_id": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "description": "Job id returned by the background tool; None lists all tasks.",
                        },
                        "action": {
                            "default": "get",
                            "description": "'get' (default), 'list', or 'stop'.",
                            "enum": ["get", "list", "stop"],
                            "type": "string",
                        },
                        "wait": {
                            "default": False,
                            "description": "Block until done or timeout; false returns immediately.",
                            "type": "boolean",
                        },
                        "timeout": {
                            "default": 60,
                            "description": "Max wait in seconds (with wait=true).",
                            "maximum": 7200,
                            "minimum": 1,
                            "type": "integer",
                        },
                        "output_path": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "description": "Output file path.",
                        },
                        "wait_for_pattern": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "description": "Pattern to wait for in the tool output.",
                        },
                    },
                    "type": "object",
                },
            },
            {
                "name": "mcp__test__ping",
                "description": """\
This is an MCP (Model Context Protocol) tool `ping` from MCP server `test`.

No description provided.\
""",
                "parameters": {
                    "additionalProperties": False,
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                    "type": "object",
                },
            },
            {
                "name": "python",
                "description": "Execute Python code or a .py file. mode='ptc' runs Programmatic Tool Calling (`tools.<name>(...)`). Install packages with '<python> -m pip install <pkg>', not bare 'pip install'. For long runs: mode='send', then task_id=<id> to continue; wait_for_pattern to block; job_output to monitor.",
                "parameters": {
                    "properties": {
                        "code": {
                            "default": "",
                            "description": "Python code or an existing .py file path.",
                            "type": "string",
                        },
                        "output_path": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "description": "Output file path.",
                        },
                        "timeout": {
                            "default": 30,
                            "description": "Timeout in seconds.",
                            "maximum": 1200,
                            "minimum": 1,
                            "type": "integer",
                        },
                        "mode": {
                            "default": "execute",
                            "description": "'execute' (wait), 'send' (background), 'interactive' (REPL), or 'ptc' (tools.<name>()).",
                            "enum": ["execute", "send", "interactive", "ptc"],
                            "type": "string",
                        },
                        "ptc_tools": {
                            "anyOf": [
                                {"items": {"type": "string"}, "type": "array"},
                                {"type": "null"},
                            ],
                            "default": None,
                            "description": "Allowlisted tool names for mode='ptc'.",
                        },
                        "ptc_sandbox": {
                            "default": True,
                            "description": "mode='ptc': isolate child env and workdir.",
                            "type": "boolean",
                        },
                        "task_id": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "description": "Continue existing session. When set, sends 'code' to stdin instead of running a new script.",
                        },
                        "wait_for_pattern": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "description": "Pattern to wait for in the tool output.",
                        },
                        "max_lines": {
                            "anyOf": [
                                {"minimum": 3, "type": "integer"},
                                {"type": "null"},
                            ],
                            "default": None,
                            "description": "Max lines to return. None = unlimited.",
                        },
                    },
                    "type": "object",
                },
            },
            {
                "name": "read",
                "description": """\
Read a UTF-8 text file and return line-numbered content.
file_path: path or list; offset/limit: scalar or one value per file.
Unchanged re-reads return a cached pointer instead of the whole file.
""",
                "parameters": {
                    "properties": {
                        "file_path": {
                            "anyOf": [
                                {"type": "string"},
                                {"items": {"type": "string"}, "type": "array"},
                            ],
                            "description": "Path(s) to read (string or list).",
                        },
                        "offset": {
                            "anyOf": [
                                {"type": "integer"},
                                {"items": {"type": "integer"}, "type": "array"},
                            ],
                            "default": 1,
                            "description": "First line (1-based; negative = end).",
                        },
                        "limit": {
                            "anyOf": [
                                {"type": "integer"},
                                {"items": {"type": "integer"}, "type": "array"},
                            ],
                            "default": 2000,
                            "description": "Max lines.",
                        },
                    },
                    "required": ["file_path"],
                    "type": "object",
                },
            },
            {
                "name": "skill",
                "description": "Load a skill's SKILL.md document by name. The system prompt lists the names and descriptions of available skills; call this tool to read the full skill document before using a skill. Pass an empty name to list all available skills (name + description) in the current work directory.",
                "parameters": {
                    "description": "Parameters for the skill tool.",
                    "properties": {
                        "name": {
                            "default": "",
                            "description": "Skill name. Leave empty to list all available skills (name + description) in the current work directory.",
                            "type": "string",
                        },
                        "force": {
                            "default": False,
                            "description": "Re-read and re-emit the full SKILL.md even if it was already loaded in this context window.",
                            "type": "boolean",
                        },
                    },
                    "type": "object",
                },
            },
            {
                "name": "subagent",
                "description": """\
Start a subagent for focused tasks; create new or resume by agent_id.

Usage
- Keep description short (3-5 words).
- subagent_type (default: coder), model to override; resume continues existing instances.
- Foreground by default; run_in_background=true only for independent tasks.
- Be explicit: code or research only.

Explore Agent — preferred for read-only codebase research. Use when you need >3 searches, module understanding, or concurrent investigations. Thoroughness: "quick" (find file), "medium" (understand module), "thorough" (architecture analysis).\
""",
                "parameters": {
                    "properties": {
                        "description": {
                            "description": "Short task label (3–5 words).",
                            "type": "string",
                        },
                        "prompt": {
                            "description": "Task for the agent.",
                            "type": "string",
                        },
                        "subagent_type": {
                            "default": "coder",
                            "description": "Built-in agent type (default: coder).",
                            "type": "string",
                        },
                        "model": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "description": "Optional model override.",
                        },
                        "resume": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "description": "Agent ID to resume.",
                        },
                        "run_in_background": {
                            "default": False,
                            "description": "Run in background.",
                            "type": "boolean",
                        },
                        "timeout": {
                            "anyOf": [
                                {"maximum": 3600, "minimum": 30, "type": "integer"},
                                {"type": "null"},
                            ],
                            "default": None,
                            "description": "Timeout in seconds (30–3600).",
                        },
                    },
                    "required": ["description", "prompt"],
                    "type": "object",
                },
            },
            {
                "name": "todo_list",
                "description": "Read or update the todo list. Omit `todos` to read; `title` identifies each item. mode='merge' upserts, 'replace' sets full tree, 'clear' empties. `parent` scopes; `on_conflict` handles duplicates. One `in_progress`.",
                "parameters": {
                    "additionalProperties": False,
                    "properties": {
                        "todos": {
                            "description": "Items to write (`title` required); omit to read.",
                            "items": {
                                "additionalProperties": False,
                                "description": "One todo item.",
                                "properties": {
                                    "title": {
                                        "description": "Short imperative title (required; item ID).",
                                        "maxLength": 65536,
                                        "minLength": 1,
                                        "type": "string",
                                    },
                                    "status": {
                                        "default": "pending",
                                        "description": "pending | in_progress | done.",
                                        "enum": ["pending", "in_progress", "done"],
                                        "type": "string",
                                    },
                                    "children": {
                                        "description": "Sub-todos.",
                                        "items": {
                                            "additionalProperties": False,
                                            "description": "One todo item.",
                                            "properties": {
                                                "title": {
                                                    "description": "Sub-todo title.",
                                                    "maxLength": 65536,
                                                    "minLength": 1,
                                                    "type": "string",
                                                },
                                                "status": {
                                                    "default": "pending",
                                                    "description": "pending | in_progress | done.",
                                                    "enum": [
                                                        "pending",
                                                        "in_progress",
                                                        "done",
                                                    ],
                                                    "type": "string",
                                                },
                                            },
                                            "required": ["title"],
                                            "type": "object",
                                        },
                                        "type": "array",
                                    },
                                    "parent": {
                                        "anyOf": [{"type": "string"}, {"type": "null"}],
                                        "default": None,
                                        "description": 'Parent title (""=root).',
                                    },
                                    "rename_to": {
                                        "anyOf": [{"type": "string"}, {"type": "null"}],
                                        "default": None,
                                        "description": "Rename matched item.",
                                    },
                                    "complete": {
                                        "default": False,
                                        "description": "Mark item + subtree done.",
                                        "type": "boolean",
                                    },
                                    "fuzzy": {
                                        "default": True,
                                        "description": "Override top-level fuzzy.",
                                        "type": "boolean",
                                    },
                                    "force": {
                                        "default": False,
                                        "description": "Override top-level force.",
                                        "type": "boolean",
                                    },
                                },
                                "required": ["title"],
                                "type": "object",
                            },
                            "type": "array",
                        },
                        "mode": {
                            "default": "merge",
                            "description": "merge | replace | clear.",
                            "enum": ["merge", "replace", "clear"],
                            "type": "string",
                        },
                        "scope": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "description": 'Parent title scope (""=root).',
                        },
                        "on_conflict": {
                            "default": "error",
                            "description": "Near-duplicate handling.",
                            "enum": ["error", "reuse", "append"],
                            "type": "string",
                        },
                        "fuzzy": {
                            "default": True,
                            "description": "Fuzzy title match.",
                            "type": "boolean",
                        },
                        "force": {
                            "default": False,
                            "description": "Override guards.",
                            "type": "boolean",
                        },
                        "auto_fix": {
                            "default": True,
                            "description": "Demote extra in_progress items.",
                            "type": "boolean",
                        },
                    },
                    "type": "object",
                },
            },
            {
                "name": "tool_search",
                "description": "Search withheld tool schemas by keyword `query`, server/plugin namespace, or `exact_name` to inspect their full JSON schema before calling them. Second-class tools are withheld from your tool list until you search for them: `apply_patch`, `broadcast`, `browser_use`, `code_intel`, `computer_use`, `memory`, `pwsh`, `recall`. Calling one of them before `tool_search` is rejected — search first, then call it directly by name.",
                "parameters": {
                    "properties": {
                        "query": {
                            "default": "",
                            "description": "Natural-language or keyword search query over deferred MCP/plugin tool names, server names, descriptions, and parameters.",
                            "type": "string",
                        },
                        "exact_name": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "description": "Optional exact tool name to fetch its complete JSON schema directly.",
                        },
                    },
                    "type": "object",
                },
            },
            {
                "name": "web_extract",
                "description": "Extract page content from URLs as markdown/text (no LLM). Within char budget pages return whole; larger pages head+tail truncate with the full text saved to disk (read_file the omitted middle). On failure/timeout use fetch_url.",
                "parameters": {
                    "properties": {
                        "urls": {
                            "description": "List of URLs (or search-result objects with a 'url'/'href' field) to extract content from (max 5)",
                            "items": {},
                            "maxItems": 5,
                            "type": "array",
                        },
                        "char_limit": {
                            "anyOf": [
                                {"maximum": 500000, "minimum": 2000, "type": "integer"},
                                {"type": "null"},
                            ],
                            "default": None,
                            "description": "Per-page character budget (default 15000). Larger pages are head+tail truncated with the full text saved to disk.",
                        },
                    },
                    "required": ["urls"],
                    "type": "object",
                },
            },
            {
                "name": "write",
                "description": "Create or fully replace a UTF-8 text file. Overwriting an existing auto-generated file (zz_generated.*, *.pb.go, *_pb2.py, *.gen.ts, or a '@generated' / 'Code generated by …' header) is refused; pass allow_auto_generated=True to override.",
                "parameters": {
                    "properties": {
                        "file_path": {"description": "File path.", "type": "string"},
                        "content": {"description": "UTF-8 content.", "type": "string"},
                        "justification": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "description": "Approval reason.",
                        },
                        "mode": {
                            "default": "overwrite",
                            "description": "'overwrite' or 'append'.",
                            "enum": ["overwrite", "append"],
                            "type": "string",
                        },
                    },
                    "required": ["file_path", "content"],
                    "type": "object",
                },
            },
        ],
    },
}, {
    "method": "event",
    "type": "LLMRequest",
    "payload": {
        "kind": "loop",
        "provider": "scripted_echo",
        "model": "scripted_echo",
        "thinking_effort": None,
        "temperature": None,
        "top_p": None,
        "max_tokens": None,
        "system_prompt_hash": "<SYSTEM_PROMPT_HASH>",
        "system_prompt": "<SYSTEM_PROMPT>",
        "tools_hash": "3812447e0c488f49de9f8da59245856fd6d3b4da9f75907188958c302d65fc3d",
        "message_count": 1,
        "turn_step": 1,
        "attempt": 1,
        "dropped_count": None,
    },
}, {"method": "event", "type": "StepBegin", "payload": {"n": 2}},
                {
                    "method": "event",
                    "type": "ContentPart",
                    "payload": {"type": "text", "text": "done"},
                },
                {
                    "method": "event",
                    "type": "StatusUpdate",
                    "payload": {
                        "context_usage": None,
                        "context_tokens": None,
                        "max_context_tokens": None,
                        "token_usage": None, "stream_seconds": None, "tokens_per_second": None, "time_to_first_token": "<FLOAT>", "message_id": None,
                        "mcp_status": None, "usage_recorded": None, "budget_tokens_used": None, "budget_tokens_limit": None},
                }, {
    "method": "event",
    "type": "LLMRequest",
    "payload": {
        "kind": "loop",
        "provider": "scripted_echo",
        "model": "scripted_echo",
        "thinking_effort": None,
        "temperature": None,
        "top_p": None,
        "max_tokens": None,
        "system_prompt_hash": "<SYSTEM_PROMPT_HASH>",
        "system_prompt": "<SYSTEM_PROMPT>",
        "tools_hash": "3812447e0c488f49de9f8da59245856fd6d3b4da9f75907188958c302d65fc3d",
        "message_count": 3,
        "turn_step": 2,
        "attempt": 1,
        "dropped_count": None,
    },
}, {"method": "event", "type": "TurnEnd", "payload": {}},
            ]
        )
    finally:
        wire.close()
