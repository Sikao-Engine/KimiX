"""Manifest concurrency contract: every manifest tool has a policy entry."""

from __future__ import annotations

import importlib
from pathlib import Path

import orjson
from kimi_cli.tools import resolve_tool_class

REPO_ROOT = Path(__file__).resolve().parent.parent

ALLOWED_POLICIES = {
    "path-lock+atomic",
    "exclusive",
    "atomic-only",
    "parallel-safe",
}

# Concurrency policy for every model-facing tool reachable from the agent
# manifests.  Adding a tool to an ``src/kimix/agent_*.json`` manifest without
# classifying it here fails this test.
CONCURRENCY_POLICY: dict[str, str] = {
    "read": "path-lock+atomic",
    "read_image": "path-lock+atomic",
    "write": "path-lock+atomic",
    "edit": "path-lock+atomic",
    "apply_patch": "path-lock+atomic",
    "write_plan": "path-lock+atomic",
    "edit_plan": "path-lock+atomic",
    "read_plan": "path-lock+atomic",
    "fetch_url": "path-lock+atomic",
    "python": "path-lock+atomic",
    "job_output": "path-lock+atomic",
    "workflow": "path-lock+atomic",
    "compact": "exclusive",
    "computer_use": "exclusive",
    "subagent": "atomic-only",
    "bash": "atomic-only",
    "pwsh": "atomic-only",
    "glob": "parallel-safe",
    "grep": "parallel-safe",
    "browser_use": "parallel-safe",
    "todo_list": "parallel-safe",
    "list_agents": "parallel-safe",
    "interrupt_agent": "parallel-safe",
    "ask": "parallel-safe",
    "broadcast": "parallel-safe",
    "memory": "parallel-safe",
    "recall": "parallel-safe",
    "research": "parallel-safe",
    "skill": "parallel-safe",
    "web_search": "parallel-safe",
    "code_intel": "parallel-safe",
}


def _manifest_tool_names() -> set[str]:
    names: set[str] = set()
    manifests = sorted((REPO_ROOT / "src" / "kimix").glob("agent_*.json"))
    assert manifests, "no agent manifests found"
    for manifest in manifests:
        data = orjson.loads(manifest.read_bytes())
        for entry in data["agent"]["tools"]:
            module_name, _, attr = entry.partition(":")
            module = importlib.import_module(module_name)
            tool_cls = resolve_tool_class(module, attr)
            assert tool_cls is not None, f"{manifest.name}: {entry} does not resolve"
            name = getattr(tool_cls, "name", None)
            assert name, f"{manifest.name}: {entry} has no model-facing name"
            names.add(str(name))
    return names


def test_every_manifest_tool_has_concurrency_policy() -> None:
    names = _manifest_tool_names()
    missing = sorted(names - CONCURRENCY_POLICY.keys())
    assert not missing, f"manifest tools missing concurrency policy: {missing}"
    stale = sorted(CONCURRENCY_POLICY.keys() - names)
    assert not stale, f"stale concurrency policy entries: {stale}"
    unknown = sorted(set(CONCURRENCY_POLICY.values()) - ALLOWED_POLICIES)
    assert not unknown, f"unknown concurrency policy categories: {unknown}"
