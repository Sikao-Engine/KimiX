"""Phase 1 tests: server step-finish usage totals + locked api_usage ledger.

Covers:
  - SessionManager step-finish emits non-zero tokens/cache and
    ``prompt.total`` including cached input
  - ``StatusUpdate.usage_recorded=True`` prevents double recording in the
    per-api-key ledger while totals still accumulate
  - ``prompting._record_step_usage`` honours ``usage_recorded``
  - 8 concurrent threads and 8 concurrent processes calling
    ``record_token_usage`` lose zero updates
  - ``dedup_key`` makes recording idempotent within a process
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import orjson
import pytest
from kosong.chat_provider import TokenUsage

import kimix.base as base
from kimix.utils import api_usage as api_usage_mod
from kimix.utils import prompting as prompt_mod


# ── Fakes ──────────────────────────────────────────────────────────────────


class _Status:
    context_usage = 0.0
    context_tokens = 0


class _LLM:
    def __init__(self, model_name: str = "primary") -> None:
        self.model_name = model_name
        self.chat_provider = AsyncMock()


class _Runtime:
    def __init__(self, model_name: str = "primary") -> None:
        self.llm = _LLM(model_name)
        self.oauth = None
        self.config = None


class _Session:
    """SDK-session double used by ``SessionManager.prompt``."""

    def __init__(
        self,
        provider: dict[str, Any],
        outcomes: list[Any],
        *,
        model_name: str = "kimi-k2-0905-preview",
    ) -> None:
        self.status = _Status()
        self._cancel_event = None
        self._closed = False
        self._outcomes = list(outcomes)
        self.calls = 0
        self._runtime = _Runtime(model_name)
        soul = type("Soul", (), {"runtime": self._runtime})()
        self._cli = type(
            "Cli",
            (),
            {
                "soul": soul,
                "session": type(
                    "S",
                    (),
                    {"id": "sid", "work_dir": Path.cwd()},
                )(),
            },
        )()
        self._custom_data = {"_active_provider_dict": provider}
        self._custom_config = {"provider_dict": provider}

    def get_custom_data(self) -> dict[str, Any]:
        return self._custom_data

    def get_custom_config(self) -> dict[str, Any]:
        return self._custom_config

    async def prompt(self, prompt_str: str, *, merge_wire_messages: bool = False):
        self.calls += 1
        outcome = self._outcomes.pop(0) if self._outcomes else None
        if isinstance(outcome, BaseException):
            raise outcome
        if outcome is not None:
            if isinstance(outcome, list):
                for item in outcome:
                    yield item
            else:
                yield outcome

    def cancel(self) -> None:
        pass


def _provider(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "model": "kimi-k2-0905-preview",
        "max_context_size": 100000,
        "url": "https://api.example.com/v1",
        "type": "openai_legacy",
        "api_key": ["sk-account-a", "sk-account-b"],
        "_cached_index": 0,
    }
    entry.update(overrides)
    return entry


class _TokenUsage:
    """Stand-in for ``kosong.chat_provider.TokenUsage``."""

    def __init__(
        self,
        input_other: int = 0,
        output: int = 0,
        input_cache_read: int = 0,
        input_cache_creation: int = 0,
    ) -> None:
        self.input_other = input_other
        self.output = output
        self.input_cache_read = input_cache_read
        self.input_cache_creation = input_cache_creation


class _StatusUpdate:
    def __init__(
        self,
        usage: Any,
        *,
        usage_recorded: bool | None = None,
        message_id: str | None = None,
    ) -> None:
        self.token_usage = usage
        self.stream_seconds = 1.0
        self.tokens_per_second = 10.0
        self.usage_recorded = usage_recorded
        self.message_id = message_id


@pytest.fixture(autouse=True)
def clean_globals(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    old_provider = base._default_provider
    old_sub = base._default_sub_providers
    base.set_default_sub_providers([])
    yield
    base._default_provider = old_provider
    base._default_sub_providers = old_sub


def _patch_server(monkeypatch: pytest.MonkeyPatch, sdk_session: _Session) -> None:
    monkeypatch.setattr(
        "kimix.server.session_manager._create_session_async",
        AsyncMock(return_value=sdk_session),
    )


async def _prompt_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    model_name: str = "kimi-k2-0905-preview",
    outcomes: list[Any],
    provider: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], _Session]:
    from kimix.server.session_manager import SessionManager

    provider = provider or _provider()
    base.set_default_provider(provider)
    sdk_session = _Session(provider, outcomes, model_name=model_name)
    _patch_server(monkeypatch, sdk_session)
    manager = SessionManager()
    info = await manager.create_session(title="usage totals")
    result = await manager.prompt(info.id, "hello")
    return result, sdk_session


# ── Server step-finish usage totals ───────────────────────────────────────


class _UsageWithReasoning(TokenUsage):
    reasoning: int = 0


@pytest.mark.parametrize("reported", [0, 7])
async def test_server_preserves_provider_breakdown(monkeypatch, tmp_path, reported):
    from kimi_cli.wire.types import StatusUpdate, TextPart

    usage = _UsageWithReasoning(input_other=40, output=10, reasoning=3, reasoning_tokens=reported)
    result, _ = await _prompt_once(
        monkeypatch, tmp_path, outcomes=[[StatusUpdate(token_usage=usage), TextPart(text="done")]]
    )
    assert result["info"]["tokens"]["reasoning"] == reported
    finish = [p for p in result["parts"] if p.get("type") == "step-finish"][-1]
    assert finish["tokens"]["reasoning"] == reported
    assert finish["prompt"]["total"] == 50


@pytest.mark.asyncio
async def test_server_step_finish_emits_non_zero_tokens(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from kimi_cli.wire.types import StatusUpdate, StepBegin, TextPart

    usage = _UsageWithReasoning(
        input_other=120,
        output=30,
        input_cache_read=7,
        input_cache_creation=3,
        reasoning=5,
    )
    outcomes = [
        [
            StatusUpdate(token_usage=usage, message_id="m1", stream_seconds=1.0),
            StepBegin(n=2),
            TextPart(text="done"),
        ]
    ]
    result, _session = await _prompt_once(
        monkeypatch, tmp_path, outcomes=outcomes
    )
    finish_parts = [p for p in result["parts"] if p.get("type") == "step-finish"]
    assert finish_parts, "expected step-finish parts"
    final = finish_parts[-1]
    tokens = final["tokens"]
    assert tokens["input"] == 120
    assert tokens["output"] == 30
    assert tokens["reasoning"] == 5
    assert tokens["cache"]["read"] == 7
    assert tokens["cache"]["write"] == 3
    # prompt.total includes cached input + output.
    assert final["prompt"]["total"] == 120 + 30 + 7 + 3
    assert "cost" not in final
    assert "pricing_known" not in final
    # The step-finish emitted at the StepBegin boundary also carries the
    # accumulated (non-zero) metrics from the previous step.
    assert finish_parts[0]["tokens"]["input"] == 120

    # Assistant message info also reflects accumulated totals.
    info = result["info"]
    assert info["tokens"]["input"] == 120
    assert info["tokens"]["output"] == 30
    assert info["tokens"]["cache"]["read"] == 7

    # Server hook still wrote the per-api-key ledger (usage_recorded unset).
    ledger = orjson.loads(api_usage_mod.ledger_path(tmp_path).read_bytes())
    record = next(iter(ledger.values()))
    assert record["steps"] == 1
    assert record["input_tokens"] == 120


@pytest.mark.asyncio
async def test_server_step_finish_emits_tokens_for_unknown_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from kimi_cli.wire.types import StatusUpdate, TextPart

    outcomes = [
        [
            StatusUpdate(
                token_usage=TokenUsage(input_other=50, output=10),
                message_id="m1",
            ),
            TextPart(text="done"),
        ]
    ]
    result, _session = await _prompt_once(
        monkeypatch,
        tmp_path,
        model_name="mystery-model-zzz",
        outcomes=outcomes,
        provider=_provider(model="mystery-model-zzz"),
    )
    finish_parts = [p for p in result["parts"] if p.get("type") == "step-finish"]
    final = finish_parts[-1]
    assert final["tokens"]["input"] == 50
    assert final["tokens"]["output"] == 10
    assert "cost" not in final


@pytest.mark.asyncio
async def test_server_skips_api_ledger_when_usage_recorded_flag_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from kimi_cli.wire.types import StatusUpdate, TextPart

    outcomes = [
        [
            StatusUpdate(
                token_usage=TokenUsage(input_other=40, output=8),
                message_id="m1",
                usage_recorded=True,
            ),
            TextPart(text="done"),
        ]
    ]
    result, _session = await _prompt_once(monkeypatch, tmp_path, outcomes=outcomes)
    # Totals still accumulate from the wire StatusUpdate.
    final = [p for p in result["parts"] if p.get("type") == "step-finish"][-1]
    assert final["tokens"]["input"] == 40
    assert final["tokens"]["output"] == 8
    # ... but the soul already recorded this step: no double counting.
    assert not api_usage_mod.ledger_path(tmp_path).exists()


def test_prompting_record_step_usage_honours_usage_recorded(tmp_path: Path) -> None:
    provider = _provider()

    class _Sess:
        def __init__(self) -> None:
            self._data = {"_active_provider_dict": provider}

        def get_custom_data(self) -> dict[str, Any]:
            return self._data

        def get_custom_config(self) -> dict[str, Any]:
            return {}

    session = _Sess()
    prompt_mod._record_step_usage(
        session,
        _StatusUpdate(_TokenUsage(input_other=9, output=3), usage_recorded=True),
    )
    assert not api_usage_mod.ledger_path(tmp_path).exists()

    prompt_mod._record_step_usage(
        session,
        _StatusUpdate(
            _TokenUsage(input_other=9, output=3),
            usage_recorded=False,
            message_id="msg-1",
        ),
    )
    data = orjson.loads(api_usage_mod.ledger_path(tmp_path).read_bytes())
    record = next(iter(data.values()))
    assert record["steps"] == 1
    assert record["input_tokens"] == 9


# ── api_usage concurrency / dedup ─────────────────────────────────────────


def test_dedup_key_makes_recording_idempotent(tmp_path: Path) -> None:
    provider = _provider(api_key=["sk-aaaaaa111111"])
    usage = _TokenUsage(input_other=10, output=2)
    first = api_usage_mod.record_token_usage(
        provider, token_usage=usage, work_dir=tmp_path, dedup_key="msg-1"
    )
    second = api_usage_mod.record_token_usage(
        provider, token_usage=usage, work_dir=tmp_path, dedup_key="msg-1"
    )
    assert first is not None and second is not None
    assert first.steps == 1
    assert second.steps == 1
    assert second.input_tokens == 10
    third = api_usage_mod.record_token_usage(
        provider, token_usage=usage, work_dir=tmp_path, dedup_key="msg-2"
    )
    assert third is not None and third.steps == 2
    assert third.input_tokens == 20


def test_record_token_usage_threads_lose_zero_updates(tmp_path: Path) -> None:
    provider = _provider()
    n_threads = 8
    per_thread = 10
    barrier = threading.Barrier(n_threads)
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            barrier.wait()
            for _ in range(per_thread):
                api_usage_mod.record_token_usage(
                    provider,
                    token_usage=_TokenUsage(input_other=3, output=1),
                    work_dir=tmp_path,
                )
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(n_threads)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not errors
    data = orjson.loads(api_usage_mod.ledger_path(tmp_path).read_bytes())
    assert len(data) == 1
    record = next(iter(data.values()))
    assert record["steps"] == n_threads * per_thread
    assert record["input_tokens"] == n_threads * per_thread * 3
    assert record["output_tokens"] == n_threads * per_thread * 1
    # Cross-process lock file lives next to the ledger.
    assert (tmp_path / ".kimix_cache" / ".api_usage.lock").exists()


def test_cli_budget_command_sets_and_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from types import SimpleNamespace

    from kimi_cli.config import Config
    from kimi_cli.soul.token_ledger import TaskTokenLedger
    from kimix.cli_impl import commands

    ledger = TaskTokenLedger.restore(tmp_path / "token_ledger.jsonl", root_session_id="s")
    ledger.record_usage(
        _TokenUsage(input_other=100, output=20),
        call_kind="main",
        model="kimi-k2",
    )
    runtime = SimpleNamespace(
        config=Config(),
        token_ledger=ledger,
        llm=None,
        session=SimpleNamespace(id="sid", work_dir=tmp_path),
    )
    soul = SimpleNamespace(
        runtime=runtime,
        _current_turn_id="",
        _current_turn_user_text="",
    )
    session = SimpleNamespace(
        _cli=SimpleNamespace(soul=soul, session=runtime.session)
    )
    monkeypatch.setattr(commands, "get_default_session", lambda: session)
    assert commands._command_map["budget"] is commands._cmd_budget

    assert commands._cmd_budget(["budget", "2k"], []) == (None, False)
    assert runtime.config.loop_control.task_token_budget == 2000
    assert "2,000" in capsys.readouterr().out

    commands._cmd_budget(["budget"], [])
    report = capsys.readouterr().out
    assert "Task budget & usage" in report
    assert "120" in report

    commands._cmd_budget(["budget", "off"], [])
    assert runtime.config.loop_control.task_token_budget is None


_WORKER_SCRIPT = """
import sys
from kimix.utils.api_usage import record_token_usage

class Usage:
    input_other = 5
    output = 2
    input_cache_read = 0
    input_cache_creation = 0

work_dir = sys.argv[1]
provider = {
    "model": "test-model",
    "max_context_size": 100000,
    "url": "https://api.example.com/v1",
    "type": "openai_legacy",
    "api_key": ["sk-aaaaaa111111"],
    "_cached_index": 0,
}
for _ in range(20):
    record_token_usage(provider, token_usage=Usage(), work_dir=work_dir)
"""


def test_record_token_usage_multiprocess_loses_zero_updates(tmp_path: Path) -> None:
    script = tmp_path / "usage_worker.py"
    script.write_text(_WORKER_SCRIPT, encoding="utf-8")
    env = os.environ.copy()
    # Make sure child interpreters can import the workspace packages even if
    # the editable install is not on the default path for this interpreter.
    repo_root = Path(__file__).resolve().parents[1]
    extra_paths = [str(repo_root / "src"), str(repo_root / "kimi-cli" / "src")]
    existing = env.get("PYTHONPATH")
    if existing:
        extra_paths.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(extra_paths)
    procs = [
        subprocess.Popen(
            [sys.executable, str(script), str(tmp_path)],
            cwd=str(tmp_path),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(8)
    ]
    for proc in procs:
        stdout, stderr = proc.communicate(timeout=120)
        assert proc.returncode == 0, f"worker failed: {stderr}\n{stdout}"

    data = orjson.loads(api_usage_mod.ledger_path(tmp_path).read_bytes())
    assert len(data) == 1
    record = next(iter(data.values()))
    assert record["steps"] == 8 * 20
    assert record["input_tokens"] == 8 * 20 * 5
    assert record["output_tokens"] == 8 * 20 * 2
