"""Tests for Phase 2 (P0 + P1) cross-turn result dedup integrations.

Covers:
* ``read_image`` (read_media.py) — hit, force_reread refresh, file
  modification / explicit invalidation, sampled fingerprint for large media,
  ``info_only`` after a full read, error/refusal non-caching, runtime scope
  isolation, ``history_len`` rollback and ``read_cache_enabled=False``.
* ``read_plan`` + ``write_plan`` / ``edit_plan`` (note/__init__.py) — hit,
  covering subrange (forward + tail), write/edit invalidation, force_reread
  refresh and ``read_cache_enabled=False``.
* ``code_intel`` (code_intel/__init__.py) — file-scoped ``outline`` dedup that
  survives workspace epoch bumps, workspace-level action invalidation by
  workspace epoch, diagnostics invalidation by workspace epoch, force_reread
  refresh, error non-caching and runtime scope isolation.
* ``fetch_url`` (web/kimix_fetch.py) — content pointer hit without network,
  TTL expiration, force_reread, output_path always writing + byte reuse without
  network, URL normalization, failed fetch non-caching and history rollback.
"""

from __future__ import annotations

import asyncio
import copy
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

import kimi_cli.tools.file.read_media as read_media_module
import kimi_cli.tools.note as note_mod
from kimi_cli.repo.metrics import read_retrieval_metrics
from kimi_cli.tools.code_intel import CodeIntelParams, CodeIntelTool
from kimi_cli.tools.file.read_media import Params as ImageParams
from kimi_cli.tools.file.read_media import ReadMediaFile, Region
from kimi_cli.tools.note import (
    Edit,
    EditPlanParams,
    ReadPlanParams,
    WritePlanParams,
    edit_plan,
    read_plan,
    write_plan,
)
from kimi_cli.tools.file.read_cache import get_read_cache
from kimi_cli.tools.result_dedup_cache import (
    bump_session_epoch,
    get_result_dedup_cache,
    get_session_epoch,
    invalidate_result_dedup_path,
)
from kimi_cli.tools.web import kimix_fetch as fetch_module
from kimi_cli.tools.web.kimix_fetch import Params as FetchParams
from kimi_cli.tools.web.kimix_fetch import fetch_url


def _make_png(size: tuple[int, int] = (8, 8), color: tuple[int, int, int] = (51, 102, 204)) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _activate_context(
    runtime: object,
    *,
    turn: str = "turn-1",
    history_len: int = 3,
) -> SimpleNamespace:
    context = SimpleNamespace(history=[object() for _ in range(history_len)])
    runtime.soul = SimpleNamespace(_current_turn_id=turn, _context=context)  # type: ignore[attr-defined]
    return context


# ═══════════════════════════════════════════════════════════════════════════
# P0 — read_image
# ═══════════════════════════════════════════════════════════════════════════


async def test_read_image_dedup_hit_metrics_and_force_reread(
    runtime, session, temp_work_dir
):
    _activate_context(runtime)
    tool = ReadMediaFile(runtime)
    image = Path(str(temp_work_dir)) / "sample.png"
    image.write_bytes(_make_png())

    first = await tool(ImageParams(path=str(image)))
    assert not first.is_error, first.message
    assert isinstance(first.output, list)

    second = await tool(ImageParams(path=str(image)))
    assert not second.is_error, second.message
    assert isinstance(second.output, str)
    assert second.output.startswith("[read_image: unchanged since turn ")
    assert "already in context" in second.output
    assert "force_reread=true" in second.output
    assert second.brief == "Image unchanged"
    assert len(second.output) < 400

    records = [
        record
        for record in read_retrieval_metrics(session)
        if record.get("type") == "retrieval_call"
    ]
    assert any(record.get("duplicate_read_saved_tokens", 0) > 0 for record in records)

    # force_reread bypasses the pointer and re-emits the media...
    forced = await tool(ImageParams(path=str(image), force_reread=True))
    assert not forced.is_error, forced.message
    assert isinstance(forced.output, list)
    assert isinstance(forced.output[0], type(first.output[0]))

    # ...and refreshes the stored entry so a subsequent normal read hits again.
    after = await tool(ImageParams(path=str(image)))
    assert isinstance(after.output, str)
    assert after.output.startswith("[read_image: unchanged since turn ")


async def test_read_image_region_params_are_distinct_cache_entries(
    runtime, session, temp_work_dir
):
    _activate_context(runtime)
    tool = ReadMediaFile(runtime)
    image = Path(str(temp_work_dir)) / "region.png"
    image.write_bytes(_make_png((64, 64)))

    full = await tool(ImageParams(path=str(image)))
    assert isinstance(full.output, list)
    region = await tool(
        ImageParams(
            path=str(image),
            region=Region(x=0, y=0, width=16, height=16),
        )
    )
    assert not region.is_error, region.message
    assert isinstance(region.output, list)
    # The full-image entry must not be served for a region crop.
    assert not (
        isinstance(region.output, str) and region.output.startswith("[read_image:")
    )
    # Exact region repeat hits the cache.
    region_again = await tool(
        ImageParams(
            path=str(image),
            region=Region(x=0, y=0, width=16, height=16),
        )
    )
    assert isinstance(region_again.output, str)
    assert region_again.output.startswith("[read_image: unchanged since turn ")


async def test_read_image_file_modification_and_explicit_invalidation(
    runtime, session, temp_work_dir
):
    _activate_context(runtime)
    tool = ReadMediaFile(runtime)
    image = Path(str(temp_work_dir)) / "changing.png"
    image.write_bytes(_make_png())

    first = await tool(ImageParams(path=str(image)))
    assert isinstance(first.output, list)
    cached = await tool(ImageParams(path=str(image)))
    assert isinstance(cached.output, str)

    # Rewriting the source file changes the fingerprint -> fresh media.
    image.write_bytes(_make_png(color=(10, 20, 30)))
    changed = await tool(ImageParams(path=str(image)))
    assert not changed.is_error, changed.message
    assert isinstance(changed.output, list)

    cached_again = await tool(ImageParams(path=str(image)))
    assert isinstance(cached_again.output, str)

    # The write-hook invalidation drops the entry even without a byte change.
    invalidate_result_dedup_path(session, image)
    after_invalidate = await tool(ImageParams(path=str(image)))
    assert not after_invalidate.is_error, after_invalidate.message
    assert isinstance(after_invalidate.output, list)


async def test_read_image_large_file_uses_sampled_fingerprint(
    runtime, session, temp_work_dir, monkeypatch: pytest.MonkeyPatch
):
    _activate_context(runtime)
    tool = ReadMediaFile(runtime)
    image = Path(str(temp_work_dir)) / "large.png"
    # Valid PNG header + trailing padding; with max_full_hash_bytes lowered
    # this exercises the head/middle/tail sample-hash path.
    data = _make_png() + b"\x00" * (200 * 1024)
    image.write_bytes(data)
    monkeypatch.setattr(read_media_module, "MAX_FULL_HASH_BYTES", 64 * 1024)

    first = await tool(ImageParams(path=str(image)))
    assert not first.is_error, first.message
    assert isinstance(first.output, list)

    second = await tool(ImageParams(path=str(image)))
    assert isinstance(second.output, str)
    assert second.output.startswith("[read_image: unchanged since turn ")

    # Mutating a byte inside the sampled tail window changes the fingerprint.
    mutated = bytearray(data)
    mutated[-10] = 0x42
    image.write_bytes(bytes(mutated))
    third = await tool(ImageParams(path=str(image)))
    assert not third.is_error, third.message
    assert isinstance(third.output, list)


async def test_read_image_info_only_after_full_read(runtime, session, temp_work_dir):
    _activate_context(runtime)
    tool = ReadMediaFile(runtime)
    image = Path(str(temp_work_dir)) / "info.png"
    image.write_bytes(_make_png((12, 10)))

    first = await tool(ImageParams(path=str(image)))
    assert isinstance(first.output, list)

    info = await tool(ImageParams(path=str(image), info_only=True))
    assert not info.is_error, info.message
    assert isinstance(info.output, str)
    assert "already loaded" in info.output
    assert "metadata" in info.output
    assert "force_reread=true" in info.output
    assert "Dimensions:" not in info.output

    forced = await tool(
        ImageParams(path=str(image), info_only=True, force_reread=True)
    )
    assert not forced.is_error, forced.message
    assert isinstance(forced.output, str)
    assert "Dimensions: 12x10" in forced.output


async def test_read_image_error_and_refused_format_not_cached(
    runtime, session, temp_work_dir
):
    _activate_context(runtime)
    tool = ReadMediaFile(runtime)

    missing = Path(str(temp_work_dir)) / "missing.png"
    first_error = await tool(ImageParams(path=str(missing)))
    second_error = await tool(ImageParams(path=str(missing)))
    assert first_error.is_error and second_error.is_error
    assert first_error.message == second_error.message

    text_file = Path(str(temp_work_dir)) / "notes.txt"
    text_file.write_text("hello", encoding="utf-8")
    text_error = await tool(ImageParams(path=str(text_file)))
    assert text_error.is_error

    refused = Path(str(temp_work_dir)) / "refused.avif"
    refused.write_bytes(
        b"\x00\x00\x00\x20ftypavif\x00\x00\x00\x00avif\x00\x00\x00\x00" + b"\x00" * 128
    )
    refused_1 = await tool(ImageParams(path=str(refused), auto_convert=False))
    refused_2 = await tool(ImageParams(path=str(refused), auto_convert=False))
    assert refused_1.is_error and refused_2.is_error
    assert refused_2.message == refused_1.message

    cache = get_result_dedup_cache(session)
    assert cache is not None
    assert cache.iter_namespace("read_image") == []


async def test_read_image_runtime_scope_isolation(runtime, session, temp_work_dir):
    _activate_context(runtime, turn="turn-a")
    image = Path(str(temp_work_dir)) / "shared.png"
    image.write_bytes(_make_png())

    tool_a = ReadMediaFile(runtime)
    first = await tool_a(ImageParams(path=str(image)))
    assert isinstance(first.output, list)
    hit_a = await tool_a(ImageParams(path=str(image)))
    assert isinstance(hit_a.output, str)

    other_runtime = copy.copy(runtime)
    _activate_context(other_runtime, turn="turn-b")
    tool_b = ReadMediaFile(other_runtime)
    # Distinct runtime scope sharing one Session must not reuse A's pointer.
    first_b = await tool_b(ImageParams(path=str(image)))
    assert not first_b.is_error, first_b.message
    assert isinstance(first_b.output, list)


async def test_read_image_history_rollback_and_cache_disabled(
    runtime, session, temp_work_dir
):
    context = _activate_context(runtime, history_len=3)
    tool = ReadMediaFile(runtime)
    image = Path(str(temp_work_dir)) / "rollback.png"
    image.write_bytes(_make_png())

    first = await tool(ImageParams(path=str(image)))
    assert isinstance(first.output, list)
    cached = await tool(ImageParams(path=str(image)))
    assert isinstance(cached.output, str)

    context.history = [object()]  # rollback below recorded history_len
    after_rollback = await tool(ImageParams(path=str(image)))
    assert not after_rollback.is_error, after_rollback.message
    assert isinstance(after_rollback.output, list)

    # read_cache_enabled=False disables dedup entirely.
    runtime.config.loop_control.read_cache_enabled = False
    again_1 = await tool(ImageParams(path=str(image)))
    again_2 = await tool(ImageParams(path=str(image)))
    assert isinstance(again_1.output, list)
    assert isinstance(again_2.output, list)


# ═══════════════════════════════════════════════════════════════════════════
# P1-1 — read_plan / write_plan / edit_plan
# ═══════════════════════════════════════════════════════════════════════════


@pytest.fixture
def plan_env(monkeypatch: pytest.MonkeyPatch, runtime, session, temp_work_dir):
    monkeypatch.setattr(note_mod, "_enable_plan", True)
    plan_path = Path(str(temp_work_dir)) / "plan.md"
    plan_path.write_text(
        "\n".join(f"line {i}" for i in range(1, 61)) + "\n",
        encoding="utf-8",
    )
    session.custom_data["plan_writing_path"] = plan_path
    _activate_context(runtime, turn="turn-plan", history_len=4)
    return plan_path


async def test_read_plan_dedup_hit_covering_and_force_reread(plan_env, runtime, session):
    reader = read_plan(session=session, runtime=runtime)

    first = await reader(ReadPlanParams(line_offset=1, n_lines=20))
    assert not first.is_error, first.message
    assert "line 1" in first.output

    second = await reader(ReadPlanParams(line_offset=1, n_lines=20))
    assert not second.is_error, second.message
    assert second.output.startswith("[unchanged since turn ")
    assert "force_reread=true" in second.output
    assert "line 1" not in second.output

    # Sub-range (lines 5-10) is covered by the cached 1-20 read.
    sub = await reader(ReadPlanParams(line_offset=5, n_lines=6))
    assert not sub.is_error, sub.message
    assert sub.output.startswith("[unchanged since turn ")
    assert "line 5" not in sub.output

    # A larger range is not covered -> real read.
    bigger = await reader(ReadPlanParams(line_offset=1, n_lines=40))
    assert not bigger.is_error, bigger.message
    assert not bigger.output.startswith("[unchanged since turn ")
    assert "line 40" in bigger.output

    # Tail covering: a cached `-10` tail covers a smaller `-5` tail.
    tail = await reader(ReadPlanParams(line_offset=-10, n_lines=100))
    assert not tail.is_error, tail.message
    assert "line 60" in tail.output
    tail_sub = await reader(ReadPlanParams(line_offset=-5, n_lines=100))
    assert tail_sub.output.startswith("[unchanged since turn ")

    forced = await reader(
        ReadPlanParams(line_offset=1, n_lines=20, force_reread=True)
    )
    assert not forced.is_error, forced.message
    assert not forced.output.startswith("[unchanged since turn ")
    assert "line 20" in forced.output

    after = await reader(ReadPlanParams(line_offset=1, n_lines=20))
    assert after.output.startswith("[unchanged since turn ")


async def test_read_plan_invalidated_by_write_and_edit_plan(plan_env, runtime, session):
    plan_path = plan_env
    reader = read_plan(session=session, runtime=runtime)

    first = await reader(ReadPlanParams())
    assert not first.is_error, first.message
    pointer = await reader(ReadPlanParams())
    assert pointer.output.startswith("[unchanged since turn ")
    read_cache = get_read_cache(session)
    assert read_cache is not None and read_cache.entries

    epoch_before_write = get_session_epoch(session, "workspace")
    writer = write_plan(session=session)
    written = await writer(WritePlanParams(content="brand new plan\nsecond line\n"))
    assert not written.is_error, written.message
    # write_plan explicitly drops the read cache and bumps the workspace epoch.
    assert read_cache.entries == {}
    assert get_session_epoch(session, "workspace") == epoch_before_write + 1
    after_write = await reader(ReadPlanParams())
    assert not after_write.is_error, after_write.message
    assert not after_write.output.startswith("[unchanged since turn ")
    assert "brand new plan" in after_write.output

    pointer_after_write = await reader(ReadPlanParams())
    assert pointer_after_write.output.startswith("[unchanged since turn ")
    assert read_cache.entries

    epoch_before_edit = get_session_epoch(session, "workspace")
    editor = edit_plan(session=session)
    edited = await editor(
        EditPlanParams(edit=Edit(old="brand new plan", new="edited plan"))
    )
    assert not edited.is_error, edited.message
    # edit_plan explicitly drops the read cache and bumps the workspace epoch.
    assert read_cache.entries == {}
    assert get_session_epoch(session, "workspace") == epoch_before_edit + 1
    after_edit = await reader(ReadPlanParams())
    assert not after_edit.is_error, after_edit.message
    assert not after_edit.output.startswith("[unchanged since turn ")
    assert "edited plan" in after_edit.output
    assert plan_path.read_text(encoding="utf-8").startswith("edited plan")


async def test_read_plan_force_reread_refreshes_history_len(
    plan_env, runtime, session
):
    context = runtime.soul._context
    reader = read_plan(session=session, runtime=runtime)

    context.history = [object(), object()]
    first = await reader(ReadPlanParams(line_offset=1, n_lines=10))
    assert not first.is_error, first.message
    assert not first.output.startswith("[unchanged since turn ")

    # Advance the context and force a re-read: history_len is refreshed to 3.
    context.history = [object(), object(), object()]
    forced = await reader(
        ReadPlanParams(line_offset=1, n_lines=10, force_reread=True)
    )
    assert not forced.is_error, forced.message
    assert not forced.output.startswith("[unchanged since turn ")

    # Rolling back to 2 (< 3) invalidates the refreshed entry; if force_reread
    # had not refreshed history_len, the original entry (2) would have hit.
    context.history = [object(), object()]
    after = await reader(ReadPlanParams(line_offset=1, n_lines=10))
    assert not after.is_error, after.message
    assert not after.output.startswith("[unchanged since turn ")


async def test_read_plan_cache_disabled(plan_env, runtime, session):
    runtime.config.loop_control.read_cache_enabled = False
    reader = read_plan(session=session, runtime=runtime)

    first = await reader(ReadPlanParams())
    second = await reader(ReadPlanParams())
    assert not first.is_error, first.message
    assert not second.is_error, second.message
    assert not second.output.startswith("[unchanged since turn ")
    assert "line 1" in second.output


# ═══════════════════════════════════════════════════════════════════════════
# P1-2 — code_intel
# ═══════════════════════════════════════════════════════════════════════════


def _write_code_repo(root: Path) -> None:
    (root / "mod.py").write_text(
        "def foo(x):\n"
        "    return x\n"
        "\n"
        "\n"
        "def bar():\n"
        "    return foo(1)\n",
        encoding="utf-8",
    )
    (root / "broken.py").write_text("def broken(:\n    pass\n", encoding="utf-8")


async def test_code_intel_outline_dedup_is_file_scoped(
    runtime, session, temp_work_dir
):
    _activate_context(runtime, turn="turn-ci")
    root = Path(str(temp_work_dir))
    _write_code_repo(root)
    tool = CodeIntelTool(runtime=runtime, session=session, enable_lsp=False)
    params = CodeIntelParams(action="outline", path="mod.py", token_budget=600)

    first = await tool(params)
    assert not first.is_error, first.message
    assert "def foo" in first.output

    second = await tool(params)
    assert not second.is_error, second.message
    assert second.output.startswith("[code_intel:outline: unchanged since turn ")
    assert "force_reread=true" in second.output
    assert "def foo" not in second.output

    # Outline is single-file pure static: an unrelated workspace mutation
    # (workspace epoch bump) must NOT invalidate it.
    bump_session_epoch(session, "workspace")
    third = await tool(params)
    assert third.output.startswith("[code_intel:outline: unchanged since turn ")

    # The explicit path invalidation hook drops the entry (canonical_path set).
    invalidate_result_dedup_path(session, root / "mod.py")
    after_invalidate = await tool(params)
    assert not after_invalidate.output.startswith("[code_intel:outline: unchanged")
    assert "def foo" in after_invalidate.output

    # Editing the outlined file changes its fingerprint -> fresh outline.
    (root / "mod.py").write_text(
        "def foo(x):\n"
        "    return x * 2\n"
        "\n"
        "\n"
        "def baz():\n"
        "    return 3\n",
        encoding="utf-8",
    )
    changed = await tool(params)
    assert not changed.is_error, changed.message
    assert not changed.output.startswith("[code_intel:outline: unchanged")
    assert "baz" in changed.output


async def test_code_intel_workspace_action_epoch_and_force_reread(
    runtime, session, temp_work_dir
):
    _activate_context(runtime, turn="turn-ci")
    root = Path(str(temp_work_dir))
    _write_code_repo(root)
    tool = CodeIntelTool(runtime=runtime, session=session, enable_lsp=False)
    params = CodeIntelParams(action="repo_map", token_budget=600)

    first = await tool(params)
    assert not first.is_error, first.message
    assert "mod.py" in first.output

    second = await tool(params)
    assert not second.is_error, second.message
    assert second.output.startswith("[code_intel:repo_map: unchanged since turn ")

    forced = await tool(
        CodeIntelParams(action="repo_map", token_budget=600, force_reread=True)
    )
    assert not forced.is_error, forced.message
    assert not forced.output.startswith("[code_intel:repo_map: unchanged")
    assert "mod.py" in forced.output

    refreshed = await tool(params)
    assert refreshed.output.startswith("[code_intel:repo_map: unchanged since turn ")

    # Workspace-level actions are invalidated by a workspace epoch bump.
    bump_session_epoch(session, "workspace")
    after_epoch = await tool(params)
    assert not after_epoch.output.startswith("[code_intel:repo_map: unchanged")
    assert "mod.py" in after_epoch.output


async def test_code_intel_diagnostics_invalidated_by_workspace_epoch(
    runtime, session, temp_work_dir
):
    _activate_context(runtime, turn="turn-ci")
    root = Path(str(temp_work_dir))
    _write_code_repo(root)
    tool = CodeIntelTool(runtime=runtime, session=session, enable_lsp=False)
    params = CodeIntelParams(action="diagnostics", path="broken.py")

    first = await tool(params)
    assert not first.is_error, first.message
    assert "broken.py:1:" in first.output

    second = await tool(params)
    assert not second.is_error, second.message
    assert second.output.startswith("[code_intel:diagnostics: unchanged since turn ")

    bump_session_epoch(session, "workspace")
    third = await tool(params)
    assert not third.is_error, third.message
    assert not third.output.startswith("[code_intel:diagnostics: unchanged")
    assert "broken.py:1:" in third.output


async def test_code_intel_error_not_cached(runtime, session, temp_work_dir):
    _activate_context(runtime, turn="turn-ci")
    root = Path(str(temp_work_dir))
    _write_code_repo(root)
    tool = CodeIntelTool(runtime=runtime, session=session, enable_lsp=False)
    missing = CodeIntelParams(action="outline", path="missing_file.py")

    first = await tool(missing)
    second = await tool(missing)
    assert first.is_error and second.is_error
    assert first.message == second.message

    cache = get_result_dedup_cache(session)
    assert cache is not None
    assert cache.iter_namespace("code_intel") == []


async def test_code_intel_runtime_scope_isolation(runtime, session, temp_work_dir):
    _activate_context(runtime, turn="turn-a")
    root = Path(str(temp_work_dir))
    _write_code_repo(root)
    params = CodeIntelParams(action="repo_map", token_budget=600)

    tool_a = CodeIntelTool(runtime=runtime, session=session, enable_lsp=False)
    first = await tool_a(params)
    assert "mod.py" in first.output
    hit_a = await tool_a(params)
    assert hit_a.output.startswith("[code_intel:repo_map: unchanged since turn ")

    other_runtime = copy.copy(runtime)
    _activate_context(other_runtime, turn="turn-b")
    tool_b = CodeIntelTool(runtime=other_runtime, session=session, enable_lsp=False)
    first_b = await tool_b(params)
    assert not first_b.is_error, first_b.message
    assert not first_b.output.startswith("[code_intel:repo_map: unchanged")
    assert "mod.py" in first_b.output


# ═══════════════════════════════════════════════════════════════════════════
# P1-3 — fetch_url
# ═══════════════════════════════════════════════════════════════════════════


def _fetch_runtime(
    session,
    *,
    ttl: float | None = None,
    history_len: int = 3,
    enabled: bool = True,
) -> tuple[SimpleNamespace, SimpleNamespace]:
    loop_control = SimpleNamespace(read_cache_enabled=enabled)
    if ttl is not None:
        loop_control.web_dedup_ttl_seconds = ttl
    context = SimpleNamespace(history=[object() for _ in range(history_len)])
    soul = SimpleNamespace(_current_turn_id="turn-fetch", _context=context)
    runtime = SimpleNamespace(
        session=session,
        soul=soul,
        role="root",
        config=SimpleNamespace(loop_control=loop_control),
    )
    return runtime, context


async def test_fetch_url_dedup_hit_skips_network(
    monkeypatch: pytest.MonkeyPatch, session
):
    calls: list[str] = []

    async def fake_fetch(url: str) -> str:
        calls.append(url)
        return "# Title\n" + ("body line\n" * 20)

    monkeypatch.setattr(fetch_module, "fetch_to_markdown", fake_fetch)
    runtime, _ = _fetch_runtime(session)
    tool = fetch_url(runtime)

    first = await tool(FetchParams(url="https://example.com/page"))
    assert not first.is_error, first.message
    assert "body line" in first.output

    second = await tool(FetchParams(url="https://example.com/page"))
    assert not second.is_error, second.message
    assert second.output.startswith("[fetch_url: already fetched since turn ")
    assert "already in context" in second.output
    assert "force_reread=true" in second.output
    assert "s ago" in second.output
    assert "body line" not in second.output
    assert calls == ["https://example.com/page"]


async def test_fetch_url_ttl_expiration_refetches(
    monkeypatch: pytest.MonkeyPatch, session
):
    calls: list[str] = []

    async def fake_fetch(url: str) -> str:
        calls.append(url)
        return f"payload {len(calls)}\n"

    monkeypatch.setattr(fetch_module, "fetch_to_markdown", fake_fetch)
    runtime, _ = _fetch_runtime(session, ttl=0.05)
    tool = fetch_url(runtime)

    first = await tool(FetchParams(url="https://example.com/ttl"))
    assert "payload 1" in first.output
    await asyncio.sleep(0.1)
    second = await tool(FetchParams(url="https://example.com/ttl"))
    assert not second.output.startswith("[fetch_url: already fetched")
    assert "payload 2" in second.output
    assert len(calls) == 2


async def test_fetch_url_force_reread_refetches_and_refreshes(
    monkeypatch: pytest.MonkeyPatch, session
):
    calls: list[str] = []

    async def fake_fetch(url: str) -> str:
        calls.append(url)
        return f"payload {len(calls)}\n"

    monkeypatch.setattr(fetch_module, "fetch_to_markdown", fake_fetch)
    runtime, _ = _fetch_runtime(session)
    tool = fetch_url(runtime)

    first = await tool(FetchParams(url="https://example.com/force"))
    assert "payload 1" in first.output
    second = await tool(FetchParams(url="https://example.com/force"))
    assert second.output.startswith("[fetch_url: already fetched")

    forced = await tool(
        FetchParams(url="https://example.com/force", force_reread=True)
    )
    assert not forced.output.startswith("[fetch_url: already fetched")
    assert "payload 2" in forced.output
    assert len(calls) == 2

    after = await tool(FetchParams(url="https://example.com/force"))
    assert after.output.startswith("[fetch_url: already fetched")
    assert len(calls) == 2


async def test_fetch_url_url_normalization(
    monkeypatch: pytest.MonkeyPatch, session
):
    calls: list[str] = []

    async def fake_fetch(url: str) -> str:
        calls.append(url)
        return "normalized body\n"

    monkeypatch.setattr(fetch_module, "fetch_to_markdown", fake_fetch)
    runtime, _ = _fetch_runtime(session)
    tool = fetch_url(runtime)

    first = await tool(FetchParams(url="HTTPS://Example.COM:443/page?a=1#frag"))
    assert not first.is_error, first.message
    second = await tool(FetchParams(url="https://example.com/page?a=1"))
    assert second.output.startswith("[fetch_url: already fetched")
    assert len(calls) == 1

    # Fragment-only difference also hits.
    third = await tool(FetchParams(url="https://example.com/page?a=1#other"))
    assert third.output.startswith("[fetch_url: already fetched")
    assert len(calls) == 1

    # Default HTTP port is stripped too.
    fourth = await tool(FetchParams(url="http://EXAMPLE.com:80/x?q=1#f"))
    assert not fourth.output.startswith("[fetch_url: already fetched")
    fifth = await tool(FetchParams(url="http://example.com/x?q=1"))
    assert fifth.output.startswith("[fetch_url: already fetched")
    assert len(calls) == 2

    # A non-default port stays part of the key.
    sixth = await tool(FetchParams(url="https://example.com:8443/page?a=1"))
    assert not sixth.output.startswith("[fetch_url: already fetched")
    assert len(calls) == 3


async def test_fetch_url_output_path_always_writes_and_reuses_bytes(
    monkeypatch: pytest.MonkeyPatch, session, tmp_path: Path
):
    calls: list[str] = []

    async def fake_fetch(url: str) -> str:
        calls.append(url)
        return "# Saved\n\ncontent\n"

    monkeypatch.setattr(fetch_module, "fetch_to_markdown", fake_fetch)
    runtime, _ = _fetch_runtime(session)
    tool = fetch_url(runtime)
    target = tmp_path / "nested" / "out.md"
    url = "https://example.com/doc"

    first = await tool(FetchParams(url=url, output_path=str(target)))
    assert not first.is_error, first.message
    assert target.read_text(encoding="utf-8") == "# Saved\n\ncontent\n"
    assert len(calls) == 1

    # Even with cached bytes, output_path must write the file again; it reuses
    # the cached markdown without a second network fetch.
    target.unlink()
    second = await tool(FetchParams(url=url, output_path=str(target)))
    assert not second.is_error, second.message
    assert target.read_text(encoding="utf-8") == "# Saved\n\ncontent\n"
    assert "Content saved to" in second.output
    assert len(calls) == 1

    # force_reread on output_path refetches and refreshes the byte cache.
    forced = await tool(
        FetchParams(url=url, output_path=str(target), force_reread=True)
    )
    assert not forced.is_error, forced.message
    assert target.read_text(encoding="utf-8") == "# Saved\n\ncontent\n"
    assert len(calls) == 2

    # The output_path receipt does not put content into context, so a later
    # no-output_path call must still fetch and return the content.
    content = await tool(FetchParams(url=url))
    assert not content.output.startswith("[fetch_url: already fetched")
    assert "content" in content.output
    assert len(calls) == 3


async def test_fetch_url_failed_fetch_not_cached(
    monkeypatch: pytest.MonkeyPatch, session
):
    calls: list[str] = []

    async def flaky_fetch(url: str) -> str:
        calls.append(url)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return "recovered body\n"

    monkeypatch.setattr(fetch_module, "fetch_to_markdown", flaky_fetch)
    runtime, _ = _fetch_runtime(session)
    tool = fetch_url(runtime)
    url = "https://example.com/fail"

    failed = await tool(FetchParams(url=url))
    assert failed.is_error
    cache = get_result_dedup_cache(session)
    assert cache is not None
    assert cache.iter_namespace("fetch_url") == []
    assert cache.iter_namespace("fetch_url_bytes") == []

    recovered = await tool(FetchParams(url=url))
    assert not recovered.is_error, recovered.message
    assert "recovered body" in recovered.output
    assert len(calls) == 2


async def test_fetch_url_history_rollback_refetches(
    monkeypatch: pytest.MonkeyPatch, session
):
    calls: list[str] = []

    async def fake_fetch(url: str) -> str:
        calls.append(url)
        return f"payload {len(calls)}\n"

    monkeypatch.setattr(fetch_module, "fetch_to_markdown", fake_fetch)
    runtime, context = _fetch_runtime(session, history_len=3)
    tool = fetch_url(runtime)
    url = "https://example.com/rollback"

    first = await tool(FetchParams(url=url))
    assert "payload 1" in first.output
    second = await tool(FetchParams(url=url))
    assert second.output.startswith("[fetch_url: already fetched")

    context.history = [object()]  # rollback below recorded history_len
    after = await tool(FetchParams(url=url))
    assert not after.output.startswith("[fetch_url: already fetched")
    assert "payload 2" in after.output
    assert len(calls) == 2


# ═══════════════════════════════════════════════════════════════════════════
# Toolset dependency injection compatibility
# ═══════════════════════════════════════════════════════════════════════════


def test_read_plan_and_fetch_url_accept_toolset_runtime_injection(
    monkeypatch: pytest.MonkeyPatch, runtime, session
):
    from kimi_cli.session import Session
    from kimi_cli.soul.agent import Runtime
    from kimi_cli.soul.toolset import KimiToolset

    monkeypatch.setattr(note_mod, "_enable_plan", True)
    plan_path = Path(str(session.work_dir)) / "injected_plan.md"
    session.custom_data["plan_writing_path"] = plan_path

    reader = KimiToolset._load_tool(
        "kimi_cli.tools.note:read_plan",
        {Runtime: runtime, Session: session},
    )
    assert reader is not None
    assert reader._runtime is runtime  # type: ignore[attr-defined]

    reader_without_runtime = KimiToolset._load_tool(
        "kimi_cli.tools.note:read_plan",
        {Session: session},
    )
    assert reader_without_runtime is not None
    assert reader_without_runtime._runtime is None  # type: ignore[attr-defined]

    fetcher = KimiToolset._load_tool(
        "kimi_cli.tools.web.kimix_fetch:fetch_url",
        {Runtime: runtime},
    )
    assert fetcher is not None
    assert fetcher._runtime is runtime  # type: ignore[attr-defined]

    # Zero-arg construction is still supported by tests / embedders.
    assert fetch_url()._runtime is None  # type: ignore[attr-defined]
    # Force-reread is accepted through dict validation (Pydantic extras) too.
    validated = FetchParams.model_validate(
        {"url": "https://example.com", "force_reread": True}
    )
    assert validated.force_reread is True
    assert set(FetchParams.model_fields) == {"url", "output_path"}
    assert "force_reread" not in FetchParams.model_json_schema()["properties"]
