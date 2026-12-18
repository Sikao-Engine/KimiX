"""Tests for canonical path lock keys."""

from __future__ import annotations

import os

import pytest

from kaos.path import KaosPath
from kimi_cli.tools.concurrency import canonical_file_key, file_lock_keys
from kimi_cli.tools.file.utils import resolve_vfs
from kimi_cli.utils.path import kaos_path_from_tool_input
from kimi_cli.vfs import VFS


def test_relative_and_absolute_map_to_same_key(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    rel = canonical_file_key("sub/x.txt")
    absolute = canonical_file_key(tmp_path / "sub" / "x.txt")
    assert rel == absolute
    assert rel.startswith("file:")


def test_base_resolves_relative_path(tmp_path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    rel = canonical_file_key("a.txt", base=work)
    assert rel == canonical_file_key(work / "a.txt")


def test_case_variants_normalized(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(os.path, "normcase", lambda s: s.lower())
    a = canonical_file_key(tmp_path / "Foo.txt")
    b = canonical_file_key(str(tmp_path).replace("\\", "/").lower() + "/foo.txt")
    assert a == b


def test_windows_case_variants_real(tmp_path) -> None:
    if os.name != "nt":
        pytest.skip("case-insensitive path semantics are Windows-only")
    a = canonical_file_key(tmp_path / "Foo.txt")
    b = canonical_file_key(str(tmp_path).lower().replace("\\", "/") + "/foo.txt")
    assert a == b


def test_symlink_maps_to_target_key(tmp_path) -> None:
    target = tmp_path / "real.txt"
    target.write_text("x", encoding="utf-8")
    link = tmp_path / "link.txt"
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    assert canonical_file_key(link) == canonical_file_key(target)


def test_missing_file_under_symlinked_dir(tmp_path) -> None:
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_dir = tmp_path / "link"
    try:
        os.symlink(real_dir, link_dir, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    assert canonical_file_key(link_dir / "new.txt") == canonical_file_key(real_dir / "new.txt")


def test_write_path_aliases_and_work_dir(tmp_path) -> None:
    from kimi_cli.tools.file.write import Params as WriteParams

    work_dir = KaosPath(str(tmp_path))
    by_file_path = WriteParams(file_path="a.txt", content="x")
    by_path = WriteParams(path="a.txt", content="x")
    assert by_file_path.file_path == by_path.file_path

    key_relative = canonical_file_key(by_file_path.file_path, base=work_dir)
    key_absolute = canonical_file_key(kaos_path_from_tool_input("a.txt", work_dir))
    assert key_relative == key_absolute
    assert file_lock_keys(kaos_path_from_tool_input("a.txt", work_dir), tmp_path / "a.txt") == (
        key_absolute,
    )


async def test_vfs_logical_and_physical_keys(tmp_path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (work / "a.txt").write_text("x", encoding="utf-8")
    virtual = tmp_path / "virtual"
    virtual.mkdir()
    vfs = VFS(virtual, work)

    work_dir = KaosPath(str(work))
    logical = kaos_path_from_tool_input("a.txt", work_dir)
    resolved = await resolve_vfs("a.txt", vfs, for_write=True, work_dir=work_dir)
    assert str(resolved) != str(logical)

    keys = file_lock_keys(logical, resolved)
    assert canonical_file_key(logical) in keys
    assert canonical_file_key(resolved) in keys
    assert len(keys) == len(set(keys)) == 2
    assert list(keys) == sorted(keys)

    # Another session spelling the same logical path shares the logical key.
    other_logical = kaos_path_from_tool_input(str(work / "a.txt"), work_dir)
    assert canonical_file_key(other_logical) == canonical_file_key(logical)
