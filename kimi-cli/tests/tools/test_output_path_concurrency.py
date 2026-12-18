"""Concurrency tests for tool output_path exporters."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from kaos.path import KaosPath
from kimi_cli.tools.background import (
    FinishedTask,
    TaskOutput,
    TaskOutputParams,
    _export_output_path,
)
from kimi_cli.tools.background.utils import record_finished_task
from kimi_cli.tools.file.write import Params as WriteParams
from kimi_cli.tools.file.write import WriteFile
from kimi_cli.tools.py import Params as PyParams
from kimi_cli.tools.py import python as PythonTool
from kimi_cli.tools.web import kimix_fetch as kf


async def test_export_output_path_concurrent_atomic(tmp_path: Path) -> None:
    out = tmp_path / "result.txt"
    texts = [(f"payload-{i}-" * 4000 + "\n") for i in range(4)]
    results = await asyncio.wait_for(
        asyncio.gather(*[_export_output_path(str(out), t) for t in texts]),
        timeout=15,
    )
    expected_display = str(out).replace("\\", "/")
    assert results == [expected_display] * 4
    assert out.read_text(encoding="utf-8") in texts
    assert [e.name for e in tmp_path.iterdir()] == ["result.txt"]


async def test_export_output_path_serializes_with_write(
    write_file_tool: WriteFile, temp_work_dir: KaosPath
) -> None:
    path = temp_work_dir / "shared.txt"
    write_payload = "W" * 60000
    export_payload = "E" * 60000
    r_write, r_export = await asyncio.wait_for(
        asyncio.gather(
            write_file_tool(WriteParams(path=str(path), content=write_payload)),
            _export_output_path(str(path), export_payload),
        ),
        timeout=15,
    )
    assert not r_write.is_error, r_write.message
    assert await path.read_text(encoding="utf-8") in (write_payload, export_payload)


async def test_job_output_output_path_concurrent(tmp_path: Path) -> None:
    session = MagicMock()
    session.custom_data = {}
    session.dir = tmp_path / ".kimi" / "sessions" / "test"
    session.dir.mkdir(parents=True, exist_ok=True)
    output = "X" * 20000
    record_finished_task(
        session,
        FinishedTask(
            task_id="bash_1",
            output=output,
            processed=output,
            message="",
            success=True,
            exit_code=0,
            elapsed=0.1,
        ),
    )
    tool = TaskOutput(session)
    out = tmp_path / "job.txt"
    results = await asyncio.gather(
        tool(TaskOutputParams(job_id="bash_1", output_path=str(out))),
        tool(TaskOutputParams(job_id="bash_1", output_path=str(out))),
    )
    assert all(not r.is_error for r in results)
    assert out.read_text(encoding="utf-8") == output


async def test_python_output_path_concurrent(tmp_path: Path) -> None:
    session = MagicMock()
    session.custom_data = {}
    session.dir = tmp_path / ".kimi" / "sessions" / "test"
    session.dir.mkdir(parents=True, exist_ok=True)
    tool = PythonTool(session=session)
    out = tmp_path / "py_out.txt"
    r1, r2 = await asyncio.wait_for(
        asyncio.gather(
            tool(
                PyParams(
                    code='print("A" * 50000)',
                    timeout=30,
                    output_path=str(out),
                )
            ),
            tool(
                PyParams(
                    code='print("B" * 50000)',
                    timeout=30,
                    output_path=str(out),
                )
            ),
        ),
        timeout=60,
    )
    assert not r1.is_error, r1.message
    assert not r2.is_error, r2.message
    final = out.read_text(encoding="utf-8").strip()
    assert final in ("A" * 50000, "B" * 50000)


async def test_fetch_url_output_path_concurrent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payloads = {
        "u1": "# One\n" + "a" * 40000,
        "u2": "# Two\n" + "b" * 40000,
    }

    async def fake_fetch(url: str) -> str:
        return payloads[url]

    monkeypatch.setattr(kf, "fetch_to_markdown", fake_fetch)
    tool = kf.fetch_url()
    out = tmp_path / "page.md"
    r1, r2 = await asyncio.wait_for(
        asyncio.gather(
            tool(kf.Params(url="u1", output_path=str(out))),
            tool(kf.Params(url="u2", output_path=str(out))),
        ),
        timeout=15,
    )
    assert not r1.is_error, r1.message
    assert not r2.is_error, r2.message
    assert out.read_text(encoding="utf-8") in set(payloads.values())
    assert [e.name for e in tmp_path.iterdir()] == ["page.md"]
