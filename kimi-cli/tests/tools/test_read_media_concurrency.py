"""Concurrency tests for read_image auto-conversion."""

from __future__ import annotations

import asyncio
from io import BytesIO
from pathlib import Path

import pytest

from kaos.path import KaosPath

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from kimi_cli.tools.file.read_media import Params, ReadMediaFile  # noqa: E402


def _make_bmp_bytes() -> bytes:
    img = Image.new("RGB", (8, 8), color=(10, 20, 30))
    buf = BytesIO()
    img.save(buf, format="BMP")
    return buf.getvalue()


async def test_concurrent_conversion_publishes_complete_png(
    read_media_file_tool: ReadMediaFile, temp_work_dir: KaosPath
) -> None:
    src = temp_work_dir / "unsupported.bmp"
    await src.write_bytes(_make_bmp_bytes())
    converted = Path(str(src) + ".converted.png")

    r1, r2 = await asyncio.wait_for(
        asyncio.gather(
            read_media_file_tool(Params(path=str(src))),
            read_media_file_tool(Params(path=str(src))),
        ),
        timeout=20,
    )
    assert not r1.is_error, r1.message
    assert not r2.is_error, r2.message
    assert converted.exists()
    data = converted.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(BytesIO(data)) as img:
        img.load()
        assert img.size == (8, 8)
    # No temp siblings left behind.
    leftovers = [e.name for e in converted.parent.iterdir() if e.name.endswith(".tmp")]
    assert leftovers == []
