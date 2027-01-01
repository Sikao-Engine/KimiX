"""Cross-platform encoding improvements tests (improve_plan.md §2.3 / Domain 2 P1+P2).

Covers:
- Unified byte detection/decoding and format-preserving encoding helpers.
- BOM-less UTF-16LE/BE stream decoding in ``SmartStreamDecoder``.
- ``read`` / ``write`` / ``edit`` / ``apply_patch`` / ``grep_local`` format fidelity.
- ``PythonTool._build_env`` UTF-8 IO flags and PTC launcher stream reconfiguration.
- Bash subprocess locale / ``PYTHONIOENCODING`` environment strategy.
"""

from __future__ import annotations

import ast
import codecs
import os
import random
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest
from kaos.path import KaosPath

from kimi_cli.session import Session
from kimi_cli.soul.agent import Runtime
from kimi_cli.soul.approval import Approval
from kimi_cli.tools.common import (
    SmartStreamDecoder,
    TextEncodingInfo,
    _detect_bomless_utf16,
    detect_and_decode_bytes,
    detect_file_encoding_info,
    detect_newline_style,
    encode_text_preserving_format,
    read_text_auto_encoding,
)
from kimi_cli.tools.file.apply_patch import ApplyPatch
from kimi_cli.tools.file.apply_patch import Params as ApplyPatchParams
from kimi_cli.tools.file.edit.params import EditParams
from kimi_cli.tools.file.grep_local import _read_file_text
from kimi_cli.tools.file.read import Params as ReadParams
from kimi_cli.tools.file.write import Params as WriteParams
from kimi_cli.tools.py import Params as PythonParams
from kimi_cli.tools.py import python as PythonTool
from kimi_cli.tools.py.ptc_runtime import build_ptc_launcher_source
from kimi_cli.utils.diff import format_unified_diff
from tests.conftest import tool_call_context

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _bom_for(encoding: str) -> bytes:
    return {
        "utf-8": codecs.BOM_UTF8,
        "utf-16-le": codecs.BOM_UTF16_LE,
        "utf-16-be": codecs.BOM_UTF16_BE,
        "utf-32-le": codecs.BOM_UTF32_LE,
        "utf-32-be": codecs.BOM_UTF32_BE,
    }[encoding]


def _raw(text: str, encoding: str, has_bom: bool, newline: str | None = None) -> bytes:
    return encode_text_preserving_format(text, encoding, has_bom, newline)


def _sample_text(nl: str) -> str:
    return nl.join(
        [
            "第一行 alpha 123",
            "第二行 beta café",
            "third line 456",
            "",
        ]
    )


def _output_text(result: Any) -> str:
    out = result.output
    if isinstance(out, str):
        return out
    if isinstance(out, list):
        return "".join(
            item.get("text", "") if isinstance(item, dict) else str(item) for item in out
        )
    return str(out or "")


# ---------------------------------------------------------------------------
# 1. detect_and_decode_bytes / encode_text_preserving_format / newline style
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("encoding", "has_bom", "bom"),
    [
        ("utf-8", False, b""),
        ("utf-8", True, codecs.BOM_UTF8),
        ("utf-16-le", True, codecs.BOM_UTF16_LE),
        ("utf-16-le", False, b""),
        ("utf-16-be", True, codecs.BOM_UTF16_BE),
        ("utf-16-be", False, b""),
        ("utf-32-le", True, codecs.BOM_UTF32_LE),
        ("utf-32-be", True, codecs.BOM_UTF32_BE),
    ],
)
@pytest.mark.parametrize("nl", ["\r\n", "\n"])
def test_detect_and_decode_unicode_round_trip(
    encoding: str, has_bom: bool, bom: bytes, nl: str
) -> None:
    text = _sample_text(nl)
    raw = bom + text.encode(encoding)

    res = detect_and_decode_bytes(raw)
    assert isinstance(res, tuple) and len(res) == 3
    decoded, enc, got_bom = res
    assert decoded == text
    assert enc == encoding
    assert got_bom is has_bom

    # Valid Python codec name always returned
    codecs.lookup(enc)

    # Re-encoding with preserved format reproduces original bytes exactly.
    assert encode_text_preserving_format(decoded, enc, got_bom, None) == raw
    assert encode_text_preserving_format(decoded, enc, got_bom, nl) == raw


def test_gbk_cp936_detection_and_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("kimi_cli.tools.common._local_ansi_codepage", lambda: "cp936")
    for nl in ("\r\n", "\n"):
        text = f"中文文件第一行{nl}中文第二行 with ASCII{nl}"
        raw = text.encode("gbk")
        decoded, enc, has_bom = detect_and_decode_bytes(raw)
        assert decoded == text
        assert enc == "cp936"
        assert has_bom is False
        assert encode_text_preserving_format(decoded, enc, has_bom, nl) == raw


def test_gbk_detection_without_local_ansi_uses_lossless_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("kimi_cli.tools.common._local_ansi_codepage", lambda: None)
    text = "这是一个中文文本文件，包含多行中文内容以及 ASCII 单词 12345。\n" * 2
    raw = text.encode("gbk")
    decoded, enc, has_bom = detect_and_decode_bytes(raw)
    assert has_bom is False
    assert decoded == text
    # Re-encoding must reproduce the exact original bytes losslessly.
    assert encode_text_preserving_format(decoded, enc, has_bom, None) == raw


def test_lossy_utf8_fallback_reports_lossy_and_valid_codec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("kimi_cli.tools.common._local_ansi_codepage", lambda: None)
    raw = b"valid ascii then bad byte \xff\xfe\x80 tail\nmore text\n"
    info = detect_file_encoding_info(raw)
    assert isinstance(info, TextEncodingInfo)
    assert info.lossy is True
    assert info.encoding == "utf-8"
    decoded, enc, has_bom = detect_and_decode_bytes(raw)
    assert (decoded, enc, has_bom) == (info.text, info.encoding, False)
    # Encoding back must not raise and must emit UTF-8 replacement bytes.
    encoded = encode_text_preserving_format(decoded, enc, has_bom)
    assert b"\xef\xbf\xbd" in encoded
    # Explicit utf-8-replace alias is also accepted by the encoder helper.
    assert encode_text_preserving_format("\ufffd", "utf-8-replace", False) == b"\xef\xbf\xbd"


def test_encode_text_preserving_format_never_doubles_bom_and_normalizes_newlines() -> None:
    text = "\ufeffa\nb\r\nc\rd"
    out = encode_text_preserving_format(text, "utf-8", True, "\r\n")
    assert out == codecs.BOM_UTF8 + b"a\r\nb\r\nc\r\nd"
    # No BOM requested and none added.
    assert encode_text_preserving_format("a\nb", "utf-8", False, "\r\n") == b"a\r\nb"
    assert encode_text_preserving_format("a\r\nb", "utf-16-le", True, "\n") == (
        codecs.BOM_UTF16_LE + "a\nb".encode("utf-16-le")
    )
    # Strict encoding raises for unrepresentable characters rather than corrupting.
    with pytest.raises(UnicodeEncodeError):
        encode_text_preserving_format("emoji 🚀", "cp936", False)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a\r\nb\r\n", "\r\n"),
        ("a\nb\n", "\n"),
        ("a\rb\r", "\r"),
        ("a\r\nb\nc\r\n", "\r\n"),
        ("a\nb\nc\r\nd", "\n"),
        ("no newline", "\n"),
        ("", "\n"),
    ],
)
def test_detect_newline_style(text: str, expected: str) -> None:
    assert detect_newline_style(text) == expected


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(b"\x00" * 256, id="all-zero"),
        pytest.param(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + bytes(range(1, 120)), id="png"),
        pytest.param(b"PK\x03\x04\x14\x00\x00\x00\x08\x00" + bytes(range(1, 120)), id="zip"),
        pytest.param(b"\x7fELF\x02\x01\x01\x00" + bytes(range(8, 128)), id="elf"),
        pytest.param(bytes(range(256)) * 4, id="sequential-bytes"),
        pytest.param(
            bytes(((i * 73) ^ (i >> 3)) & 0xFF for i in range(2048)),
            id="pseudo-random-bytes",
        ),
    ],
)
def test_binary_data_not_misclassified_as_utf16(raw: bytes) -> None:
    assert _detect_bomless_utf16(raw) is None
    assert _detect_bomless_utf16(raw, min_bytes=8) is None
    assert detect_file_encoding_info(raw).encoding not in (
        "utf-16-le",
        "utf-16-be",
        "utf-32-le",
        "utf-32-be",
    )


def test_detect_bomless_utf16_min_length_thresholds() -> None:
    short_u16 = "abcd".encode("utf-16-le")  # 8 bytes
    assert _detect_bomless_utf16(short_u16, min_bytes=16) is None
    assert _detect_bomless_utf16(short_u16, min_bytes=8) == "utf-16-le"
    assert _detect_bomless_utf16(b"abcd\x00", min_bytes=8) is None  # odd length < 8 even


def test_read_text_auto_encoding_handles_bomless_utf16(tmp_path: Path) -> None:
    p = tmp_path / "bomless.ps1"
    text = "Write-Host 'hello world 123'\nWrite-Host 'done'\n"
    p.write_bytes(text.encode("utf-16-le"))
    assert read_text_auto_encoding(p) == text


# ---------------------------------------------------------------------------
# 2. SmartStreamDecoder BOM-less UTF-16 and non-delay guarantees
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("encoding", ["utf-16-le", "utf-16-be"])
@pytest.mark.parametrize("chunk_size", [1, 2, 3, 5, 7, 15, 16, 17, 64])
def test_smart_stream_decoder_bomless_utf16_chunked(
    encoding: str, chunk_size: int
) -> None:
    text = "alpha beta gamma 123\n第二行 mixed ASCII text 456\nthird line café\n"
    raw = text.encode(encoding)
    dec = SmartStreamDecoder()
    parts = [dec.decode(raw[i : i + chunk_size]) for i in range(0, len(raw), chunk_size)]
    parts.append(dec.decode(b"", final=True))
    assert "".join(parts) == text


@pytest.mark.parametrize("encoding", ["utf-16-le", "utf-16-be"])
def test_smart_stream_decoder_bomless_utf16_random_splits(
    encoding: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("kimi_cli.tools.common._local_ansi_codepage", lambda: None)
    text = "0123456789abcdef\nstream without bom 中文混合\nlast line with trailing newline\n"
    raw = text.encode(encoding)
    rng = random.Random(1234)
    for _ in range(5):
        dec = SmartStreamDecoder()
        out: list[str] = []
        pos = 0
        while pos < len(raw):
            step = rng.randint(1, 23)
            out.append(dec.decode(raw[pos : pos + step]))
            pos += step
        out.append(dec.decode(b"", final=True))
        assert "".join(out) == text


def test_smart_stream_decoder_short_lines_and_binary_not_delayed() -> None:
    dec = SmartStreamDecoder()
    assert dec.decode(b"ok\n") == "ok\n"
    assert dec.decode(b"next\n") == "next\n"
    assert dec.decode(b"", final=True) == ""

    # Binary streams with NULs must not be misclassified as UTF-16.
    for blob in (b"\x00" * 64, bytes(range(256))):
        dec_bin = SmartStreamDecoder()
        _ = dec_bin.decode(blob[:10])
        out = dec_bin.decode(blob[10:], final=True)
        assert dec_bin._inc_decoder is None  # no UTF-16 incremental decoder selected
        assert out != ""


# ---------------------------------------------------------------------------
# 3. read tool decoding & binary handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("encoding", "has_bom"),
    [
        ("utf-8", False),
        ("utf-8", True),
        ("utf-16-le", True),
        ("utf-16-le", False),
        ("utf-16-be", True),
        ("utf-16-be", False),
        ("utf-32-le", True),
    ],
)
async def test_read_tool_decodes_unicode_formats(
    read_file_tool: Any,
    temp_work_dir: KaosPath,
    encoding: str,
    has_bom: bool,
) -> None:
    root = Path(str(temp_work_dir))
    p = root / "doc.txt"
    text = "alpha marker line\r\n中文第二行 beta\r\nthird line\r\n"
    raw = _raw(text, encoding, has_bom)
    p.write_bytes(raw)

    result = await read_file_tool(ReadParams(path=str(p)))
    assert not result.is_error, result.message
    out = _output_text(result)
    assert "alpha marker line" in out
    assert "中文第二行 beta" in out
    assert "third line" in out
    assert "\x00" not in out
    assert "\ufffd" not in out
    assert result.message == ""
    if encoding == "utf-8":
        # Normal UTF-8 (with or without BOM) has no non-UTF-8 encoding note.
        assert "encoding:" not in out
        assert "\ufeff" not in out
    else:
        assert "encoding:" in out and encoding in out


async def test_read_tool_decodes_gbk_and_preserves_utf8_exact_output(
    read_file_tool: Any,
    temp_work_dir: KaosPath,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("kimi_cli.tools.common._local_ansi_codepage", lambda: "cp936")
    root = Path(str(temp_work_dir))
    gbk_file = root / "gbk.txt"
    gbk_file.write_bytes("中文标题\r\n第二行内容\r\n".encode("gbk"))
    res = await read_file_tool(ReadParams(path=str(gbk_file)))
    assert not res.is_error, res.message
    out = _output_text(res)
    assert "中文标题" in out and "第二行内容" in out
    assert "\ufffd" not in out

    utf8_file = root / "plain_utf8.txt"
    utf8_file.write_bytes(b"hello world\nsecond line\n")
    res_utf8 = await read_file_tool(
        ReadParams(path=str(utf8_file), show_line_numbers=False)
    )
    assert not res_utf8.is_error
    assert _output_text(res_utf8) == "Read file plain_utf8.txt, lines 1-2\nhello world\nsecond line"
    assert "encoding:" not in res_utf8.message and "encoding:" not in res_utf8.output


async def test_read_tool_still_rejects_real_binary(
    read_file_tool: Any, temp_work_dir: KaosPath
) -> None:
    root = Path(str(temp_work_dir))
    b = root / "blob.bin"
    b.write_bytes(bytes(range(256)))
    res = await read_file_tool(ReadParams(path=str(b)))
    assert res.is_error
    assert "not readable" in res.message.lower() or "unknown" in res.message.lower()


async def test_read_tool_archive_members_encodings(
    read_file_tool: Any, temp_work_dir: KaosPath, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("kimi_cli.tools.common._local_ansi_codepage", lambda: "cp936")
    root = Path(str(temp_work_dir))
    zpath = root / "mixed.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("u16.txt", codecs.BOM_UTF16_LE + "成员内容甲\n第二行\n".encode("utf-16-le"))
        zf.writestr("gbk.txt", "压缩包中文内容\n第二行\n".encode("gbk"))
        zf.writestr("bin.dat", b"\x00\x01\x02\xffbinary")

    for member, needle in (
        ("u16.txt", "成员内容甲"),
        ("gbk.txt", "压缩包中文内容"),
    ):
        res = await read_file_tool(
            ReadParams(path=str(zpath), archive_member=member)
        )
        assert not res.is_error, res.message
        assert needle in _output_text(res)

    res_bin = await read_file_tool(
        ReadParams(path=str(zpath), archive_member="bin.dat")
    )
    assert "Binary archive member" in res_bin.message or "binary" in _output_text(res_bin).lower()


# ---------------------------------------------------------------------------
# 4. write / edit / apply_patch round-trip format preservation
# ---------------------------------------------------------------------------

_FORMAT_CASES = [
    pytest.param("utf-8", True, "\r\n", id="utf8-bom-crlf"),
    pytest.param("utf-8", True, "\n", id="utf8-bom-lf"),
    pytest.param("utf-16-le", True, "\r\n", id="utf16le-bom-crlf"),
    pytest.param("utf-16-le", True, "\n", id="utf16le-bom-lf"),
    pytest.param("utf-16-le", False, "\r\n", id="utf16le-nobom-crlf"),
    pytest.param("utf-16-be", True, "\r\n", id="utf16be-bom-crlf"),
    pytest.param("cp936", False, "\r\n", id="gbk-crlf"),
    pytest.param("cp936", False, "\n", id="gbk-lf"),
]


def _assert_format_preserved(
    raw: bytes, encoding: str, has_bom: bool, newline: str
) -> str:
    info = detect_file_encoding_info(raw)
    assert info.lossy is False
    assert info.has_bom is has_bom
    if encoding == "cp936":
        assert info.encoding in ("cp936", "gb18030", "gbk", "gb2312")
    else:
        assert info.encoding == encoding
    expected_text = info.text  # BOM already stripped by detect_file_encoding_info
    assert info.newline == newline
    assert "\r" not in expected_text.replace("\r\n", ""), (
        f"found non-CRLF newlines in {newline!r} file"
    )
    if newline == "\r\n":
        assert "\r\n" in expected_text
    return expected_text


@pytest.mark.parametrize(("encoding", "has_bom", "newline"), _FORMAT_CASES)
async def test_write_overwrite_and_append_preserve_format(
    write_file_tool: Any,
    temp_work_dir: KaosPath,
    encoding: str,
    has_bom: bool,
    newline: str,
) -> None:
    root = Path(str(temp_work_dir))
    p = root / "w_target.txt"
    original = _sample_text(newline)
    p.write_bytes(_raw(original, encoding, has_bom, newline))

    # Overwrite
    new_body = f"覆盖后的第一行{newline}overwritten line 2"
    res = await write_file_tool(
        WriteParams(file_path=str(p), content=new_body, mode="overwrite")
    )
    assert not res.is_error, res.message
    got_text = _assert_format_preserved(
        p.read_bytes(), encoding, has_bom, newline
    )
    expected_on_disk = new_body.replace("\r\n", "\n").replace("\r", "\n").replace(
        "\n", newline
    )
    assert got_text == expected_on_disk

    # Append
    append_piece = f"追加的行{newline}"
    res_app = await write_file_tool(
        WriteParams(file_path=str(p), content=append_piece, mode="append")
    )
    assert not res_app.is_error, res_app.message
    got_app = _assert_format_preserved(
        p.read_bytes(), encoding, has_bom, newline
    )
    assert got_app == expected_on_disk + append_piece


@pytest.mark.parametrize(("encoding", "has_bom", "newline"), _FORMAT_CASES)
async def test_edit_replace_preserves_format(
    edit_file_tool: Any,
    temp_work_dir: KaosPath,
    encoding: str,
    has_bom: bool,
    newline: str,
) -> None:
    root = Path(str(temp_work_dir))
    p = root / "edit_target.txt"
    original = f"alpha 旧文本 omega{newline}second 行 keep{newline}"
    p.write_bytes(_raw(original, encoding, has_bom, newline))

    res = await edit_file_tool(
        EditParams(
            path=str(p),
            mode="replace",
            old_string="旧文本",
            new_string="新文本",
        )
    )
    assert not res.is_error, res.message
    got = _assert_format_preserved(p.read_bytes(), encoding, has_bom, newline)
    assert "新文本" in got and "旧文本" not in got
    assert got == f"alpha 新文本 omega{newline}second 行 keep{newline}"


@pytest.mark.parametrize(("encoding", "has_bom", "newline"), _FORMAT_CASES)
async def test_apply_patch_preserves_format(
    runtime: Runtime,
    approval: Approval,
    session: Session,
    temp_work_dir: KaosPath,
    encoding: str,
    has_bom: bool,
    newline: str,
) -> None:
    root = Path(str(temp_work_dir))
    p = root / "patch_target.txt"
    old_lf = "alpha 旧行 omega\nsecond 保留\n"
    new_lf = "alpha 新行 omega\nsecond 保留\n"
    # Build original file with the target newline style.
    original_on_disk = old_lf.replace("\n", newline)
    p.write_bytes(_raw(original_on_disk, encoding, has_bom, newline))

    patch = format_unified_diff(old_lf, new_lf, "patch_target.txt")
    tool = ApplyPatch(runtime, approval, session)
    with tool_call_context("apply_patch"):
        result = await tool(ApplyPatchParams(patch=patch))
    assert not result.is_error, result.message
    got = _assert_format_preserved(p.read_bytes(), encoding, has_bom, newline)
    expected_nl_text = new_lf.replace("\n", newline)
    assert got == expected_nl_text


@pytest.mark.parametrize("tool_kind", ["write", "edit", "apply_patch"])
async def test_unrepresentable_characters_in_gbk_fail_without_touching_file(
    tool_kind: str,
    write_file_tool: Any,
    edit_file_tool: Any,
    runtime: Runtime,
    approval: Approval,
    session: Session,
    temp_work_dir: KaosPath,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("kimi_cli.tools.common._local_ansi_codepage", lambda: "cp936")
    root = Path(str(temp_work_dir))
    p = root / f"gbk_{tool_kind}.txt"
    original_raw = "中文内容第一行\n第二行文本\n".encode("cp936")
    p.write_bytes(original_raw)

    if tool_kind == "write":
        res = await write_file_tool(
            WriteParams(
                file_path=str(p),
                content="中文加上 emoji 🚀 不可编码",
                mode="overwrite",
            )
        )
    elif tool_kind == "edit":
        res = await edit_file_tool(
            EditParams(
                path=str(p),
                mode="replace",
                old_string="第一行",
                new_string="第一行 🚀",
            )
        )
    else:
        old_lf = "中文内容第一行\n第二行文本\n"
        new_lf = "中文内容第一行 🚀\n第二行文本\n"
        patch = format_unified_diff(old_lf, new_lf, p.name)
        tool = ApplyPatch(runtime, approval, session)
        with tool_call_context("apply_patch"):
            res = await tool(ApplyPatchParams(patch=patch))

    assert res.is_error, f"{tool_kind} should reject unrepresentable GBK chars"
    assert p.read_bytes() == original_raw, f"{tool_kind} modified file on failure"


async def test_gbk_edit_preserving_text_round_trips_exact_bytes(
    edit_file_tool: Any,
    temp_work_dir: KaosPath,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("kimi_cli.tools.common._local_ansi_codepage", lambda: "cp936")
    p = Path(str(temp_work_dir)) / "gbk_exact.txt"
    original_raw = "中文第一行\nalpha beta\n".encode("gbk")
    p.write_bytes(original_raw)
    # Edit the ASCII part only: encoding stays GBK (cp936/gb18030) without BOM.
    res = await edit_file_tool(
        EditParams(
            path=str(p), mode="replace", old_string="alpha", new_string="gamma"
        )
    )
    assert not res.is_error, res.message
    raw_after = p.read_bytes()
    assert not raw_after.startswith((codecs.BOM_UTF8, codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
    assert raw_after.decode("gbk") == "中文第一行\ngamma beta\n"


@pytest.mark.parametrize(
    ("encoding", "has_bom", "newline"),
    [
        ("utf-8", True, "\r\n"),
        ("utf-16-le", True, "\r\n"),
        ("utf-16-le", False, "\n"),
        ("cp936", False, "\r\n"),
    ],
)
async def test_chained_read_edit_patch_write_round_trip(
    read_file_tool: Any,
    write_file_tool: Any,
    edit_file_tool: Any,
    runtime: Runtime,
    approval: Approval,
    session: Session,
    temp_work_dir: KaosPath,
    encoding: str,
    has_bom: bool,
    newline: str,
) -> None:
    """Chain read -> edit -> apply_patch -> write on one file; format never drifts."""
    root = Path(str(temp_work_dir))
    p = root / "chain.txt"
    initial = f"起始行内容{newline}alpha 保留 beta{newline}结尾行{newline}"
    p.write_bytes(_raw(initial, encoding, has_bom, newline))

    # 1. Read sees clean text with no NULs or replacement chars.
    r = await read_file_tool(ReadParams(path=str(p)))
    assert not r.is_error, r.message
    assert "起始行内容" in _output_text(r) and "\x00" not in _output_text(r)

    # 2. Edit replaces a phrase.
    e = await edit_file_tool(
        EditParams(
            path=str(p),
            mode="replace",
            old_string="起始行内容",
            new_string="编辑后首行",
        )
    )
    assert not e.is_error, e.message
    got1 = _assert_format_preserved(p.read_bytes(), encoding, has_bom, newline)
    assert got1 == f"编辑后首行{newline}alpha 保留 beta{newline}结尾行{newline}"

    # 3. apply_patch updates the middle line (include Chinese so GBK bytes remain).
    old_lf = "编辑后首行\nalpha 保留 beta\n结尾行\n"
    new_lf = "编辑后首行\nalpha 补丁后 beta\n结尾行\n"
    patch = format_unified_diff(old_lf, new_lf, "chain.txt")
    tool = ApplyPatch(runtime, approval, session)
    with tool_call_context("apply_patch"):
        pr = await tool(ApplyPatchParams(patch=patch))
    assert not pr.is_error, pr.message
    got2 = _assert_format_preserved(p.read_bytes(), encoding, has_bom, newline)
    assert got2 == new_lf.replace("\n", newline)

    # 4. Write append keeps encoding/BOM/newline.
    app_piece = f"追加尾行{newline}"
    wa = await write_file_tool(
        WriteParams(file_path=str(p), content=app_piece, mode="append")
    )
    assert not wa.is_error, wa.message
    got3 = _assert_format_preserved(p.read_bytes(), encoding, has_bom, newline)
    assert got3 == new_lf.replace("\n", newline) + app_piece


def test_grep_rg_subprocess_output_decodes_non_utf8_via_smart_decoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_run_rg_subprocess decodes rg stdout/stderr with SmartStreamDecoder (GBK + UTF-16 BOM)."""
    import asyncio

    from kimi_cli.tools.file import grep_local
    from kimi_cli.tools.file.grep_local import Grep

    monkeypatch.setattr("kimi_cli.tools.common._local_ansi_codepage", lambda: "cp936")

    class _FakePipe:
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = list(chunks)

        async def read(self, _n: int = 65536) -> bytes:
            if self._chunks:
                return self._chunks.pop(0)
            return b""

    class _FakeProc:
        def __init__(self, out: bytes, err: bytes) -> None:
            self.stdout = _FakePipe([out[:7], out[7:]])
            self.stderr = _FakePipe([err])
            self.returncode = 0

        async def wait(self) -> int:
            return self.returncode

    async def _fake_exec(*_args: Any, **_kwargs: Any) -> _FakeProc:
        return _FakeProc(
            "src/gbk.txt:1:中文匹配内容\n".encode("gbk"),
            "警告信息 stderr\n".encode("gbk"),
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    monkeypatch.setattr(grep_local, "close_pipe_transports", lambda _p: None)

    tool = object.__new__(Grep)
    tool._work_dir = tmp_path

    async def _run() -> tuple[str, str, int | None, bool, bool]:
        return await tool._run_rg_subprocess(["rg", "pattern"], timeout=5)

    out, err, rc, timed_out, truncated = asyncio.run(_run())
    assert "中文匹配内容" in out
    assert "警告信息 stderr" in err
    assert "\ufffd" not in out and "\ufffd" not in err
    assert rc == 0 and not timed_out and not truncated


# ---------------------------------------------------------------------------
# 5. grep_local._read_file_text encoding awareness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("encoding", "has_bom"),
    [
        ("utf-8", False),
        ("utf-8", True),
        ("utf-16-le", True),
        ("utf-16-le", False),
        ("utf-16-be", True),
        ("utf-16-be", False),
    ],
)
def test_grep_read_file_text_unicode_formats(
    tmp_path: Path, encoding: str, has_bom: bool
) -> None:
    p = tmp_path / "searchable.txt"
    text = "first line\nfindme 中文关键词\nlast line\n"
    p.write_bytes(_raw(text, encoding, has_bom, "\n"))
    got = _read_file_text(p)
    assert got is not None
    assert "findme 中文关键词" in got
    assert "\x00" not in got
    assert not got.startswith("\ufeff")


def test_grep_read_file_text_gbk_and_binary_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("kimi_cli.tools.common._local_ansi_codepage", lambda: "cp936")
    gbk_file = tmp_path / "gbk.txt"
    gbk_file.write_bytes("grep 中文匹配词 在这里\n第二行\n".encode("gbk"))
    got = _read_file_text(gbk_file)
    assert got is not None
    assert "中文匹配词" in got

    binary1 = tmp_path / "b1.bin"
    binary1.write_bytes(b"hello\x00world")
    assert _read_file_text(binary1) is None

    binary2 = tmp_path / "b2.png"
    binary2.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(range(1, 200)))
    assert _read_file_text(binary2) is None


# ---------------------------------------------------------------------------
# 6. PythonTool._build_env and PTC runtime UTF-8 reconfigure
# ---------------------------------------------------------------------------


def _non_venv_python_path() -> str:
    # A path whose parent is neither Scripts/ nor bin/ (or has no pyvenv.cfg).
    return str(Path(os.path.abspath("non_venv_root_dir")) / "custom" / "python")


def test_build_env_force_utf8_io_sets_defaults_and_preserves_user_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    non_venv = _non_venv_python_path()

    env = PythonTool._build_env(non_venv, scrub_env=False, force_utf8_io=True)
    assert env is not None
    assert env["PYTHONUTF8"] == "1"
    assert env["PYTHONIOENCODING"] == "utf-8:replace"

    # Explicit user settings are never overridden (setdefault semantics).
    monkeypatch.setenv("PYTHONUTF8", "0")
    monkeypatch.setenv("PYTHONIOENCODING", "latin-1")
    env2 = PythonTool._build_env(non_venv, scrub_env=False, force_utf8_io=True)
    assert env2 is not None
    assert env2["PYTHONUTF8"] == "0"
    assert env2["PYTHONIOENCODING"] == "latin-1"


def test_build_env_force_utf8_io_false_preserves_legacy_none_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kimi_cli.share import get_share_dir

    bin_dir = str(get_share_dir() / "bin")
    monkeypatch.setenv("PATH", bin_dir + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    non_venv = _non_venv_python_path()

    # Default (None) and explicit False both keep the legacy None fast-path.
    assert PythonTool._build_env(non_venv, scrub_env=False) is None
    assert PythonTool._build_env(non_venv, scrub_env=False, force_utf8_io=None) is None
    assert PythonTool._build_env(non_venv, scrub_env=False, force_utf8_io=False) is None

    # force_utf8_io=True must return a concrete dict so None-inherit callers apply it.
    env = PythonTool._build_env(non_venv, scrub_env=False, force_utf8_io=True)
    assert env is not None
    assert env["PYTHONUTF8"] == "1"
    assert env["PYTHONIOENCODING"] == "utf-8:replace"


def test_build_env_force_utf8_io_preserves_scrub_env_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret-value")
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)

    env = PythonTool._build_env(
        _non_venv_python_path(), scrub_env=True, force_utf8_io=True
    )
    assert env is not None
    assert "OPENAI_API_KEY" not in env
    assert env["PYTHONUTF8"] == "1"
    assert env["PYTHONIOENCODING"] == "utf-8:replace"


async def test_python_tool_executes_unicode_output_cleanly(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    session.custom_config["config_json"] = {"python": {"force_utf8_io": True}}
    tool = PythonTool(session)
    res = await tool(
        PythonParams(code="print('中文输出🎉OK', flush=True)\n", timeout=30)
    )
    assert not res.is_error, f"{res.message}\n{_output_text(res)}"
    combined = _output_text(res) + "\n" + str(res.message or "")
    assert "中文输出🎉OK" in combined


def test_build_ptc_launcher_source_reconfigures_streams_and_guard_works(
    tmp_path: Path,
) -> None:
    src = build_ptc_launcher_source(str(tmp_path / "user.py"))
    assert 'reconfigure(encoding="utf-8", errors="replace")' in src
    assert "KIMIX_PTC_NO_UTF8_RECONFIGURE" in src
    assert "hasattr" in src
    ast.parse(src)  # generated source is valid Python syntax

    # End-to-end: run launcher with legacy CP936 stdio forced, verify UTF-8 output.
    user_script = tmp_path / "user.py"
    user_script.write_text("print('中文输出测试', flush=True)\n", encoding="utf-8")
    launcher = tmp_path / "launcher.py"
    launcher.write_text(src, encoding="utf-8")

    base_env = dict(os.environ)
    base_env["KIMIX_PTC_PORT"] = "59999"
    base_env["KIMIX_PTC_TOKEN"] = "dummy-token"
    base_env["PYTHONUTF8"] = "0"
    base_env["PYTHONIOENCODING"] = "cp936"
    base_env.pop("KIMIX_PTC_NO_UTF8_RECONFIGURE", None)

    proc = subprocess.run(
        [sys.executable, str(launcher)],
        capture_output=True,
        env=base_env,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    expected_line = "中文输出测试" + os.linesep
    assert proc.stdout.decode("utf-8") == expected_line

    # With KIMIX_PTC_NO_UTF8_RECONFIGURE=1 the bootstrap must leave CP936 stdio alone.
    opt_out_env = dict(base_env, KIMIX_PTC_NO_UTF8_RECONFIGURE="1")
    proc_opt_out = subprocess.run(
        [sys.executable, str(launcher)],
        capture_output=True,
        env=opt_out_env,
        timeout=30,
    )
    assert proc_opt_out.returncode == 0, proc_opt_out.stderr
    assert proc_opt_out.stdout.decode("cp936") == expected_line


# ---------------------------------------------------------------------------
# 7. Bash subprocess locale / PYTHONIOENCODING strategy
# ---------------------------------------------------------------------------


def test_bash_subprocess_env_windows_sets_pythonioencoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kimi_cli.tools.file.bash import bash_tool as bash_mod

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    env = bash_mod._bash_subprocess_env()
    assert env["PYTHONIOENCODING"] == "utf-8:replace"

    monkeypatch.setenv("PYTHONIOENCODING", "cp936")
    env2 = bash_mod._bash_subprocess_env()
    assert env2["PYTHONIOENCODING"] == "cp936"


@pytest.mark.parametrize(
    ("platform_name", "expected_locale"),
    [("linux", "C.UTF-8"), ("darwin", "en_US.UTF-8")],
)
def test_bash_subprocess_env_posix_lang_fallback(
    platform_name: str, expected_locale: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kimi_cli.tools.file.bash import bash_tool as bash_mod

    monkeypatch.setattr(sys, "platform", platform_name)
    monkeypatch.delenv("LANG", raising=False)
    monkeypatch.delenv("LC_ALL", raising=False)
    monkeypatch.delenv("LC_CTYPE", raising=False)

    env = bash_mod._bash_subprocess_env()
    assert env.get("LANG") == expected_locale


def test_bash_subprocess_env_posix_respects_explicit_lang_and_lc_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kimi_cli.tools.file.bash import bash_tool as bash_mod

    monkeypatch.setattr(sys, "platform", "linux")

    # Explicit LANG wins (never overwritten).
    monkeypatch.setenv("LANG", "zh_CN.UTF-8")
    monkeypatch.delenv("LC_ALL", raising=False)
    env = bash_mod._bash_subprocess_env()
    assert env["LANG"] == "zh_CN.UTF-8"

    # Non-UTF-8 explicit LANG is also strictly respected.
    monkeypatch.setenv("LANG", "C")
    env = bash_mod._bash_subprocess_env()
    assert env["LANG"] == "C"

    # Explicit LC_ALL suppresses LANG injection entirely.
    monkeypatch.delenv("LANG", raising=False)
    monkeypatch.setenv("LC_ALL", "C")
    env = bash_mod._bash_subprocess_env()
    assert "LANG" not in env
    assert env["LC_ALL"] == "C"

    # LC_CTYPE with UTF-8 is honoured when LANG and LC_ALL are absent.
    monkeypatch.delenv("LC_ALL", raising=False)
    monkeypatch.setenv("LC_CTYPE", "en_US.UTF-8")
    env = bash_mod._bash_subprocess_env()
    assert env["LANG"] == "en_US.UTF-8"
