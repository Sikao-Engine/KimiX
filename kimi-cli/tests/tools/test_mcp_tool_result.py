"""Tests for convert_mcp_tool_result: truncation + unsupported content handling."""

from __future__ import annotations

import base64
from collections.abc import Sequence
from unittest.mock import MagicMock

import mcp.types
from kosong.message import ImageURLPart, TextPart
from kosong.tooling import ToolError, ToolOk
from pydantic import AnyUrl

from kimi_cli.soul.toolset import (
    _OUTPUT_DUMP_SUBDIR,
    MCP_MAX_OUTPUT_CHARS,
    convert_mcp_tool_result,
)


def _make_result(content: Sequence[mcp.types.ContentBlock], *, is_error: bool = False) -> MagicMock:
    r = MagicMock()
    r.content = content
    r.is_error = is_error
    return r


def _make_runtime(session_dir) -> MagicMock:
    """A runtime stub whose session points at *session_dir*."""
    runtime = MagicMock()
    runtime.session.dir = session_dir
    return runtime


def _text(part: object) -> str:
    """Extract .text from a ContentPart, narrowing for pyright."""
    assert isinstance(part, TextPart)
    return part.text


class TestMCPTruncation:
    def test_small_text_passes_through(self):
        result = _make_result([mcp.types.TextContent(type="text", text="hello")])
        out = convert_mcp_tool_result(result)
        assert isinstance(out, ToolOk)
        assert len(out.output) == 1
        assert _text(out.output[0]) == "hello"

    def test_text_truncated_at_budget(self):
        big_text = "x" * (MCP_MAX_OUTPUT_CHARS + 5000)
        result = _make_result([mcp.types.TextContent(type="text", text=big_text)])
        out = convert_mcp_tool_result(result)
        assert isinstance(out, ToolOk)
        # Should have head+tail preview + truncation notice
        assert len(out.output) == 2
        preview = _text(out.output[0])
        assert len(preview) <= MCP_MAX_OUTPUT_CHARS
        assert preview.startswith("xxxx")
        assert preview.endswith("xxxx")
        assert "chars /" in preview and "lines omitted" in preview
        assert str(len(big_text)) in preview
        notice = _text(out.output[1])
        assert "truncated" in notice.lower()
        assert f"original {len(big_text)} chars / 1 lines" in notice
        assert "exceeded the 100,000-character limit" in notice
        assert "showing head and tail" in notice
        assert len(preview) + len(notice) <= MCP_MAX_OUTPUT_CHARS + 500

    def test_multi_part_truncation(self):
        half = MCP_MAX_OUTPUT_CHARS // 2
        part1 = mcp.types.TextContent(type="text", text="a" * (half + 100))
        part2 = mcp.types.TextContent(type="text", text="b" * (half + 100))
        result = _make_result([part1, part2])
        out = convert_mcp_tool_result(result)
        assert isinstance(out, ToolOk)
        # part1 passes, part2 gets truncated, plus truncation notice
        total_text = sum(
            len(p.text)
            for p in out.output
            if isinstance(p, TextPart) and "truncated" not in p.text.lower()
        )
        assert total_text <= MCP_MAX_OUTPUT_CHARS
        notice = _text(out.output[-1])
        assert "truncated" in notice.lower()
        assert "showing head and tail" in notice
        assert "/ 2 lines" in notice

    def test_budget_exhausted_skips_remaining_text(self):
        """When budget is fully consumed, subsequent text parts are skipped."""
        full = mcp.types.TextContent(type="text", text="x" * MCP_MAX_OUTPUT_CHARS)
        extra = mcp.types.TextContent(type="text", text="should be dropped")
        result = _make_result([full, extra])
        out = convert_mcp_tool_result(result)
        assert isinstance(out, ToolOk)
        # full text + truncation notice (extra is dropped)
        texts = [p for p in out.output if isinstance(p, TextPart)]
        assert len(texts) == 2
        assert "truncated" in texts[-1].text.lower()

    def test_error_result_preserves_truncation(self):
        big_text = "e" * (MCP_MAX_OUTPUT_CHARS + 1000)
        result = _make_result([mcp.types.TextContent(type="text", text=big_text)], is_error=True)
        out = convert_mcp_tool_result(result)
        assert isinstance(out, ToolError)
        assert len(out.output) == 2
        assert isinstance(out.output[1], TextPart)
        assert "truncated" in out.output[1].text.lower()

    def test_small_image_counted_against_budget(self):
        """Small images consume budget but fit, so both image and text survive."""
        img = mcp.types.ImageContent(type="image", data="AAAA", mimeType="image/png")
        text = mcp.types.TextContent(type="text", text="hello")
        result = _make_result([img, text])
        out = convert_mcp_tool_result(result)
        assert isinstance(out, ToolOk)
        assert len(out.output) == 2
        assert isinstance(out.output[0], ImageURLPart)
        assert _text(out.output[1]) == "hello"


class TestMCPMediaTruncation:
    """Regression tests: oversized non-text MCP payloads must be dropped."""

    def test_oversized_image_dropped(self):
        """A base64 image exceeding the budget should be dropped with truncation notice."""
        # ~150K of base64 data → data URL will be well over MCP_MAX_OUTPUT_CHARS
        big_data = base64.b64encode(b"\x00" * 150_000).decode()
        img = mcp.types.ImageContent(type="image", data=big_data, mimeType="image/png")
        result = _make_result([img])
        out = convert_mcp_tool_result(result)
        assert isinstance(out, ToolOk)
        # Image should be dropped; only truncation notice remains
        assert all(isinstance(p, TextPart) for p in out.output)
        assert any("truncated" in _text(p).lower() for p in out.output)

    def test_oversized_blob_resource_dropped(self):
        """An EmbeddedResource with huge blob should be dropped."""
        big_blob = base64.b64encode(b"\xff" * 150_000).decode()
        blob = mcp.types.EmbeddedResource(
            type="resource",
            resource=mcp.types.BlobResourceContents(
                uri=AnyUrl("file:///screenshot.png"),
                mimeType="image/png",
                blob=big_blob,
            ),
        )
        result = _make_result([blob])
        out = convert_mcp_tool_result(result)
        assert isinstance(out, ToolOk)
        assert all(isinstance(p, TextPart) for p in out.output)
        assert any("truncated" in _text(p).lower() for p in out.output)

    def test_text_survives_after_oversized_image_dropped(self):
        """When an oversized image is dropped, subsequent text should still be kept."""
        big_data = base64.b64encode(b"\x00" * 150_000).decode()
        img = mcp.types.ImageContent(type="image", data=big_data, mimeType="image/png")
        text = mcp.types.TextContent(type="text", text="caption after screenshot")
        result = _make_result([img, text])
        out = convert_mcp_tool_result(result)
        assert isinstance(out, ToolOk)
        texts = [p for p in out.output if isinstance(p, TextPart)]
        assert any("caption" in t.text for t in texts)
        assert any("truncated" in t.text.lower() for t in texts)

    def test_multiple_images_exhaust_budget(self):
        """Multiple medium images that together exceed the budget."""
        # Each image ~ 40K chars of data URL, 3 of them > 100K
        medium_data = base64.b64encode(b"\x00" * 30_000).decode()
        imgs = [
            mcp.types.ImageContent(type="image", data=medium_data, mimeType="image/png")
            for _ in range(4)
        ]
        result = _make_result(imgs)
        out = convert_mcp_tool_result(result)
        assert isinstance(out, ToolOk)
        image_parts = [p for p in out.output if isinstance(p, ImageURLPart)]
        # Not all 4 should survive
        assert len(image_parts) < 4
        assert any(isinstance(p, TextPart) and "truncated" in p.text.lower() for p in out.output)


class TestMCPUnsupportedContent:
    def test_unsupported_content_type_becomes_text_error(self):
        """Unknown content type should not crash, but produce an error placeholder."""
        # Create a content block with an unknown type
        unknown = MagicMock(spec=[])  # empty spec = no known attributes
        result = _make_result([unknown])
        out = convert_mcp_tool_result(result)
        assert isinstance(out, ToolOk)
        assert len(out.output) == 1
        assert "unsupported" in _text(out.output[0]).lower()

    def test_unsupported_blob_mimetype_becomes_text_error(self):
        """EmbeddedResource with unsupported mime type should not crash."""
        blob = mcp.types.EmbeddedResource(
            type="resource",
            resource=mcp.types.BlobResourceContents(
                uri=AnyUrl("file:///test.bin"),
                mimeType="application/x-custom",
                blob="deadbeef",
            ),
        )
        result = _make_result([blob])
        out = convert_mcp_tool_result(result)
        assert isinstance(out, ToolOk)
        assert len(out.output) == 1
        assert "unsupported" in _text(out.output[0]).lower()

    def test_mixed_valid_and_invalid_parts(self):
        """Valid parts should still be converted even when some fail."""
        good = mcp.types.TextContent(type="text", text="valid")
        bad = MagicMock(spec=[])
        result = _make_result([good, bad])
        out = convert_mcp_tool_result(result)
        assert isinstance(out, ToolOk)
        assert len(out.output) == 2
        assert _text(out.output[0]) == "valid"
        assert "unsupported" in _text(out.output[1]).lower()


class TestMCPOversizedOutputDump:
    """Truncated MCP output is also saved to the session dir, losslessly."""

    def test_truncated_text_is_dumped_to_session_dir(self, tmp_path):
        session_dir = tmp_path / "session-mcp"
        big_text = "y" * (MCP_MAX_OUTPUT_CHARS + 5000)
        result = _make_result([mcp.types.TextContent(type="text", text=big_text)])

        out = convert_mcp_tool_result(
            result, runtime=_make_runtime(session_dir), tool_name="playwright:fetch"
        )

        assert isinstance(out, ToolOk)
        notice = _text(out.output[-1])
        assert "truncated" in notice.lower()
        assert "full output saved to" in notice.lower()
        assert f"original {len(big_text)} chars / 1 lines" in notice
        assert "showing head and tail" in notice
        assert len(_text(out.output[0])) <= MCP_MAX_OUTPUT_CHARS
        dumps = list((session_dir / _OUTPUT_DUMP_SUBDIR).glob("*.txt"))
        assert len(dumps) == 1
        # the dump keeps everything the inline budget dropped
        assert dumps[0].read_text(encoding="utf-8") == big_text
        assert dumps[0].name in notice

    def test_dropped_parts_are_kept_in_the_dump(self, tmp_path):
        """Parts skipped by the budget still land in the dump file."""
        session_dir = tmp_path / "session-mcp-parts"
        full = mcp.types.TextContent(type="text", text="x" * MCP_MAX_OUTPUT_CHARS)
        extra = mcp.types.TextContent(type="text", text="should be dropped from the inline output")
        result = _make_result([full, extra])

        out = convert_mcp_tool_result(result, runtime=_make_runtime(session_dir))

        preview = _text(out.output[0])
        assert len(preview) <= MCP_MAX_OUTPUT_CHARS
        assert "chars /" in preview and "lines omitted" in preview
        notice = _text(out.output[-1])
        assert "truncated" in notice.lower()
        assert "/ 2 lines" in notice
        dumps = list((session_dir / _OUTPUT_DUMP_SUBDIR).glob("*.txt"))
        assert len(dumps) == 1
        dump_text = dumps[0].read_text(encoding="utf-8")
        assert "should be dropped from the inline output" in dump_text
        assert len(dump_text) > MCP_MAX_OUTPUT_CHARS

    def test_no_dump_when_within_budget(self, tmp_path):
        session_dir = tmp_path / "session-mcp-small"
        result = _make_result([mcp.types.TextContent(type="text", text="hello")])

        out = convert_mcp_tool_result(result, runtime=_make_runtime(session_dir))

        assert isinstance(out, ToolOk)
        assert len(out.output) == 1
        assert not (session_dir / _OUTPUT_DUMP_SUBDIR).exists()

    def test_without_runtime_the_notice_is_unchanged(self):
        """No runtime means no place to dump: note keeps counts + pagination hint."""
        big_text = "z" * (MCP_MAX_OUTPUT_CHARS + 5000)
        result = _make_result([mcp.types.TextContent(type="text", text=big_text)])

        out = convert_mcp_tool_result(result)

        assert isinstance(out, ToolOk)
        notice = _text(out.output[-1])
        assert "truncated" in notice.lower()
        assert "pagination" in notice.lower()
        assert f"original {len(big_text)} chars / 1 lines" in notice
        assert "full output saved to" not in notice.lower()
        preview = _text(out.output[0])
        assert preview.startswith("zzzz")
        assert preview.endswith("zzzz")
        assert "chars /" in preview and "lines omitted" in preview
