"""Fetch web page content as Markdown."""
import asyncio
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, Field

from kosong.tooling import CallableTool2, ToolError, ToolOk, ToolReturnValue
from kimi_cli.tools.common import _maybe_export_output
from kimi_cli.tools.concurrency import canonical_file_key
from kimi_cli.utils.io import atomic_write_text_async
from kimi_cli.utils.keyed_lock import keyed_lock
lazy from kimi_cli.tools.web.web_fetcher import fetch_to_markdown


class Params(BaseModel):
    """Fetch a web page as Markdown."""
    url: str = Field(
        description="URL to fetch."
    )
    output_path: str | None = Field(
        default=None,
        description="File path to save the fetched markdown."
    )


class fetch_url(CallableTool2[Params]):  # noqa: N801
    """Fetch a web page and return its content as Markdown."""
    name: str = "fetch_url"
    brief_description: ClassVar[str] = "Fetch a web page as Markdown."
    description: str = "Fetch a web page as Markdown."
    params: type[Params] = Params

    async def __call__(self, params: Params) -> ToolReturnValue:
        """Fetch URL content asynchronously and return markdown."""
        try:
            markdown = await fetch_to_markdown(params.url)
        except Exception as exc:
            return ToolError(
                message=str(exc) or f"Failed to fetch {params.url}",
                output="",
                brief=f"Failed to fetch {params.url}"
            )

        if params.output_path:
            try:
                output_file = Path(params.output_path)
                async with keyed_lock(canonical_file_key(output_file)):
                    await asyncio.to_thread(
                        output_file.parent.mkdir, parents=True, exist_ok=True
                    )
                    await atomic_write_text_async(
                        output_file, markdown, encoding="utf-8"
                    )
                display_path = params.output_path.replace("\\", "/")
                return ToolOk(
                    output=f"Content saved to {display_path} ({len(markdown)} characters).",
                    brief=f"Fetched {params.url} and saved to {display_path}"
                )
            except Exception as exc:
                display_path = params.output_path.replace("\\", "/")
                return ToolError(
                    message=str(exc),
                    output=markdown,
                    brief=f"Failed to write {display_path}"
                )

        # Micro-compress the fetched markdown: prose-mode
        # compression — encoding normalisation, whitespace collapse, prefix
        # fold.  Idempotent and annotated (markers keep any fold visible).
        # Only the model-facing output is compacted; an explicit output_path
        # still saves the raw fetched content.
        from kimi_cli.tools.file.micro_compress import (
            MicroCompressConfig,
        )
        from kimi_cli.tools.file.micro_compress import (
            compress as _mc_compress,
        )

        markdown = _mc_compress(
            markdown, kind="prose", config=MicroCompressConfig()
        )
        output = _maybe_export_output(markdown)
        return ToolOk(output=output, brief=f"Fetched {params.url}")
