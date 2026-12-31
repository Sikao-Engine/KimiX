"""read_image — read image/video files as multi-modal content.

Returns a 3-part wrap as ``output`` via
:func:`kimi_cli.utils.media_tags.wrap_media_part`
(``[TextPart('<image|video path="…">'), media part, TextPart('</…>')]``)
plus a model-facing ``message`` wrapped in a ``<system>`` block, and gates
on the model's ``image_in`` / ``video_in`` capability.

The ``<system>`` message summarizes mime type, byte size and (for images)
the original pixel dimensions, states exactly how the image was delivered
(untouched, downsampled, cropped, or native resolution) so compression is
never silent, guides the model to derive absolute coordinates from the
original size, and reminds it to re-read any media it generates or edits.

Images support two opt-in delivery controls: ``region`` cuts a rectangle
(original-image pixel coordinates) out of the file so fine detail survives
at full fidelity, and ``full_resolution`` skips the default downscale when
the payload fits the per-image byte budget (refusing explicitly when it
does not, instead of silently degrading). Default image reads fail closed
when compression cannot meet the byte/longest-edge delivery budgets.

Images whose format the provider rejects (AVIF, HEIC, BMP, TIFF, ICO, …)
are refused with a conversion command: once such an ``image_url`` lands in
the session history every later request fails, so the bytes must never
reach the model.

Ported from ``packages/agent-core/src/tools/builtin/file/read-media.ts``
in the Kimi Code TypeScript monorepo. The TS tool result's ``note`` side
channel has no kosong equivalent, so it maps to the model-facing
``message`` string, keeping the ``<system>`` wrapping.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal, override

from pydantic import AliasChoices, BaseModel, Field, model_validator
from pydantic.json_schema import SkipJsonSchema

from kaos.path import KaosPath
from kimi_cli.soul.agent import Runtime
from kimi_cli.tools import SkipThisTool
from kimi_cli.tools.file.session_bridge import before_tool, merge_message
from kimi_cli.tools.concurrency import file_lock_keys
from kimi_cli.tools.file.utils import MEDIA_SNIFF_BYTES, FileType, detect_file_type
from kimi_cli.tools.result_dedup_cache import (
    MAX_FULL_HASH_BYTES,
    DedupEntry,
    ResultDedupCache,
    canonical_path_str,
    compute_file_fingerprint,
    dedup_enabled,
    format_dedup_pointer,
    get_active_context_info,
    get_result_dedup_cache,
    make_runtime_scope,
    record_dedup_saved_tokens,
)
from kimi_cli.tools.utils import load_desc
from kimi_cli.utils.io import atomic_write_bytes_async
from kimi_cli.utils.keyed_lock import keyed_locks
from kimi_cli.utils.environment import resolve_platform_shell_name
from kimi_cli.utils.sensitive import is_sensitive_file
from kimi_cli.utils.image_compress import (
    IMAGE_BYTE_BUDGET,
    MAX_IMAGE_DECODE_BYTES,
    CropRegion,
    compress_image_for_model,
    context_scale_factor,
    crop_image_for_model,
    format_byte_size,
    mipmap_downsample,
    resolve_max_image_edge_px,
    resolve_read_image_byte_budget,
    sniff_image_dimensions,
)
from kimi_cli.utils.image_format_policy import (
    build_image_conversion_guidance,
    is_model_accepted_image_mime,
)
from kimi_cli.utils.logging import logger
from kimi_cli.utils.media_tags import wrap_media_part
from kimi_cli.utils.path import (
    is_within_workspace,
    kaos_path_from_tool_input,
    kaos_path_from_user_input,
)
from kimi_cli.wire.types import ImageURLPart, TextPart, VideoURLPart
from kosong.tooling import CallableTool2, ToolError, ToolOk, ToolReturnValue

from .read_media_shared import (
    ImageDelivery as _ImageDelivery,
)
from .read_media_shared import (
    build_media_note,
)
from .read_media_shared import (
    to_data_url as _to_data_url,
)

if TYPE_CHECKING:
    pass

MAX_MEDIA_MEGABYTES = 100


def resolve_max_media_megabytes(max_context_size: int | None = None) -> int:
    """Max source media file size (MB), scaled with the model context window.

    Scales linearly relative to ``IMAGE_CONTEXT_BASELINE_TOKENS`` within
    ``[0.5, 4.0]`` (50MB–400MB); defaults to ``MAX_MEDIA_MEGABYTES`` (100MB)
    when the context size is unknown or matches the 100k baseline.
    """
    factor = context_scale_factor(max_context_size, min_factor=0.5, max_factor=4.0)
    return max(1, int(MAX_MEDIA_MEGABYTES * factor))


def _platform_shell_name(runtime: Runtime) -> str:
    """Return the platform shell tool name (``bash`` / ``pwsh``) for *runtime*."""
    shell = getattr(runtime.builtin_args, "KIMI_SHELL", "")
    if isinstance(shell, str) and shell in ("bash", "pwsh"):
        return shell
    return resolve_platform_shell_name(
        runtime.environment.os_kind or runtime.builtin_args.KIMI_OS
    )


def _build_image_decode_limit_error(final_bytes: int, shell_tool: str = "bash") -> str:
    return (
        "Image is too large to process safely for region or full_resolution "
        f"({final_bytes} bytes; safe decode limit {MAX_IMAGE_DECODE_BYTES} bytes). "
        "The original image was not sent to the model. Do not retry the same file unchanged. "
        f"Use {shell_tool} or an available image-processing tool to create a smaller copy or crop the "
        "needed region into a separate image, then call read_image on the resulting file."
    )


def _build_image_delivery_limit_error(
    final_bytes: int, byte_budget: int, max_edge: int
) -> str:
    """Explain why an image is still undeliverable after the mipmap fallback.

    Reached when the normal compressor *and* the mip-map fallback both leave the
    payload over the delivery byte budget or over the maximum edge length, so no
    model-visible media part can be created.
    """
    return (
        f"Image is still too large to deliver after downsampling "
        f"({final_bytes} bytes over the {byte_budget}-byte budget, "
        f"or over the {max_edge}px max edge). "
        "The original was not sent; do not retry unchanged. Use region for a smaller crop, "
        "or max_dimension to shrink first, then read the copy."
    )


def _try_mipmap_fallback(
    data: bytes,
    mime_type: str,
    media_path: str,
    max_edge: int,
    byte_budget: int,
    original_dimensions: tuple[int, int] | None,
) -> tuple[ImageURLPart, _ImageDelivery] | None:
    """Attempt mip-map downsampling when the normal compression path produces
    an image too large to deliver. Returns ``(ImageURLPart, _ImageDelivery)``
    on success, ``None`` when even the mipmap result is over budget."""
    result = mipmap_downsample(
        data,
        mime_type,
        max_edge=max_edge,
        byte_budget=byte_budget,
    )
    if (
        result.changed
        and result.final_byte_length <= byte_budget
        and max(result.width, result.height) <= max_edge
    ):
        part = ImageURLPart(
            image_url=ImageURLPart.ImageURL(
                url=_to_data_url(result.mime_type, result.data)
            )
        )
        wrap_media_part(part, tag="image", attrs={"path": media_path})
        delivery = _ImageDelivery(
            kind="downsampled",
            width=result.width,
            height=result.height,
            byte_length=result.final_byte_length,
            mime_type=result.mime_type,
            mipmap=True,
        )
        return (part, delivery)
    return None


def _build_full_resolution_limit_error(path: str, final_bytes: int) -> str:
    return (
        f'"{path}" is {final_bytes} bytes ({format_byte_size(final_bytes)}), '
        f"over the {IMAGE_BYTE_BUDGET}-byte ({format_byte_size(IMAGE_BYTE_BUDGET)}) "
        "per-image limit, so full_resolution cannot be honored. "
        "Use region to view a crop at full fidelity instead."
    )


class Region(BaseModel):
    x: int = Field(ge=0, description="Left edge (original-image pixels).")
    y: int = Field(ge=0, description="Top edge (original-image pixels).")
    width: int = Field(ge=1, description="Crop width (original-image pixels).")
    height: int = Field(ge=1, description="Crop height (original-image pixels).")


class Params(BaseModel):
    file_path: str = Field(
        validation_alias=AliasChoices("file_path", "path"),
        description="Path to the image file, resolved by the filesystem backend. "
        "Relative paths resolve against the working directory; paths outside it must be absolute.",
    )
    region: Region | None = Field(
        default=None,
        description="Images only: crop rectangle in original-image pixels, at full fidelity "
        "within size limits.",
    )
    region_pct: str | None = Field(
        default=None,
        description="Images only: region as 'x,y,width,height' percentages (0-100); "
        "exclusive with `region`.",
    )
    full_resolution: bool | None = Field(
        default=None,
        description="Images only: skip downscaling; errors if over the per-image byte limit "
        "(use region instead).",
    )
    info_only: bool = Field(
        default=False,
        description="Return only image metadata (dimensions, format, size).",
    )
    max_dimension: int | None = Field(
        default=None,
        description="Max width/height in pixels; larger images are downsampled "
        "(default: model limit).",
    )
    auto_convert: bool = Field(
        default=True,
        description="Convert unsupported formats (AVIF, HEIC, BMP, TIFF) to PNG before sending; "
        "False refuses with a conversion command.",
    )
    connect: bool = Field(
        default=True,
        description="Query the session server (e.g. LSP bridge); set false to skip.",
    )
    force_reread: SkipJsonSchema[bool] = Field(
        default=False,
        description="Bypass the cross-turn media dedup cache and re-emit the media.",
    )

    @model_validator(mode="after")
    def _validate_region(self) -> Params:
        if self.region is not None and self.region_pct is not None:
            raise ValueError("Specify either `region` or `region_pct`, not both.")
        return self

    @model_validator(mode="after")
    def _validate_video_params(self) -> Params:
        if self.full_resolution and self.info_only:
            raise ValueError("Cannot set both full_resolution=True and info_only=True.")
        return self


def _normalize_region_norm(region: Region | None) -> tuple[int, int, int, int] | None:
    """Hashable canonical form of the explicit pixel *region* parameter."""
    if region is None:
        return None
    return (int(region.x), int(region.y), int(region.width), int(region.height))


def _normalize_region_pct(raw: str | None) -> object:
    """Hashable canonical form of the ``region_pct`` string."""
    if raw is None:
        return None
    text = raw.strip()
    parts = [part.strip() for part in text.split(",")]
    if len(parts) == 4:
        try:
            return tuple(float(part) for part in parts)
        except ValueError:
            pass
    return text


def _media_output_tokens(result: ToolOk) -> tuple[int, int]:
    """Return ``(lines, tokens)`` for a ``read_image`` ToolOk (multimodal-aware)."""
    from kimi_cli.utils.tokens import MEDIA_PART_TOKEN_ESTIMATE, count_tokens

    output = result.output
    if isinstance(output, str):
        lines_count = output.count("\n") + (
            1 if output and not output.endswith("\n") else 0
        )
        return max(1, lines_count), count_tokens(output)
    parts = output if isinstance(output, list) else []
    text_chunks: list[str] = []
    media_parts = 0
    for part in parts:
        if getattr(part, "type", None) in ("image_url", "audio_url", "video_url"):
            media_parts += 1
        text = getattr(part, "text", None)
        if isinstance(text, str) and text:
            text_chunks.append(text)
    if not text_chunks and isinstance(result.message, str) and result.message:
        text_chunks.append(result.message)
    joined = "\n".join(text_chunks)
    tokens = count_tokens(joined) + media_parts * MEDIA_PART_TOKEN_ESTIMATE
    return max(1, len(text_chunks)), tokens


@dataclass(slots=True)
class _MediaDedupState:
    """Everything needed to record a read_image result after a cache miss."""

    session: object
    cache: ResultDedupCache
    runtime_scope: str
    key: tuple[object, ...]
    canonical_path: str
    digest: str
    source_size: int
    turn: int
    history_len: int


class ReadMediaFile(CallableTool2[Params]):
    name: str = "read_image"
    brief_description: ClassVar[str] = "Read an image or video file."
    params: type[Params] = Params

    def __init__(self, runtime: Runtime) -> None:
        capabilities = runtime.llm.capabilities if runtime.llm else set[str]()
        if "image_in" not in capabilities and "video_in" not in capabilities:
            raise SkipThisTool()

        max_ctx = runtime.llm.max_context_size if runtime.llm is not None else None
        self._max_context_size = (
            max_ctx if isinstance(max_ctx, int) and not isinstance(max_ctx, bool) and max_ctx > 0
            else None
        )
        self._max_media_megabytes = resolve_max_media_megabytes(self._max_context_size)
        description = load_desc(
            Path(__file__).parent / "read_media.md",
            {
                "MAX_MEDIA_MEGABYTES": self._max_media_megabytes,
                "capabilities": capabilities,
                "SHELL_TOOL": _platform_shell_name(runtime),
            },
        )
        super().__init__(description=description)

        self._runtime = runtime
        self._work_dir = runtime.builtin_args.KIMI_WORK_DIR
        self._additional_dirs = runtime.additional_dirs
        self._capabilities = capabilities

    async def _validate_path(self, path: KaosPath, raw_path: str) -> ToolError | None:
        """Validate that the path is safe to read."""
        resolved_path = path.canonical()
        original_is_absolute = kaos_path_from_user_input(raw_path).is_absolute()

        if (
            not is_within_workspace(resolved_path, self._work_dir, self._additional_dirs)
            and not original_is_absolute
        ):
            # Outside files can only be read with absolute paths
            return ToolError(
                message=(
                    f"`{raw_path}` is not an absolute path. "
                    "Provide an absolute path to read a file outside the working directory."
                ),
                brief="Invalid path",
            )
        return None

    def _os_kind(self) -> str:
        """OS kind of the execution environment, for conversion guidance."""
        return self._runtime.environment.os_kind or self._runtime.builtin_args.KIMI_OS

    async def _read_media(
        self,
        path: KaosPath,
        file_type: FileType,
        params: Params,
        size: int,
    ) -> ToolReturnValue:
        kind: Literal["image", "video"] = "image" if file_type.kind == "image" else "video"
        media_path = str(path)

        data = await path.read_bytes()

        # Info-only mode: return metadata without loading into context
        if params.info_only:
            if kind == "image":
                import io

                from PIL import Image as PILImage
                pil = PILImage.open(io.BytesIO(data))
                dims = f"{pil.width}x{pil.height}"
            else:
                dims = "N/A (video)"
            meta = (
                f"Format: {file_type.mime_type}\n"
                f"Size: {size} bytes\n"
                f"Dimensions: {dims}\n"
            )
            return ToolOk(output=meta, message=meta, brief="Media metadata")

        # The summary always reports the ORIGINAL pixel size and byte size:
        # the model derives relative coordinates and scales them by the
        # original dimensions, so it must see the pre-compression size even
        # when the image part below carries a downsampled copy.
        dimensions: tuple[int, int] | None = None
        delivery: _ImageDelivery | None = None

        if kind == "image":
            sniffed = sniff_image_dimensions(data)
            dimensions = (sniffed.width, sniffed.height) if sniffed else None

            # Resolve region_pct to pixel coordinates if provided
            region = params.region
            if params.region_pct is not None:
                if dimensions is None:
                    return ToolError(
                        message=f"Cannot resolve region_pct '{params.region_pct}': the image "
                        "dimensions could not be determined. Use region with pixel "
                        "coordinates instead.",
                        brief="Invalid region_pct",
                    )
                parts = params.region_pct.split(",")
                if len(parts) != 4:
                    return ToolError(
                        message=f"Invalid region_pct '{params.region_pct}'. "
                        "Format: 'x,y,width,height' with each value 0-100.",
                        brief="Invalid region_pct",
                    )
                try:
                    pct_x, pct_y, pct_w, pct_h = map(float, parts)
                    orig_w, orig_h = dimensions
                    region = Region(
                        x=int(orig_w * pct_x / 100.0),
                        y=int(orig_h * pct_y / 100.0),
                        width=max(1, int(orig_w * pct_w / 100.0)),
                        height=max(1, int(orig_h * pct_h / 100.0)),
                    )
                except (ValueError, ZeroDivisionError):
                    return ToolError(
                        message=f"Invalid region_pct '{params.region_pct}'. "
                        "Format: 'x,y,width,height' with each value 0-100.",
                        brief="Invalid region_pct",
                    )

            # Resolve max_edge: use params.max_dimension if set, else model default
            if params.max_dimension is not None:
                max_edge = params.max_dimension
            else:
                max_edge = resolve_max_image_edge_px(self._max_context_size)
            read_byte_budget = resolve_read_image_byte_budget(self._max_context_size)

            if region is not None:
                # Explicit crop: read a rectangle of the original back,
                # typically at full fidelity, so a prior downsampled view
                # can be zoomed into.
                outcome = crop_image_for_model(
                    data,
                    file_type.mime_type,
                    CropRegion(
                        x=region.x,
                        y=region.y,
                        width=region.width,
                        height=region.height,
                    ),
                    skip_resize=bool(params.full_resolution),
                    max_edge=max_edge,
                )
                if not outcome.ok:
                    return ToolError(
                        message=f"Cannot read region from `{params.file_path}`: {outcome.error}",
                        brief="Cannot read region",
                    )
                part = ImageURLPart(
                    image_url=ImageURLPart.ImageURL(
                        url=_to_data_url(outcome.mime_type, outcome.data)
                    )
                )
                wrapped = wrap_media_part(part, tag="image", attrs={"path": media_path})
                delivery = _ImageDelivery(
                    kind="crop",
                    width=outcome.width,
                    height=outcome.height,
                    byte_length=outcome.final_byte_length,
                    mime_type=outcome.mime_type,
                    region=outcome.region,
                    resized=outcome.resized,
                )
                # The decode is authoritative: it covers formats and
                # nonconforming EXIF the header sniff cannot read, and
                # region coordinates live in the decoded space, so the note
                # must report it.
                dimensions = (outcome.original_width, outcome.original_height)
            elif params.full_resolution:
                # Native resolution on request — but the provider's
                # per-image byte ceiling is a hard limit, so refuse
                # explicitly rather than degrade.
                if len(data) > IMAGE_BYTE_BUDGET:
                    return ToolError(
                        message=_build_full_resolution_limit_error(params.file_path, len(data)),
                        brief="Image too large",
                    )
                part = ImageURLPart(
                    image_url=ImageURLPart.ImageURL(
                        url=_to_data_url(file_type.mime_type, data)
                    )
                )
                wrapped = wrap_media_part(part, tag="image", attrs={"path": media_path})
                delivery = _ImageDelivery(
                    kind="full",
                    width=dimensions[0] if dimensions else 0,
                    height=dimensions[1] if dimensions else 0,
                    byte_length=len(data),
                    mime_type=file_type.mime_type,
                )
            else:
                # Shrink oversized images so a large screenshot neither
                # wastes context tokens nor trips the provider's per-image
                # byte ceiling. The compressor is best-effort and may
                # return the original bytes after a safety guard or codec
                # failure, so enforce both delivery limits before creating
                # any model-visible media part.
                compressed = compress_image_for_model(
                    data,
                    file_type.mime_type,
                    max_edge=max_edge,
                    byte_budget=read_byte_budget,
                )
                if (
                    compressed.final_byte_length > read_byte_budget
                    or max(compressed.width, compressed.height) > max_edge
                ):
                    # The normal compressor could not meet budgets — try the
                    # mip-map fallback (numpy-based 2×2 bilinear averaging).
                    mip_result = _try_mipmap_fallback(
                        data,
                        file_type.mime_type,
                        media_path,
                        max_edge,
                        read_byte_budget,
                        dimensions,
                    )
                    if mip_result is not None:
                        part, delivery = mip_result
                        wrapped = wrap_media_part(part, tag="image", attrs={"path": media_path})
                        # The mipmap decode dimensions are authoritative.
                        dimensions = (
                            compressed.original_width,
                            compressed.original_height,
                        )
                    else:
                        return ToolError(
                            message=_build_image_delivery_limit_error(
                                compressed.final_byte_length, read_byte_budget, max_edge
                            ),
                            brief="Image too large",
                        )
                else:
                    part = ImageURLPart(
                        image_url=ImageURLPart.ImageURL(
                            url=_to_data_url(compressed.mime_type, compressed.data)
                        )
                    )
                    wrapped = wrap_media_part(part, tag="image", attrs={"path": media_path})
                    delivery = _ImageDelivery(
                        kind="downsampled" if compressed.changed else "untouched",
                        width=compressed.width,
                        height=compressed.height,
                        byte_length=compressed.final_byte_length,
                        mime_type=compressed.mime_type,
                    )
                    if compressed.changed:
                        # Same as the crop path: once a decode happened, its
                        # dimensions are authoritative over the header sniff.
                        dimensions = (compressed.original_width, compressed.original_height)
        else:
            from kosong.chat_provider.kimi import Kimi

            if (llm := self._runtime.llm) and isinstance(llm.chat_provider, Kimi):
                part = await llm.chat_provider.files.upload_video(
                    data=data,
                    mime_type=file_type.mime_type,
                )
                wrapped = wrap_media_part(part, tag="video", attrs={"path": media_path})
            else:
                data_url = _to_data_url(file_type.mime_type, data)
                part = VideoURLPart(video_url=VideoURLPart.VideoURL(url=data_url))
                wrapped = wrap_media_part(part, tag="video", attrs={"path": media_path})

        note = build_media_note(
            kind=kind,
            mime_type=file_type.mime_type,
            byte_size=size,
            dimensions=dimensions,
            delivery=delivery,
        )

        # Prepend delivery summary to output so the model sees it before the image
        if delivery is not None:
            preview = (
                f"[Image: {delivery.kind}, {delivery.width}x{delivery.height}, "
                f"{delivery.byte_length} bytes]\n"
            )
            if isinstance(wrapped, list):
                wrapped = [TextPart(text=preview)] + wrapped
            else:
                wrapped = f"{preview}{wrapped}"

        return ToolOk(output=wrapped, message=note)

    def _media_dedup_key(
        self,
        runtime_scope: str,
        canonical_path: str,
        fingerprint: tuple[int, int, str],
        params: Params,
    ) -> tuple[object, ...]:
        mtime_ns, size, digest = fingerprint
        return (
            runtime_scope,
            canonical_path,
            mtime_ns,
            size,
            digest,
            _normalize_region_norm(params.region),
            _normalize_region_pct(params.region_pct),
            bool(params.full_resolution),
            bool(params.info_only),
            params.max_dimension,
            bool(params.auto_convert),
        )

    @staticmethod
    def _find_loaded_entry(
        cache: ResultDedupCache,
        info_key: tuple[object, ...],
        current_history_len: int | None,
    ) -> DedupEntry | None:
        """Find a cached full-media read for the same file fingerprint."""
        prefix = info_key[:5]  # runtime_scope, canonical_path, mtime, size, digest
        for entry in cache.iter_namespace("read_image"):
            if len(entry.key) < 9:
                continue
            if entry.key[:5] != prefix:
                continue
            if bool(entry.key[8]):  # info_only entry, not a loaded media entry
                continue
            if (
                current_history_len is not None
                and entry.history_len > max(0, current_history_len)
            ):
                continue
            return entry
        return None

    async def _dedup_lookup(
        self, path: KaosPath, params: Params, file_type: FileType
    ) -> tuple[ToolReturnValue | None, _MediaDedupState | None]:
        """Check the cross-turn media dedup cache before decoding media.

        Returns ``(hit_result_or_None, record_state_or_None)``.  Only an
        active conversation context (a live ``KimiSoul`` context) with dedup
        enabled participates; every step is failure-isolated.
        """
        try:
            if not dedup_enabled(self._runtime):
                return None, None
            context_obj, turn_id, current_history_len = get_active_context_info(
                self._runtime
            )
            if context_obj is None:
                return None, None
            session = getattr(self._runtime, "session", None)
            if session is None:
                return None, None
            canonical = canonical_path_str(str(path))
            if is_sensitive_file(canonical):
                return None, None
            fingerprint = await asyncio.to_thread(
                compute_file_fingerprint,
                str(path),
                max_full_hash_bytes=MAX_FULL_HASH_BYTES,
            )
            if fingerprint is None:
                return None, None
            cache = get_result_dedup_cache(session)
            if cache is None:
                return None, None
            runtime_scope = make_runtime_scope(self._runtime)
            key = self._media_dedup_key(runtime_scope, canonical, fingerprint, params)
            state = _MediaDedupState(
                session=session,
                cache=cache,
                runtime_scope=runtime_scope,
                key=key,
                canonical_path=canonical,
                digest=fingerprint[2],
                source_size=fingerprint[1],
                turn=cache.turn_number(turn_id),
                history_len=current_history_len or 0,
            )
            if params.force_reread:
                return None, state
            if params.info_only:
                loaded = self._find_loaded_entry(cache, key, current_history_len)
                if loaded is not None:
                    pointer = format_dedup_pointer(
                        "read_image",
                        loaded,
                        verb="already loaded",
                        extra=", metadata available in context",
                    )
                    display_path = params.file_path.replace("\\", "/")
                    record_dedup_saved_tokens(
                        session,
                        canonical,
                        original_tokens=loaded.tokens,
                        pointer_text=pointer,
                        files_retrieved=(display_path,),
                    )
                    return (
                        ToolOk(
                            output=pointer,
                            message=pointer,
                            brief="Media already loaded",
                        ),
                        state,
                    )
            entry = cache.lookup(
                "read_image", key, current_history_len=current_history_len
            )
            if entry is not None:
                pointer = format_dedup_pointer("read_image", entry, verb="unchanged")
                display_path = params.file_path.replace("\\", "/")
                record_dedup_saved_tokens(
                    session,
                    canonical,
                    original_tokens=entry.tokens,
                    pointer_text=pointer,
                    files_retrieved=(display_path,),
                )
                return (
                    ToolOk(
                        output=pointer,
                        message=pointer,
                        brief=f"{file_type.kind.capitalize()} unchanged",
                    ),
                    state,
                )
            return None, state
        except Exception:
            return None, None

    def _record_media_dedup(
        self,
        state: _MediaDedupState,
        result: ToolOk,
        params: Params,
        file_type: FileType,
    ) -> None:
        try:
            lines_count, tokens = _media_output_tokens(result)
            state.cache.record(
                DedupEntry(
                    key=state.key,
                    namespace="read_image",
                    runtime_scope=state.runtime_scope,
                    content_xxh64=state.digest,
                    turn=state.turn,
                    history_len=state.history_len,
                    lines=lines_count,
                    bytes_count=state.source_size,
                    tokens=tokens,
                    canonical_path=state.canonical_path,
                    meta={
                        "mime": file_type.mime_type,
                        "size": state.source_size,
                        "info_only": bool(params.info_only),
                        "display_path": params.file_path.replace("\\", "/"),
                    },
                )
            )
        except Exception:
            pass

    @override
    async def __call__(self, params: Params) -> ToolReturnValue:
        server_info: str | None = None
        if getattr(params, "connect", False):
            try:
                work_dir = getattr(self, "_work_dir", None)
                server_info = await before_tool(
                    "read_image",
                    "read",
                    path=params.file_path,
                    paths=None,
                    cwd=str(work_dir) if work_dir is not None else None,
                )
            except Exception:
                server_info = None
        ret = await self._call_core(params)
        if server_info:
            ret = ret.model_copy(update={"message": merge_message(ret.message, server_info)})
        return ret

    async def _call_core(self, params: Params) -> ToolReturnValue:
        if not params.file_path:
            return ToolError(
                message="File path cannot be empty.",
                brief="Empty file path",
            )

        exit_stack = contextlib.AsyncExitStack()
        try:
            p = kaos_path_from_tool_input(params.file_path, self._work_dir)
            if err := await self._validate_path(p, params.file_path):
                return err
            p = p.canonical()

            if not await p.exists():
                return ToolError(
                    message=f"`{params.file_path}` does not exist.",
                    brief="File not found",
                )
            if not await p.is_file():
                return ToolError(
                    message=f"`{params.file_path}` is not a file.",
                    brief="Invalid path",
                )

            # For media input, the bytes are authoritative; the extension is
            # only a fallback for formats that cannot be sniffed from the
            # header.
            header = await p.read_bytes(MEDIA_SNIFF_BYTES)
            file_type = detect_file_type(str(p), header=header)
            if file_type.kind == "text":
                return ToolError(
                    message=f"`{params.file_path}` is a text file. Use read to read text files.",
                    brief="Unsupported file type",
                )
            if file_type.kind == "unknown":
                return ToolError(
                    message=(
                        f"`{params.file_path}` is not a readable image or video file. "
                        "Read it with shell/Python/MCP tools instead; install any required "
                        "third-party packages in a venv."
                    ),
                    brief="File not readable",
                )

            if file_type.kind == "image" and "image_in" not in self._capabilities:
                return ToolError(
                    message=(
                        "The current model does not support image input. "
                        "Tell the user to use a model with image input capability."
                    ),
                    brief="Unsupported media type",
                )
            if file_type.kind == "video" and "video_in" not in self._capabilities:
                return ToolError(
                    message=(
                        "The current model does not support video input. "
                        "Tell the user to use a model with video input capability."
                    ),
                    brief="Unsupported media type",
                )

            dedup_hit, dedup_state = await self._dedup_lookup(p, params, file_type)
            if dedup_hit is not None:
                return dedup_hit
              # Formats outside the provider-accepted set (AVIF, HEIC, BMP,
              # TIFF, ICO, …) must never reach the model: once the image_url
              # lands in the history every subsequent request in the session
              # is rejected. Refuse with a conversion command for the
              # execution environment instead — the model can run it through
              # the platform shell tool (`bash` / `pwsh`) under the normal
              # permission flow and read the converted file.
            if file_type.kind == "image" and not is_model_accepted_image_mime(
                file_type.mime_type
            ):
                if params.auto_convert:
                    # Auto-convert unsupported format to PNG.  The converted
                    # file has a fixed sibling name, so concurrent reads of the
                    # same source (or a direct tool operation on the derived
                    # path) serialize on the shared path lock and publish the
                    # PNG atomically.  The lock is held until the read finishes
                    # so the converted bytes cannot be replaced underneath us.
                    import io

                    from PIL import Image as PILImage

                    converted_path_str = str(p) + ".converted.png"
                    keys = file_lock_keys(p, converted_path_str)
                    await exit_stack.enter_async_context(keyed_locks(keys))
                    try:
                        full_data = await p.read_bytes()
                        pil_image = PILImage.open(io.BytesIO(full_data))
                        converted_buf = io.BytesIO()
                        pil_image.save(converted_buf, format="PNG")
                        await atomic_write_bytes_async(
                            Path(converted_path_str), converted_buf.getvalue()
                        )
                        p = KaosPath(converted_path_str)
                        file_type = FileType(kind="image", mime_type="image/png")
                    except Exception as conv_e:
                        return ToolError(
                            message=f"Failed to convert `{params.file_path}` to PNG: {conv_e}. "
                            + build_image_conversion_guidance(
                                params.file_path, file_type.mime_type, self._os_kind()
                            ),
                            brief="Conversion failed",
                        )
                else:
                    return ToolError(
                        message=build_image_conversion_guidance(
                            params.file_path, file_type.mime_type, self._os_kind()
                        ),
                        brief="Unsupported image format",
                    )

            stat = await p.stat()
            size = stat.st_size
            if size == 0:
                return ToolError(
                    message=f"`{params.file_path}` is empty.",
                    brief="Empty file",
                )
            max_media_bytes = self._max_media_megabytes << 20
            if size > max_media_bytes:
                return ToolError(
                    message=(
                        f"`{params.file_path}` is {size} bytes, which exceeds the max "
                        f"{self._max_media_megabytes}MB bytes for media files."
                    ),
                    brief="File too large",
                )

            if file_type.kind == "video" and (
                params.region is not None or params.full_resolution
            ):
                return ToolError(
                    message="region and full_resolution apply only to image files.",
                    brief="Invalid parameters",
                )

            if (
                file_type.kind == "image"
                and size > MAX_IMAGE_DECODE_BYTES
                and (params.region is not None or params.full_resolution)
            ):
                return ToolError(
                    message=_build_image_decode_limit_error(
                        size, _platform_shell_name(self._runtime)
                    ),
                    brief="Image too large",
                )

            if (
                file_type.kind == "image"
                and params.region is None
                and params.full_resolution
                and size > IMAGE_BYTE_BUDGET
            ):
                return ToolError(
                    message=_build_full_resolution_limit_error(params.file_path, size),
                    brief="Image too large",
                )

            result = await self._read_media(p, file_type, params, size)
            if dedup_state is not None and isinstance(result, ToolOk):
                self._record_media_dedup(dedup_state, result, params, file_type)
            return result
        except Exception as e:
            logger.warning("read_image failed: {path}: {error}", path=params.file_path, error=e)
            return ToolError(
                message=f"Failed to read {params.file_path}. Error: {e}",
                brief="Failed to read file",
            )
        finally:
            await exit_stack.aclose()
