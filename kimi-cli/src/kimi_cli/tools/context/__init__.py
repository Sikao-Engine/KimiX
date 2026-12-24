"""Tools for introspecting and compacting conversation context."""
from __future__ import annotations

from typing import ClassVar

from kimi_cli.soul import get_current_soul_or_none
from kimi_cli.soul.compaction import CompactMode
from kimi_cli.soul.kimisoul import KimiSoul
from kimi_cli.utils.keyed_lock import keyed_lock
from pydantic import BaseModel, Field, model_validator

from kosong.tooling import CallableTool2, ToolError, ToolOk, ToolReturnValue

# Hard floor: refuse to compact while context usage is below this ratio.
MIN_CONTEXT_USAGE = 0.15


class CompactParams(BaseModel):
    instruction: str | None = Field(
        default=None,
        description="Optional instruction guiding what to preserve during compaction.",
    )
    mode: str = Field(
        default="auto",
        description=(
            "Compaction style. "
            "'retentive' (default): keep more detail, use when context is moderately full. "
            "'balanced': structured summary, use when context is very full. "
            "'aggressive': shortest summary, use only when critically low on context. "
            "'technical': emphasize code, errors, and design decisions. "
            "'auto': pick based on current context usage. "
            "Does not affect preserve depth or cascade behavior."
        ),
    )

    _COOLDOWN_STEPS = 5

    @model_validator(mode="after")
    def _resolve_mode(self) -> "CompactParams":
        """Resolve 'auto' mode based on current context usage."""
        if self.mode == "auto":
            soul = get_current_soul_or_none()
            if soul is not None:
                usage = soul.status.context_usage
                if usage > 0.9:
                    self.mode = "aggressive"
                elif usage > 0.75:
                    self.mode = "balanced"
                else:
                    self.mode = "retentive"
        return self


class compact(CallableTool2):  # noqa: N801
    name = "compact"
    brief_description: ClassVar[str] = "Compact the conversation context to free tokens."
    description = (
        "Compact / summarize the conversation context to reduce token usage. "
        "Call when context usage is high to free up context. "
        "Optionally pass an instruction and a compaction mode. "
        "[IMPORTANT] Do not call more than once every 5 steps, or below 70% usage. "
        "Rejected below 15%."
    )
    params = CompactParams

    async def __call__(self, params: CompactParams) -> ToolReturnValue:
        soul = get_current_soul_or_none()
        if not isinstance(soul, KimiSoul):
            return ToolError(
                message="No active KimiSoul to compact.",
                output="",
                brief="No active soul",
            )

        # Serialize the whole check -> compact -> cooldown-update sequence per
        # soul/session so two concurrent tool calls cannot both pass the
        # cooldown check and compact the same context at once.
        runtime = getattr(soul, "_runtime", None)
        session = getattr(runtime, "session", None) if runtime is not None else None
        session_id = getattr(session, "id", None) if session is not None else None
        lock_key = f"compact:{session_id}" if session_id else f"compact:soul:{id(soul)}"
        async with keyed_lock(lock_key):
            # Hard floor: refuse to compact while context usage is not high enough.
            usage = soul.status.context_usage
            if usage < MIN_CONTEXT_USAGE:
                return ToolError(
                    message=(
                        f"Context usage is only {usage:.0%}, not high enough to compact "
                        f"(min {MIN_CONTEXT_USAGE:.0%}). Skip until usage grows."
                    ),
                    output="",
                    brief="Usage too low to compact",
                )

            # Cooldown check
            current_step = soul.status.step_count if hasattr(soul.status, "step_count") else 0
            last_compact = soul.custom_data.get("last_compact_step", 0) if hasattr(soul, "custom_data") else 0
            if hasattr(soul, "custom_data") and current_step - last_compact < 5:
                return ToolError(
                    message=(
                        f"Compact called too soon ({current_step - last_compact} steps ago). "
                        "Wait at least 5 steps between compactions."
                    ),
                    brief="Compaction too frequent",
                )

            # Resolve mode string to CompactMode enum
            mode_map = {
                "retentive": CompactMode.RETENTIVE,
                "balanced": CompactMode.BALANCED,
                "aggressive": CompactMode.AGGRESSIVE,
                "technical": CompactMode.TECHNICAL,
            }
            resolved_mode = mode_map.get(params.mode, CompactMode.RETENTIVE)

            try:
                await soul.compact_context(
                    manual=True,
                    custom_instruction=params.instruction or "",
                    avoid_cascade=True,
                    mode=resolved_mode,
                )
                # Update cooldown
                if hasattr(soul, "custom_data"):
                    soul.custom_data["last_compact_step"] = current_step
            except Exception as exc:
                return ToolError(
                    message=str(exc),
                    output="",
                    brief="Compaction failed",
                )

        return ToolOk(
            output="Compaction completed.",
            message=(
                "Compaction completed. "
                "[IMPORTANT] Do not call again until usage exceeds 70%."
            ),
        )
