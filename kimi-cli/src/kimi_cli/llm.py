from __future__ import annotations

import contextlib
import os
import types
import uuid
from collections import Counter, deque
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast, get_args

import orjson
import regex as re
from kosong.chat_provider import ChatProvider, ChatProviderError, StreamedMessagePart
from kosong.message import TextPart, ThinkPart
from pydantic import SecretStr

from kimi_cli.constant import get_user_agent
from kimi_cli.utils.logging import logger

if TYPE_CHECKING:
    from kosong.chat_provider import StreamedMessage, TokenUsage
    from kosong.message import Message
    from kosong.tooling import Tool
    from kimi_cli.auth.oauth import OAuthManager
    from kimi_cli.config import Config, LLMModel, LLMProvider

type ProviderType = Literal[
    "kimi",
    "xai",
    "openai_legacy",
    "openai_responses",
    "anthropic",
    "google_genai",  # for backward-compatibility, equals to `gemini`
    "gemini",
    "vertexai",
    # Hermes-ported OpenAI-compatible providers
    "ai-gateway",
    "alibaba",
    "alibaba-coding-plan",
    "arcee",
    "azure-foundry",
    "copilot",
    "custom",
    "deepinfra",
    "deepseek",
    "fireworks",
    "gmi",
    "huggingface",
    "kilocode",
    "kimi-coding",
    "nous",
    "novita",
    "nvidia",
    "ollama-cloud",
    "opencode-zen",
    "openrouter",
    "qwen-oauth",
    "stepfun",
    "upstage",
    "xiaomi",
    "zai",
    # Hermes-ported special-mode providers
    "actual",
    "bedrock",
    "minimax",
    "openai-codex",
    "vertex",
    "copilot-acp",
    "_echo",
    "_scripted_echo",
    "_chaos",
]

type ModelCapability = Literal["image_in", "video_in", "thinking", "always_thinking"]
ALL_MODEL_CAPABILITIES: set[ModelCapability] = set(get_args(ModelCapability.__value__))

# Recognized names for the Kimi coding model. Both `kimi-for-coding` and
# `kimi-for-coding-highspeed` are supported; `kimi-code` is kept as an alias.
_KIMI_FOR_CODING_NAMES = {
    "kimi-for-coding",
    "kimi-for-coding-highspeed",
    "kimi-code",
}


@dataclass(slots=True)
class LLM:
    chat_provider: ChatProvider
    max_context_size: int
    capabilities: set[ModelCapability]
    model_config: LLMModel | None = None
    provider_config: LLMProvider | None = None

    @property
    def model_name(self) -> str:
        return self.chat_provider.model_name


_OUTPUT_TOKEN_PROVIDERS: frozenset[str] = frozenset({"openai-responses", "google_genai", "xai"})
"""Providers that name the completion-token cap ``max_output_tokens``.

All other providers use ``max_tokens``.
"""

_OUTPUT_TOKEN_KWARGS: tuple[str, ...] = (
    "max_output_tokens",
    "max_completion_tokens",
    "max_tokens",
)
"""Generation-kwarg keys that cap completion tokens, most specific first.

``max_completion_tokens`` is the modern OpenAI key used for reasoning models;
``max_output_tokens`` is the Responses/GenAI key; ``max_tokens`` is the legacy
alias.
"""


def output_token_kwarg_name(chat_provider: ChatProvider) -> str:
    """Return the generation-kwarg key that caps completion tokens.

    Prefer the key the provider actually stores in ``_generation_kwargs``:
    ``openai_legacy`` thinking requests use ``max_completion_tokens`` while
    non-thinking ones use ``max_tokens``, and adding the other key would make
    the request carry both aliases (which some OpenAI-compatible endpoints
    reject). Only fall back to the provider-name convention when no key is set.
    """
    generation_kwargs = getattr(chat_provider, "_generation_kwargs", None)
    if isinstance(generation_kwargs, dict):
        for key in _OUTPUT_TOKEN_KWARGS:
            if generation_kwargs.get(key) is not None:
                return key
    name = getattr(chat_provider, "name", "")
    return "max_output_tokens" if name in _OUTPUT_TOKEN_PROVIDERS else "max_tokens"


def effective_max_output_tokens(chat_provider: ChatProvider) -> int | None:
    """Return the completion-token cap the *next* request will actually use.

    ``config.max_tokens`` is only the configured value: the live cap lives in
    the provider's generation kwargs and can drift from the configuration.
    ``KimiSoul._before_step_retry_sleep`` raises it (x1.5 per think-only retry)
    without touching the config, and providers inject their own default when no
    budget is configured. Reading the live value keeps the compaction
    reservation and the per-request output clamp in sync with what the provider
    is really asked for.

    Returns ``None`` when the provider exposes no cap at all (callers resolve it
    with :func:`kimi_cli.soul.context_budget.resolve_max_output_tokens`).
    """
    generation_kwargs = getattr(chat_provider, "_generation_kwargs", None)
    if isinstance(generation_kwargs, dict):
        for key in _OUTPUT_TOKEN_KWARGS:
            value = generation_kwargs.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
    completion_cap = getattr(chat_provider, "max_completion_tokens", None)
    if (
        isinstance(completion_cap, int)
        and not isinstance(completion_cap, bool)
        and completion_cap > 0
    ):
        return completion_cap
    return None


def with_output_budget_cap(
    chat_provider: ChatProvider, max_output_tokens: int | None
) -> ChatProvider:
    """Return a provider copy whose request output budget is at most *max_output_tokens*.

    Caps already present in the provider's generation kwargs
    (``max_output_tokens`` / ``max_completion_tokens`` / ``max_tokens``) are
    tightened, so provider-specific wire formats stay intact.  When the provider
    stores **no** output-cap key at all, the provider-appropriate key is added
    via ``with_generation_kwargs`` — otherwise a provider default larger than
    the remaining window would silently break the
    ``input + output + margin <= window`` invariant.  The original provider is
    never mutated: multiple subagents and the background compaction task share
    it.
    """
    if max_output_tokens is None or max_output_tokens <= 0:
        return chat_provider
    generation_kwargs = getattr(chat_provider, "_generation_kwargs", None)
    if not isinstance(generation_kwargs, dict):
        return chat_provider
    updates: dict[str, int] = {}
    has_existing_cap = False
    for key in _OUTPUT_TOKEN_KWARGS:
        value = generation_kwargs.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            has_existing_cap = True
            if value > max_output_tokens:
                updates[key] = max_output_tokens
    if not has_existing_cap:
        updates[output_token_kwarg_name(chat_provider)] = int(max_output_tokens)
    if not updates:
        return chat_provider
    with_generation_kwargs = getattr(chat_provider, "with_generation_kwargs", None)
    if not callable(with_generation_kwargs):
        return chat_provider
    try:
        return clone_provider_with_generation_kwargs(chat_provider, **updates)
    except Exception:  # noqa: BLE001 — clamping is best-effort; never break the request
        return chat_provider


def with_raised_output_budget(
    chat_provider: ChatProvider, min_output_tokens: int | None
) -> ChatProvider:
    """Return a provider copy whose completion budget is at least *min_output_tokens*.

    Used by the think-only retry escalation.  Operates on a clone so the shared
    runtime provider (and every other caller such as background compaction or
    subagents) is never mutated; the raised budget lives for this step's
    retries only.  Existing output-cap keys are raised together (keeps
    ``max_tokens`` / ``max_completion_tokens`` pairs consistent); when no key is
    stored, the provider-appropriate key is added.
    """
    if min_output_tokens is None or min_output_tokens <= 0:
        return chat_provider
    generation_kwargs = getattr(chat_provider, "_generation_kwargs", None)
    if not isinstance(generation_kwargs, dict):
        return chat_provider
    if not callable(getattr(chat_provider, "with_generation_kwargs", None)):
        return chat_provider
    target = int(min_output_tokens)
    updates: dict[str, int] = {}
    has_existing_cap = False
    for key in _OUTPUT_TOKEN_KWARGS:
        value = generation_kwargs.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            has_existing_cap = True
            if value < target:
                updates[key] = target
    if not has_existing_cap:
        updates[output_token_kwarg_name(chat_provider)] = target
    if not updates:
        return chat_provider
    try:
        return clone_provider_with_generation_kwargs(chat_provider, **updates)
    except Exception:  # noqa: BLE001 — escalation is best-effort
        return chat_provider


def _unpack_loop_detection_state(
    state: object,
) -> tuple[int, int, int, int, int | None, int] | None:
    if not isinstance(state, tuple) or len(state) not in (5, 6, 7, 8):
        return None
    _, _, char_threshold, word_threshold, word_window = state[:5]
    phrase_threshold = state[5] if len(state) >= 6 else _DEFAULT_PHRASE_THRESHOLD
    sentence_window = state[6] if len(state) >= 7 else None
    max_phrase_chars = state[7] if len(state) >= 8 else _DEFAULT_MAX_PHRASE_CHARS
    return (
        char_threshold,
        word_threshold,
        word_window,
        phrase_threshold,
        sentence_window,
        max_phrase_chars,
    )


def clone_provider_with_generation_kwargs(
    chat_provider: ChatProvider, **kwargs: object
) -> ChatProvider:
    """Clone *chat_provider* with updated generation kwargs, preserving loop detection.

    ``_wrap_generate_with_loop_detection`` replaces the instance's ``generate``
    with a closure over the *original* provider. A shallow copy made by
    ``with_generation_kwargs`` then carries a ``generate`` that still calls the
    original provider — silently ignoring the copy's updated kwargs (this broke
    both the compaction summary cap and the per-request output clamp). Rebind
    the loop-detection wrapper to the new copy with the copy's class-level
    ``generate`` implementation.
    """
    cloned = chat_provider.with_generation_kwargs(**kwargs)  # type: ignore[attr-defined]
    state = getattr(chat_provider, "_loop_detection_state", None)
    unpacked = _unpack_loop_detection_state(state)
    if unpacked is not None:
        original_func, original_bound = state[:2]
        char_threshold, word_threshold, word_window, phrase_threshold, sentence_window, limit = (
            unpacked
        )
        if original_func is not None:
            bound = types.MethodType(original_func, cloned)
        else:
            original_method_func = getattr(original_bound, "__func__", None)
            bound = (
                types.MethodType(original_method_func, cloned)
                if original_method_func is not None
                else original_bound
            )
        _install_loop_detection_wrapper(
            cloned,
            bound,
            char_threshold=char_threshold,
            word_threshold=word_threshold,
            word_window=word_window,
            phrase_threshold=phrase_threshold,
            sentence_window=sentence_window,
            max_phrase_chars=limit,
        )
    return cloned


def with_thinking_effort(
    chat_provider: ChatProvider, effort: str | None
) -> ChatProvider:
    """Return a per-step provider clone with ``thinking_effort`` set, guarded.

    Used by adaptive reasoning on the per-step clone only: the shared
    runtime provider is never mutated.  Preserves the multi-account rotation
    guard (re-wraps the cloned inner provider) and rebinds the loop-detection
    wrapper to the clone, mirroring :func:`clone_provider_with_generation_kwargs`.
    """
    try:
        if not isinstance(effort, str) or not effort.strip():
            return chat_provider
        guard: Any | None = None
        inner: Any = chat_provider
        try:
            from kimix.utils.api_key_guard import ApiKeyRotationGuard

            if isinstance(chat_provider, ApiKeyRotationGuard):
                guard = chat_provider
                inner = chat_provider.inner
        except Exception:
            guard = None
        with_thinking = getattr(inner, "with_thinking", None)
        if not callable(with_thinking):
            return chat_provider
        cloned_inner = with_thinking(effort)  # type: ignore[arg-type]
        if cloned_inner is None or cloned_inner is inner:
            return chat_provider
        state = getattr(inner, "_loop_detection_state", None)
        unpacked = _unpack_loop_detection_state(state)
        if unpacked is not None:
            original_func, original_bound = state[:2]
            char_threshold, word_threshold, word_window, phrase_threshold, sentence_window, limit = (
                unpacked
            )
            if original_func is not None:
                bound = types.MethodType(original_func, cloned_inner)
            else:
                original_method_func = getattr(original_bound, "__func__", None)
                bound = (
                    types.MethodType(original_method_func, cloned_inner)
                    if original_method_func is not None
                    else original_bound
                )
            _install_loop_detection_wrapper(
                cloned_inner,
                bound,
                char_threshold=char_threshold,
                word_threshold=word_threshold,
                word_window=word_window,
                phrase_threshold=phrase_threshold,
                sentence_window=sentence_window,
                max_phrase_chars=limit,
            )
        if guard is not None:
            try:
                return type(guard)(cloned_inner, guard.provider_dict)
            except Exception:
                return cloned_inner
        return cloned_inner
    except Exception:  # noqa: BLE001 — adaptive reasoning is best-effort
        return chat_provider


_DEFAULT_PHRASE_THRESHOLD = 1000
_DEFAULT_MAX_PHRASE_CHARS = 512
_SENTENCE_END_RUN_RE = re.compile(r"[.!?。！？\n]+")
# Terminators that always end a sentence/line regardless of the following
# character: newlines and CJK punctuation (CJK text is written without spaces).
_UNCONDITIONAL_SENTENCE_ENDS = frozenset("。！？\n")
# Minimum alphanumeric characters for a fragment to count as a "sentence".
# Bare punctuation and tiny fragments (".", "。", "OK.") are excluded from
# sentence counters: e.g. each "..." used to emit two extra standalone "."
# sentences, so ~500 ellipses falsely tripped the 1000x sentence rule. Genuine
# consecutive loops of short fragments are still caught by the block detector.
# A fragment made only of digits is not a sentence either.
_MIN_SENTENCE_ALNUM_CHARS = 8
# Scattered (non-consecutive) repeats are counted only inside a bounded sliding
# window of recent sentences, never cumulatively over the whole stream.
_MIN_SENTENCE_WINDOW = 50
_SENTENCE_WINDOW_MULTIPLIER = 2
_BLOCK_ANCHOR_CHARS = 12


def _is_word_char(char: str) -> bool:
    """Whether *char* extends a space-delimited word/token.

    CJK/Kana/Hangul characters are deliberately treated as their own word
    boundary: CJK text has no spaces, so requiring whitespace around a repeated
    CJK block would disable delimiter-less CJK loop detection.
    """
    if not char:
        return False
    if char == "_":
        return True
    return char.isalnum() and ord(char) < 0x2E80


class LoopDetectedError(ChatProviderError):
    """Raised when the LLM stream repeats a character, word, or sentence too many times.

    An infinite repetition loop is an LLM provider-side decoding bug. The
    looping stream is aborted immediately (without step retries or session
    restarts); callers can then recover in-turn with a nudge or fail over to a
    backup provider while keeping the session alive.
    """


def format_loop_fallback_text(user_requirement: str = "") -> str:
    """Graceful user-facing message when loop recovery and failover are exhausted.

    Ends the turn cleanly so the session stays open and ready for the user's
    next instruction instead of surfacing a raw provider crash.
    """
    lines = [
        "The model provider got stuck in an infinite repetition loop, so I stopped "
        "that response and discarded the repeated output."
    ]
    if user_requirement.strip():
        lines.append(f"\nOriginal request: {user_requirement.strip()}")
    lines.append(
        "\nYour session and prior progress are intact. Rephrase or narrow the request, "
        "or switch to another model/provider, and I can continue."
    )
    return "\n".join(lines)


# Providers can be shared by sessions with different loop controls.
stream_loop_guard: ContextVar[bool] = ContextVar("stream_loop_guard", default=True)


class TextLoopDetector:
    """Detect character, word, and sentence/phrase loops in streamed text.

    Covers four complementary shapes of provider runaway loops:

    1. A single non-whitespace character repeated ``char_threshold`` times.
    2. A single token repeated ``word_threshold`` times inside a sliding window.
    3. The same normalized sentence/line (with at least
       ``_MIN_SENTENCE_ALNUM_CHARS`` alphanumeric characters) repeated
       ``phrase_threshold`` times consecutively, or scattered within a bounded
       sliding window of recent sentences.
    4. Any consecutive repeating character block (a word, a phrase, a
       multi-sentence cycle, punctuation runs, or delimiter-less CJK text) of
       length ``1..max_phrase_chars`` repeated ``phrase_threshold`` times.

    All state is bounded: a sliding word window, a sliding sentence window,
    and a ``2 * max_phrase_chars`` tail buffer. Memory never grows with the
    total length of the response.
    """

    def __init__(
        self,
        char_threshold: int = 500,
        word_threshold: int = 500,
        word_window: int = 10,
        phrase_threshold: int = _DEFAULT_PHRASE_THRESHOLD,
        max_phrase_chars: int = _DEFAULT_MAX_PHRASE_CHARS,
        sentence_window: int | None = None,
    ) -> None:
        self.char_threshold = max(1, char_threshold)
        self.word_threshold = max(1, word_threshold)
        self.word_window = max(1, word_window)
        self.phrase_threshold = max(1, phrase_threshold)
        self.max_phrase_chars = max(1, max_phrase_chars)
        self.sentence_window = max(
            1,
            sentence_window
            if sentence_window is not None
            else max(
                _MIN_SENTENCE_WINDOW,
                self.phrase_threshold * _SENTENCE_WINDOW_MULTIPLIER,
            ),
        )
        self.last_reason: str = ""
        self._char_run_char: str = ""
        self._char_run_length: int = 0
        self._pending: str = ""
        self._window: deque[str] = deque(maxlen=self.word_window)
        self._counts: Counter[str] = Counter()
        self._last_word: str = ""
        self._word_streak: int = 0
        self._sentence_buf: str = ""
        self._sentence_overflow: bool = False
        self._sentence_pending: bool = False
        self._sentence_pending_prev: str = ""
        self._last_sentence: str = ""
        self._sentence_streak: int = 0
        self._sentence_window: deque[str] = deque(maxlen=self.sentence_window)
        self._sentence_counts: Counter[str] = Counter()
        self._block_buf: str = ""
        self._unit: str = ""
        self._unit_matched: int = 0
        self._unit_extra: int = 0
        self._unit_blocked: bool = False

    @staticmethod
    def _env_int(name: str, default: int) -> int:
        """Read a positive integer env var; a missing, malformed or non-positive
        value (e.g. ``KIMIX_LOOP_PHRASE_THRESHOLD=``, ``=abc`` or ``=0`` in a
        shell profile) falls back to *default* instead of crashing the whole
        prompt or making the detector hypersensitive (a threshold of 1 would
        flag every single repetition as a loop)."""
        raw = os.getenv(name, "").strip()
        if not raw:
            return default
        try:
            value = int(raw)
        except ValueError:
            return default
        return value if value > 0 else default

    @staticmethod
    def enabled() -> bool:
        enabled = os.getenv("KIMIX_LOOP_DETECTION_ENABLED")
        if enabled is not None:
            value = enabled.strip().lower()
            if value in {"1", "true", "yes", "on"}:
                return True
            if value in {"0", "false", "no", "off"}:
                return False
        return stream_loop_guard.get()

    @classmethod
    def from_env(cls) -> TextLoopDetector | None:
        """Create a detector only when enabled for this request."""
        return cls._from_thresholds() if cls.enabled() else None

    @classmethod
    def _from_thresholds(cls) -> TextLoopDetector:
        """Load thresholds independently of which turn will use this provider."""
        char_threshold = cls._env_int("KIMIX_LOOP_CHAR_THRESHOLD", 500)
        word_threshold = cls._env_int("KIMIX_LOOP_WORD_THRESHOLD", 500)
        word_window = cls._env_int("KIMIX_LOOP_WORD_WINDOW", 10)
        phrase_threshold = cls._env_int("KIMIX_LOOP_PHRASE_THRESHOLD", _DEFAULT_PHRASE_THRESHOLD)
        max_phrase_chars = cls._env_int("KIMIX_LOOP_MAX_PHRASE_CHARS", _DEFAULT_MAX_PHRASE_CHARS)
        sentence_window = cls._env_int("KIMIX_LOOP_SENTENCE_WINDOW", 0) or None
        return cls(
            char_threshold=char_threshold,
            word_threshold=word_threshold,
            word_window=word_window,
            phrase_threshold=phrase_threshold,
            max_phrase_chars=max_phrase_chars,
            sentence_window=sentence_window,
        )

    def feed(self, text: str) -> bool:
        """Return ``True`` as soon as a loop is detected in *text*."""
        if not text:
            return False

        # 1. Single-character loop: repeated identical non-whitespace characters.
        for char in text:
            if char.isspace():
                self._char_run_char = ""
                self._char_run_length = 0
            elif char == self._char_run_char:
                self._char_run_length += 1
                if self._char_run_length >= self.char_threshold:
                    self.last_reason = (
                        f"character {self._char_run_char!r} repeated "
                        f"{self._char_run_length} times consecutively"
                    )
                    return True
            else:
                self._char_run_char = char
                self._char_run_length = 1

        # 2. Single-word loop: repeated tokens inside a bounded sliding window.
        combined = self._pending + text
        pending_completed = False
        if text[0].isspace() and self._pending:
            if self._add_word(self._pending):
                return True
            pending_completed = True
            self._pending = ""

        tokens = combined.split()
        if text[-1].isspace():
            num_complete = len(tokens)
            new_pending = ""
        else:
            num_complete = len(tokens) - 1 if tokens else 0
            new_pending = tokens[-1] if tokens else ""

        # If the pending word was just completed, it is the first token and has
        # already been counted above.
        start_idx = 1 if pending_completed and tokens else 0
        for token in tokens[start_idx:num_complete]:
            if self._add_word(token):
                return True

        self._pending = new_pending

        # 3. Sentence/line loop: same normalized sentence repeated >= threshold.
        if self._feed_sentences(text):
            return True

        # 4. Phrase / block loop: consecutive repeating character block.
        return self._feed_blocks(text)

    @staticmethod
    def _is_countable_word(word: str) -> bool:
        """A word must contain at least one letter: bare punctuation tokens
        (``.|``) and numeric fragments are not complete words and must never
        drive the word-repeat counters (they used to trip on markdown tables or
        numeric output at low thresholds)."""
        return any(ch.isalpha() for ch in word)

    def _add_word(self, word: str) -> bool:
        if not self._is_countable_word(word):
            return False
        if word == self._last_word:
            self._word_streak += 1
        else:
            self._last_word = word
            self._word_streak = 1
        if self._word_streak >= self.phrase_threshold:
            self.last_reason = (
                f"word {word[:80]!r} repeated {self._word_streak} times consecutively"
            )
            return True
        if len(self._window) == self.word_window:
            oldest = self._window.popleft()
            self._counts[oldest] -= 1
            if self._counts[oldest] <= 0:
                del self._counts[oldest]
        self._window.append(word)
        self._counts[word] += 1
        if self._counts[word] >= self.word_threshold:
            self.last_reason = (
                f"word {word[:80]!r} appeared {self._counts[word]} times "
                f"within {self.word_window} words"
            )
            return True
        return False

    def _finish_sentence(self) -> bool:
        sentence = " ".join(self._sentence_buf.split())
        self._sentence_buf = ""
        if self._is_countable_sentence(sentence) and self._record_sentence(sentence):
            return True
        return False

    @staticmethod
    def _needs_sentence_lookahead(run: str, prev_char: str) -> bool:
        """An ASCII terminator run at the end of a chunk can only be classified
        once the next character is known: ``configuration.management`` must not
        split a single word/token at the dot, even when the stream happens to
        break right after the dot."""
        if any(ch in _UNCONDITIONAL_SENTENCE_ENDS for ch in run):
            return False
        return _is_word_char(prev_char)

    @staticmethod
    def _is_sentence_boundary(run: str, prev_char: str, next_char: str) -> bool:
        if any(ch in _UNCONDITIONAL_SENTENCE_ENDS for ch in run):
            return True
        # A full stop between two word characters is part of the word/token
        # (``file.py``, ``3.14``, ``e.g``), never a sentence boundary.
        if _is_word_char(prev_char) and _is_word_char(next_char):
            return False
        return True

    def _feed_sentences(self, text: str) -> bool:
        # Resolve a deferred terminator run using the first character of this
        # chunk (lookahead across chunk boundaries).
        if self._sentence_pending:
            self._sentence_pending = False
            prev_char = self._sentence_pending_prev
            self._sentence_pending_prev = ""
            if self._is_sentence_boundary("", prev_char, text[0]):
                if self._finish_sentence():
                    return True

        pos = 0
        for match in _SENTENCE_END_RUN_RE.finditer(text):
            start, end = match.start(), match.end()
            piece = text[pos:end]
            run = match.group(0)
            pos = end
            if self._sentence_overflow:
                # Drop the whole run-on segment at its real boundary so its
                # trailing fragment is never recorded as a sentence of its own.
                self._sentence_buf = ""
                self._sentence_overflow = False
                continue
            if start > 0:
                prev_char = text[start - 1]
            elif self._sentence_buf:
                prev_char = self._sentence_buf[-1]
            else:
                prev_char = ""
            self._sentence_buf += piece
            if len(self._sentence_buf) > self.max_phrase_chars:
                # This segment already reached its terminator and is too long;
                # drop it whole and start fresh *after* its terminator.
                self._sentence_buf = ""
                continue
            if self._needs_sentence_lookahead(run, prev_char):
                if end == len(text):
                    self._sentence_pending = True
                    self._sentence_pending_prev = prev_char
                    continue
                next_char = text[end]
            else:
                next_char = text[end] if end < len(text) else ""
            if not self._is_sentence_boundary(run, prev_char, next_char):
                # Terminator inside a word: keep buffering the token.
                continue
            if self._finish_sentence():
                return True
        if not self._sentence_overflow:
            tail = text[pos:]
            if len(self._sentence_buf) + len(tail) > self.max_phrase_chars:
                self._sentence_buf = ""
                self._sentence_overflow = True
                self._sentence_pending = False
                self._sentence_pending_prev = ""
            else:
                self._sentence_buf += tail
        return False

    @staticmethod
    def _is_countable_sentence(sentence: str) -> bool:
        if not sentence:
            return False
        alnum = 0
        has_alpha = False
        for ch in sentence:
            if ch.isalnum():
                alnum += 1
                if ch.isalpha():
                    has_alpha = True
                if alnum >= _MIN_SENTENCE_ALNUM_CHARS and has_alpha:
                    return True
        return False

    def _record_sentence(self, sentence: str) -> bool:
        if sentence == self._last_sentence:
            self._sentence_streak += 1
        else:
            self._last_sentence = sentence
            self._sentence_streak = 1
        if self._sentence_streak >= self.phrase_threshold:
            self.last_reason = (
                f"sentence repeated {self._sentence_streak} times consecutively: "
                f"{sentence[:120]!r}"
            )
            return True
        # Scattered repeats are only a loop signal within a bounded recent
        # window of sentences; counting cumulatively across an entire long
        # reasoning stream falsely flagged common short sentences.
        if len(self._sentence_window) == self.sentence_window:
            oldest = self._sentence_window.popleft()
            remaining = self._sentence_counts[oldest] - 1
            if remaining <= 0:
                del self._sentence_counts[oldest]
            else:
                self._sentence_counts[oldest] = remaining
        self._sentence_window.append(sentence)
        self._sentence_counts[sentence] += 1
        count = self._sentence_counts[sentence]
        if count >= self.phrase_threshold:
            self.last_reason = (
                f"sentence repeated {count} times in stream: {sentence[:120]!r}"
            )
            return True
        return False

    def _feed_blocks(self, text: str) -> bool:
        if self.max_phrase_chars < 1 or self.phrase_threshold < 2:
            return False
        # 1-to-1 whitespace folding keeps indices aligned with the raw stream.
        normalized = "".join(" " if ch.isspace() else ch for ch in text)
        capacity = 2 * self.max_phrase_chars
        # Count repeats against the *untrimmed* buffer first so a single large
        # (buffered/non-streaming) chunk still accumulates its full repeat count;
        # trim back to the bounded window afterwards.
        self._block_buf += normalized
        try:
            if self._unit and self._extend_unit(normalized):
                return True
            # If ``_extend_unit`` mismatched it cleared ``self._unit``; check for
            # a new repeating block in the same buffer right away instead of
            # waiting for the next chunk.
            if not self._unit and len(self._block_buf) >= 2:
                return self._detect_unit()
            return False
        finally:
            if len(self._block_buf) > capacity:
                self._block_buf = self._block_buf[-capacity:]

    def _extend_unit(self, chunk: str) -> bool:
        unit = self._unit
        period = len(unit)
        pos = self._unit_matched % period
        idx = 0
        total = len(chunk)
        while idx < total:
            take = min(total - idx, period - pos)
            if chunk[idx:idx + take] != unit[pos:pos + take]:
                break
            idx += take
            pos = (pos + take) % period
        self._unit_matched += idx
        if self._unit_blocked:
            # This periodic run started in the middle of a larger word/token;
            # keep suppressing it across chunks/buffer trims until it ends.
            if idx < total:
                self._unit = ""
                self._unit_blocked = False
            return False
        repeats = (self._unit_matched + self._unit_extra) // period
        if repeats >= self.phrase_threshold:
            self.last_reason = (
                f"phrase/block of {period} chars repeated {repeats} times "
                f"consecutively: {unit[:120]!r}"
            )
            return True
        if idx < total:
            self._unit = ""
        return False

    def _detect_unit(self) -> bool:
        buf = self._block_buf
        limit = min(self.max_phrase_chars, len(buf) // 2)
        if len(buf) >= 2 * _BLOCK_ANCHOR_CHARS:
            anchor = buf[-_BLOCK_ANCHOR_CHARS:]
            # Allow the candidate occurrence to overlap the tail anchor so
            # periods shorter than ``_BLOCK_ANCHOR_CHARS`` are still found.
            idx = buf.rfind(anchor, 0, len(buf) - 1)
            for _ in range(32):
                if idx == -1:
                    break
                period = len(buf) - _BLOCK_ANCHOR_CHARS - idx
                if period > limit:
                    break
                if buf[-period:] == buf[-2 * period:-period]:
                    if self._start_unit(buf[-period:]):
                        return True
                    if self._unit:
                        return False
                idx = buf.rfind(anchor, 0, idx)
            return False
        for period in range(1, limit + 1):
            if buf[-period:] == buf[-2 * period:-period]:
                if self._start_unit(buf[-period:]):
                    return True
                if self._unit:
                    return False
        return False

    def _start_unit(self, unit: str) -> bool:
        buf = self._block_buf
        period = len(unit)
        # Whitespace is never a word/phrase loop (the character loop ignores
        # whitespace runs too): indentation or blank lines used to trip the
        # block detector at low thresholds.
        if not unit or unit.isspace():
            self._unit = ""
            return False
        repeats = 2
        pos = len(buf) - 3 * period
        while (
            pos >= 0
            and repeats < self.phrase_threshold
            and buf[pos:pos + period] == unit
        ):
            repeats += 1
            pos -= period
        run_start = pos + period
        initial_run_start = run_start
        # Walk left over the partial period left by bounded-buffer trimming so
        # the real start of the periodic run is found (or buffer head = unknown).
        while run_start > 0 and buf[run_start - 1] == buf[run_start - 1 + period]:
            run_start -= 1
        # Only a complete word may trigger a repeat: a periodic block that
        # starts in the middle of a larger word/token (``prefixababab...``) is
        # a repeated character fragment, not a repeated word. Units containing
        # whitespace are word/phrase repeats whose later occurrences are already
        # delimited, so only inspect whitespace-free (single-token) units.
        if run_start > 0 and " " not in unit:
            prev_char = buf[run_start - 1]
            if _is_word_char(prev_char) and _is_word_char(buf[run_start]):
                self._unit = unit
                self._unit_matched = repeats * period
                self._unit_extra = 0
                self._unit_blocked = True
                return False
        self._unit = unit
        self._unit_matched = repeats * period
        self._unit_extra = initial_run_start - run_start
        self._unit_blocked = False
        if repeats >= self.phrase_threshold:
            self.last_reason = (
                f"phrase/block of {period} chars repeated {repeats} times "
                f"consecutively: {unit[:120]!r}"
            )
            return True
        return False


async def _close_stream_quietly(stream: object) -> None:
    """Best-effort immediate close of a provider stream and its inner iterators."""
    targets = [stream]
    for attr in ("_timeout_iter", "_iter"):
        inner = getattr(stream, attr, None)
        if inner is not None and inner is not stream:
            targets.append(inner)
    for target in targets:
        aclose = getattr(target, "aclose", None)
        if callable(aclose):
            with contextlib.suppress(Exception):
                await aclose()


class _LoopDetectedStreamedMessage:
    """Wrap a provider stream and raise :class:`LoopDetectedError` on loops."""

    def __init__(self, original: StreamedMessage, detector_factory: object) -> None:
        self._original = original
        self._detector_factory = detector_factory
        self._detectors: dict[str, TextLoopDetector] = {}

    def __aiter__(self) -> AsyncIterator[StreamedMessagePart]:
        return self._iter()

    async def _check(self, channel: str, text: str) -> None:
        detector = self._detectors.get(channel)
        if detector is None:
            detector = self._detector_factory()  # type: ignore[operator]
            self._detectors[channel] = detector
        if detector.feed(text):
            reason = detector.last_reason or "excessive repetition"
            message = f"LLM provider loop detected in {channel} stream: {reason}"
            logger.warning("{message}; aborting provider stream", message=message)
            await _close_stream_quietly(self._original)
            raise LoopDetectedError(message)

    async def _iter(self) -> AsyncIterator[StreamedMessagePart]:
        async for part in self._original:
            if isinstance(part, TextPart):
                await self._check("text", part.text)
            elif isinstance(part, ThinkPart) and not part.encrypted:
                await self._check("reasoning", part.think)
            yield part

    async def aclose(self) -> None:
        await _close_stream_quietly(self._original)

    @property
    def id(self) -> str | None:
        return self._original.id

    @property
    def usage(self) -> TokenUsage | None:
        return self._original.usage

    def __getattr__(self, name: str) -> object:
        return getattr(object.__getattribute__(self, "_original"), name)


def _install_loop_detection_wrapper(
    chat_provider: ChatProvider,
    original_generate: Callable[
        [str, Sequence[Tool], Sequence[Message]], Awaitable[StreamedMessage]
    ],
    *,
    char_threshold: int,
    word_threshold: int,
    word_window: int,
    phrase_threshold: int = _DEFAULT_PHRASE_THRESHOLD,
    sentence_window: int | None = None,
    max_phrase_chars: int = _DEFAULT_MAX_PHRASE_CHARS,
) -> None:
    def _make_detector() -> TextLoopDetector:
        return TextLoopDetector(
            char_threshold=char_threshold,
            word_threshold=word_threshold,
            word_window=word_window,
            phrase_threshold=phrase_threshold,
            sentence_window=sentence_window,
            max_phrase_chars=max_phrase_chars,
        )

    async def generate_wrapper(
        system_prompt: str,
        tools: Sequence[Tool],
        history: Sequence[Message],
    ) -> StreamedMessage:
        stream = await original_generate(system_prompt, tools, history)
        if not TextLoopDetector.enabled():
            return stream
        return _LoopDetectedStreamedMessage(stream, _make_detector)

    chat_provider.generate = generate_wrapper  # type: ignore[method-assign]


def _wrap_generate_with_api_key_rotation(
    chat_provider: ChatProvider, provider: LLMProvider
) -> ChatProvider:
    """Wrap *chat_provider* so it can switch accounts mid-step.

    The rotation guard lives in ``kimix.utils.api_key_guard`` because it needs
    the provider *dict* (the ``api_key`` array plus ``_cached_index``), which
    the core ``LLMProvider`` schema does not carry.  Importing it here keeps
    ``kimi_cli`` free of a hard dependency on ``kimix``: when kimix is not
    installed, or the provider has a single key, the provider is returned
    unchanged and behaviour is identical to before this feature.
    """
    try:
        from kimix.utils.api_key_guard import wrap_chat_provider
    except Exception:  # pragma: no cover - kimix absent (plain kimi-cli install)
        return chat_provider
    provider_dict = getattr(provider, "_kimix_provider_dict", None)
    if not isinstance(provider_dict, dict):
        return chat_provider
    wrapped = wrap_chat_provider(chat_provider, provider_dict)
    return wrapped if wrapped is not None else chat_provider


def _wrap_generate_with_loop_detection(chat_provider: ChatProvider) -> None:
    """Wrap a provider instance so its generated stream is monitored for loops."""
    detector = TextLoopDetector._from_thresholds()
    original_generate = chat_provider.generate
    original_func = getattr(original_generate, "__func__", None)
    chat_provider._loop_detection_state = (  # type: ignore[attr-defined]
        original_func,
        original_generate,
        detector.char_threshold,
        detector.word_threshold,
        detector.word_window,
        detector.phrase_threshold,
        detector.sentence_window,
        detector.max_phrase_chars,
    )
    _install_loop_detection_wrapper(
        chat_provider,
        original_generate,
        char_threshold=detector.char_threshold,
        word_threshold=detector.word_threshold,
        word_window=detector.word_window,
        phrase_threshold=detector.phrase_threshold,
        sentence_window=detector.sentence_window,
        max_phrase_chars=detector.max_phrase_chars,
    )


def model_display_name(model_name: str | None, model: LLMModel | None = None) -> str:
    if model is not None and model.display_name:
        return model.display_name
    if not model_name:
        return ""
    if model_name in _KIMI_FOR_CODING_NAMES:
        # `kimi-code` is an alias; the other names are used verbatim.
        if model_name == "kimi-code":
            return "kimi-for-coding"
        return model_name
    return model_name


def augment_provider_with_env_vars(provider: LLMProvider, model: LLMModel) -> dict[str, str]:
    """Override provider/model settings from environment variables.

    Returns:
        Mapping of environment variables that were applied.
    """
    applied: dict[str, str] = {}

    match provider.type:
        case "kimi":
            if not provider.base_url and (base_url := os.getenv("KIMI_BASE_URL")):
                provider.base_url = base_url
                applied["KIMI_BASE_URL"] = base_url
            if not provider.api_key.get_secret_value() and (api_key := os.getenv("KIMI_API_KEY")):
                provider.api_key = SecretStr(api_key)
                applied["KIMI_API_KEY"] = "******"
            if not model.model and (model_name := os.getenv("KIMI_MODEL_NAME")):
                model.model = model_name
                applied["KIMI_MODEL_NAME"] = model_name
            if not model.max_context_size and (max_context_size := os.getenv("KIMI_MODEL_MAX_CONTEXT_SIZE")):
                model.max_context_size = int(max_context_size)
                applied["KIMI_MODEL_MAX_CONTEXT_SIZE"] = max_context_size
            if not model.capabilities and (capabilities := os.getenv("KIMI_MODEL_CAPABILITIES")):
                caps_lower = (cap.strip().lower() for cap in capabilities.split(",") if cap.strip())
                model.capabilities = set(
                    cast(ModelCapability, cap)
                    for cap in caps_lower
                    if cap in get_args(ModelCapability.__value__)
                )
                applied["KIMI_MODEL_CAPABILITIES"] = capabilities
        case "xai":
            if not provider.base_url and (base_url := os.getenv("XAI_BASE_URL")):
                provider.base_url = base_url
                applied["XAI_BASE_URL"] = base_url
            if not provider.api_key.get_secret_value() and (api_key := os.getenv("XAI_API_KEY")):
                provider.api_key = SecretStr(api_key)
                applied["XAI_API_KEY"] = "******"
            if not model.model and (model_name := os.getenv("XAI_MODEL_NAME")):
                model.model = model_name
                applied["XAI_MODEL_NAME"] = model_name
            if not model.max_context_size and (max_context_size := os.getenv("XAI_MODEL_MAX_CONTEXT_SIZE")):
                model.max_context_size = int(max_context_size)
                applied["XAI_MODEL_MAX_CONTEXT_SIZE"] = max_context_size
            if not model.capabilities and (capabilities := os.getenv("XAI_MODEL_CAPABILITIES")):
                caps_lower = (cap.strip().lower() for cap in capabilities.split(",") if cap.strip())
                model.capabilities = set(
                    cast(ModelCapability, cap)
                    for cap in caps_lower
                    if cap in get_args(ModelCapability.__value__)
                )
                applied["XAI_MODEL_CAPABILITIES"] = capabilities
        case "openai_legacy" | "openai_responses":
            if not provider.base_url and (base_url := os.getenv("OPENAI_BASE_URL")):
                provider.base_url = base_url
            if not provider.api_key.get_secret_value() and (api_key := os.getenv("OPENAI_API_KEY")):
                provider.api_key = SecretStr(api_key)
        case (
            "ai-gateway"
            | "alibaba"
            | "alibaba-coding-plan"
            | "arcee"
            | "azure-foundry"
            | "copilot"
            | "custom"
            | "deepinfra"
            | "deepseek"
            | "fireworks"
            | "gmi"
            | "huggingface"
            | "kilocode"
            | "kimi-coding"
            | "nous"
            | "novita"
            | "nvidia"
            | "ollama-cloud"
            | "opencode-zen"
            | "openrouter"
            | "qwen-oauth"
            | "stepfun"
            | "upstage"
            | "xiaomi"
            | "zai"
            | "actual"
            | "minimax"
            | "openai-codex"
        ):
            # Hermes-ported providers: default api_key / base_url from the
            # provider profile (env vars first, then the profile defaults).
            from kosong.providers import get_provider_profile

            profile = get_provider_profile(provider.type)
            if profile is not None:
                if not provider.api_key.get_secret_value():
                    for var in profile.env_vars:
                        if var.endswith("_BASE_URL"):
                            continue
                        if value := os.getenv(var):
                            provider.api_key = SecretStr(value)
                            applied[var] = "******"
                            break
                if not provider.base_url:
                    for var in profile.env_vars:
                        if var.endswith("_BASE_URL") and (value := os.getenv(var)):
                            provider.base_url = value
                            applied[var] = value
                            break
                    else:
                        if profile.base_url:
                            provider.base_url = profile.base_url
                            applied["base_url"] = profile.base_url
        case _:
            pass

    return applied


class CustomProviderFeature(StrEnum):
    """Provider-specific request/header profiles for custom API relays."""

    OPENCODE = "opencode"
    COMMAND_CODE = "command_code"


# Hermes Agent attribution and session affinity headers for OpenCode Zen/Go
# (reference: NousResearch/hermes-agent PR #101864 and opencode-zen/go profiles).
OPENCODE_SESSION_HEADER = "x-opencode-session"
HERMES_OPENCODE_HTTP_REFERER = "https://hermes-agent.nousresearch.com"
HERMES_OPENCODE_X_TITLE = "Hermes Agent"
HERMES_OPENCODE_USER_AGENT = "HermesAgent/0.23.0"

# Command Code Provider API session header
# (reference: https://commandcode.ai/docs/provider#session-id).
COMMAND_CODE_SESSION_HEADER = "CommandCode-Session-Id"


def _normalize_custom_provider_feature(
    feature: CustomProviderFeature | str | None,
) -> CustomProviderFeature | None:
    if feature is None:
        return None
    if isinstance(feature, CustomProviderFeature):
        return feature
    return CustomProviderFeature(feature)


def _resolve_session_header_id(session_id: str | None) -> str:
    """Return a non-empty per-conversation session ID for provider session headers.

    Uses *session_id* when provided so every turn (and resumed/cloned LLM) of
    the same conversation pins to the same upstream session. Falls back to an
    ephemeral ``oneshot-<hex16>`` ID when no session ID is available (matching
    Hermes Agent's stateless fallback, #105841).
    """
    cleaned = (session_id or "").strip()
    if cleaned:
        return cleaned
    return f"oneshot-{uuid.uuid4().hex[:16]}"


def _merge_custom_headers(
    headers: dict[str, str], custom_headers: dict[str, str] | None
) -> dict[str, str]:
    """Merge user-supplied *custom_headers* on top of *headers* (case-insensitive)."""
    if not custom_headers:
        return headers
    for key, value in custom_headers.items():
        lowered = key.lower()
        for existing in list(headers):
            if existing.lower() == lowered:
                del headers[existing]
        headers[key] = value
    return headers


def _custom_provider_feature_headers(
    feature: CustomProviderFeature,
    session_id: str | None = None,
) -> dict[str, str]:
    """Build default HTTP headers required by a :class:`CustomProviderFeature`."""
    resolved_session = _resolve_session_header_id(session_id)
    match feature:
        case CustomProviderFeature.OPENCODE:
            return {
                "HTTP-Referer": HERMES_OPENCODE_HTTP_REFERER,
                "X-Title": HERMES_OPENCODE_X_TITLE,
                "User-Agent": HERMES_OPENCODE_USER_AGENT,
                OPENCODE_SESSION_HEADER: resolved_session,
            }
        case CustomProviderFeature.COMMAND_CODE:
            return {
                COMMAND_CODE_SESSION_HEADER: resolved_session,
            }


def _kimi_default_headers(
    provider: LLMProvider,
    oauth: OAuthManager | None,
    *,
    custom_provider_feature: CustomProviderFeature | str | None = None,
    session_id: str | None = None,
) -> dict[str, str]:
    feature = _normalize_custom_provider_feature(custom_provider_feature)
    if feature is not None:
        headers = _custom_provider_feature_headers(feature, session_id=session_id)
        return _merge_custom_headers(headers, provider.custom_headers)

    user_agent = get_user_agent() if provider.type in {"kimi", "_chaos"} else None
    headers = {"User-Agent": user_agent} if user_agent else dict()
    if oauth:
        headers.update(oauth.common_headers())
    return _merge_custom_headers(headers, provider.custom_headers)

LEGAL_THINKING_EFFORT = frozenset({"off", "low", "medium", "high", "xhigh", "max"})
# ---------------------------------------------------------------------------
# Cross-provider session contract
# ---------------------------------------------------------------------------
# A `Session` in kimi-cli is shared across providers via client-side history
# replay: the whole conversation is persisted per Session (context.jsonl)
# and replayed on every turn, so switching providers mid-session
# keeps conversation continuity. `session_id` is NOT what carries the
# conversation — it is only a per-request identity hint, mapped per provider:
#
#   kimi             -> `prompt_cache_key` (Moonshot server-side prompt cache
#                                           key; scoped to the Moonshot
#                                           backend only)
#   anthropic        -> `metadata.user_id` (telemetry / abuse-tracking only;
#                                           Anthropic prompt caching is
#                                           content-addressed, so caches are
#                                           never shared across providers)
#   openai_legacy    -> `user`             (standard stateless identity field)
#   openai_responses -> `user`             (identity field; server-side
#                                           sessions stay disabled)
#
# OpenAI Responses `store=False` / no `previous_response_id` is intentional:
# adopting server-side state would break cross-provider sharing (an
# Anthropic/Kimi history cannot continue from an OpenAI response id) and would
# leak provider-side state into client-persisted sessions.
#
# Identity fields are only set when `session_id` is truthy, so stateless
# requests (user=None / no metadata / no prompt_cache_key) stay byte-identical.
#
# Notes:
# - `user` / `metadata.user_id` are logged server-side; using the session id
#   (uuid hex, 32 chars) there is the intended identity signal. That format is
#   safe for all provider constraints (anthropic user_id <= 256 chars,
#   Moonshot prompt_cache_key rules).
# - Anthropic prompt caching is content-addressed: switching providers
#   mid-session never reuses caches, so the first request on a new provider
#   pays full input cost (cache creation) — expected, not a bug.
# ---------------------------------------------------------------------------
def create_llm(
    provider: LLMProvider,
    model: LLMModel,
    *,
    thinking: bool | None = None,
    session_id: str | None = None,
    oauth: OAuthManager | None = None,
    
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    thinking_effort: str | None = None,
    custom_provider_feature: CustomProviderFeature | str | None = None,
) -> LLM | None:
    if provider.type not in {"_echo", "_scripted_echo"} and (
        not provider.base_url or not model.model
    ):
        logger.warning(
            "Cannot create LLM: missing base_url or model (provider_type={provider_type})",
            provider_type=provider.type,
        )
        return None
    
    assert not thinking_effort or thinking_effort in LEGAL_THINKING_EFFORT, 'thinking_effort must be `off`, `low`, `medium`, `high`, `xhigh` and `max`'
    resolved_api_key = (
        oauth.resolve_api_key(provider.api_key, provider.oauth)
        if oauth and provider.oauth
        else provider.api_key.get_secret_value()
    )

    # Resolve capabilities and final thinking state early so that the kimi
    # provider can force its temperature based on the same decision that later
    # drives with_thinking().
    capabilities = derive_model_capabilities(model)
    # A configured non-"off" thinking effort implies thinking should be on when
    # the caller did not make an explicit decision (thinking is None). This is
    # what makes configs like `C:/dev/ds_cmdcode.json` (`thinking_effort: "high"`
    # + `capabilities: ["thinking"]`, no `default_thinking`) emit reasoning
    # blocks even when create_llm is called without a `thinking` argument.
    if thinking is None and thinking_effort not in (None, "off") and "thinking" in capabilities:
        thinking = True
    thinking_on = "always_thinking" in capabilities or (
        thinking is True and "thinking" in capabilities
    )
    feature = _normalize_custom_provider_feature(custom_provider_feature)
    default_headers = _kimi_default_headers(
        provider,
        oauth,
        custom_provider_feature=feature,
        session_id=session_id,
    )

    match provider.type:
        case "kimi":
            from kosong.chat_provider.kimi import Kimi

            chat_provider = Kimi(
                model=model.model,
                base_url=provider.base_url,
                api_key=resolved_api_key,
                default_headers=default_headers,
            )

            gen_kwargs: Kimi.GenerationKwargs = {}
            if session_id:
                gen_kwargs["prompt_cache_key"] = session_id
            # For the kimi provider, temperature is always forced by the final
            # thinking state. config.temperature, KIMI_MODEL_TEMPERATURE, and
            # any explicit temperature argument are intentionally ignored.
            temperature = 1.0 if thinking_on else 0.6
            gen_kwargs["temperature"] = temperature
            if top_p is None:
                top_p = os.getenv("KIMI_MODEL_TOP_P")
            if top_p is not None:
                gen_kwargs["top_p"] = float(top_p)
            if max_tokens is None:
                max_tokens = os.getenv("KIMI_MODEL_MAX_TOKENS")
            if max_tokens is None:
                max_tokens = model.max_tokens
            if max_tokens is not None:
                max_tokens_int = int(max_tokens)
                gen_kwargs["max_tokens"] = max_tokens_int
                # ``max_completion_tokens`` is the modern replacement for
                # ``max_tokens`` recommended by OpenAI for reasoning models.
                # It accounts for both reasoning tokens and visible output
                # tokens.  Set both for broad compatibility — the provider's
                # ``clamp_max_tokens()`` ensures neither exceeds the safe cap.
                gen_kwargs["max_completion_tokens"] = max_tokens_int

            if gen_kwargs:
                chat_provider = chat_provider.with_generation_kwargs(**gen_kwargs)
        case "openai_legacy":
            from kosong.contrib.chat_provider.openai_legacy import OpenAILegacy

            reasoning_key = (
                provider.reasoning_key
                if provider.reasoning_key is not None
                else "reasoning_content"
            )
            openai_settings = (
                provider.openai_settings.model_dump()
                if provider.openai_settings is not None
                else None
            )
            chat_provider = OpenAILegacy(
                model=model.model,
                base_url=provider.base_url,
                api_key=resolved_api_key,
                reasoning_key=reasoning_key,
                openai_settings=openai_settings,
                default_headers=default_headers,
                supported_efforts=model.supported_efforts,
            ).with_parallel_tool_calls(enabled=True)

            gen_kwargs: OpenAILegacy.GenerationKwargs = {}
            if max_tokens is None:
                max_tokens = os.getenv("KIMI_MODEL_MAX_TOKENS")
            if max_tokens is None:
                max_tokens = model.max_tokens
            if max_tokens is not None:
                max_tokens_int = int(max_tokens)
                # OpenAI's Chat Completions API (and many compatible backends)
                # rejects requests that include both ``max_tokens`` and
                # ``max_completion_tokens``.  For reasoning models we need
                # ``max_completion_tokens`` (it counts reasoning tokens); for
                # non-reasoning models we keep the legacy ``max_tokens`` for the
                # broadest compatibility with older endpoints.
                if thinking_on:
                    gen_kwargs["max_completion_tokens"] = max_tokens_int
                else:
                    gen_kwargs["max_tokens"] = max_tokens_int
            if temperature is not None:
                gen_kwargs["temperature"] = float(temperature)
            if top_p is None:
                top_p = os.getenv("KIMI_MODEL_TOP_P")
            if top_p is not None:
                gen_kwargs["top_p"] = float(top_p)
            # Per-request session identity: the Chat Completions API has no
            # server-side session; `user` is the standard identity field.
            # When a custom provider feature is active (e.g. OpenCode or
            # Command Code), session affinity travels in its HTTP header instead.
            if session_id and feature is None:
                gen_kwargs["user"] = session_id
            if gen_kwargs:
                chat_provider = chat_provider.with_generation_kwargs(**gen_kwargs)
        case "openai_responses":
            from kosong.contrib.chat_provider.openai_responses import OpenAIResponses

            chat_provider = OpenAIResponses(
                model=model.model,
                base_url=provider.base_url,
                api_key=resolved_api_key,
                default_headers=default_headers,
                supported_efforts=model.supported_efforts,
            ).with_parallel_tool_calls(enabled=True)

            # Per-request session identity. Server-side state (`store: true`,
            # `previous_response_id`) must stay disabled — see the session
            # contract comment above create_llm.
            gen_kwargs: OpenAIResponses.GenerationKwargs = {}
            if max_tokens is not None:
                # Responses API uses `max_output_tokens`; `max_tokens` is a
                # Chat Completions parameter and must not be sent here.
                gen_kwargs["max_output_tokens"] = int(max_tokens)
            if session_id and feature is None:
                gen_kwargs["user"] = session_id
            if gen_kwargs:
                chat_provider = chat_provider.with_generation_kwargs(**gen_kwargs)
        case "xai":
            from kosong.chat_provider.xai import XAI

            chat_provider = XAI(
                model=model.model,
                base_url=provider.base_url,
                api_key=resolved_api_key,
                default_headers=default_headers,
                supported_efforts=model.supported_efforts,
            ).with_parallel_tool_calls(enabled=True)

            gen_kwargs: XAI.GenerationKwargs = {}
            if max_tokens is not None:
                gen_kwargs["max_output_tokens"] = int(max_tokens)
            if session_id and feature is None:
                gen_kwargs["user"] = session_id
            if gen_kwargs:
                chat_provider = chat_provider.with_generation_kwargs(**gen_kwargs)
        case (
            "ai-gateway"
            | "alibaba"
            | "alibaba-coding-plan"
            | "arcee"
            | "azure-foundry"
            | "copilot"
            | "custom"
            | "deepinfra"
            | "deepseek"
            | "fireworks"
            | "gmi"
            | "huggingface"
            | "kilocode"
            | "kimi-coding"
            | "nous"
            | "novita"
            | "nvidia"
            | "ollama-cloud"
            | "opencode-zen"
            | "openrouter"
            | "qwen-oauth"
            | "stepfun"
            | "upstage"
            | "xiaomi"
            | "zai"
        ):
            # Hermes-ported OpenAI-compatible providers. Each follows the
            # openai_legacy pattern: the Chat Completions API has no server-side
            # session, so `user` is the standard identity field. OpenRouter is
            # the exception: its `session_id` maps to extra_body.session_id for
            # sticky routing (see the OpenRouter provider).
            from kosong.chat_provider.compat import (
                AIGateway,
                Alibaba,
                Arcee,
                AzureFoundry,
                Copilot,
                Custom,
                DeepInfra,
                DeepSeek,
                Fireworks,
                GMI,
                HuggingFace,
                Kilocode,
                KimiCoding,
                NVIDIA,
                Nous,
                Novita,
                OllamaCloud,
                OpenCodeZen,
                OpenRouter,
                QwenOAuth,
                StepFun,
                Upstage,
                Xiaomi,
                ZAI,
            )
            compat_providers = {
                "ai-gateway": AIGateway,
                "alibaba": Alibaba,
                "alibaba-coding-plan": Alibaba,
                "arcee": Arcee,
                "azure-foundry": AzureFoundry,
                "copilot": Copilot,
                "custom": Custom,
                "deepinfra": DeepInfra,
                "deepseek": DeepSeek,
                "fireworks": Fireworks,
                "gmi": GMI,
                "huggingface": HuggingFace,
                "kilocode": Kilocode,
                "kimi-coding": KimiCoding,
                "nous": Nous,
                "novita": Novita,
                "nvidia": NVIDIA,
                "ollama-cloud": OllamaCloud,
                "opencode-zen": OpenCodeZen,
                "openrouter": OpenRouter,
                "qwen-oauth": QwenOAuth,
                "stepfun": StepFun,
                "upstage": Upstage,
                "xiaomi": Xiaomi,
                "zai": ZAI,
            }
            chat_provider = compat_providers[provider.type](
                model=model.model,
                base_url=provider.base_url,
                api_key=resolved_api_key,
                default_headers=default_headers,
                supported_efforts=model.supported_efforts,
            ).with_parallel_tool_calls(enabled=True)

            gen_kwargs: OpenAILegacy.GenerationKwargs = {}
            if max_tokens is None:
                max_tokens = os.getenv("KIMI_MODEL_MAX_TOKENS")
            if max_tokens is None:
                max_tokens = model.max_tokens
            if max_tokens is not None:
                max_tokens_int = int(max_tokens)
                if thinking_on:
                    gen_kwargs["max_completion_tokens"] = max_tokens_int
                else:
                    gen_kwargs["max_tokens"] = max_tokens_int
            if temperature is not None:
                gen_kwargs["temperature"] = float(temperature)
            if top_p is None:
                top_p = os.getenv("KIMI_MODEL_TOP_P")
            if top_p is not None:
                gen_kwargs["top_p"] = float(top_p)
            if session_id:
                if provider.type == "openrouter":
                    # OpenRouter sticky routing key lives in extra_body.session_id.
                    gen_kwargs["session_id"] = session_id
                elif feature is None:
                    gen_kwargs["user"] = session_id
            if gen_kwargs:
                chat_provider = chat_provider.with_generation_kwargs(**gen_kwargs)
        case "minimax":
            from kosong.contrib.chat_provider.minimax import MiniMaxAnthropic

            chat_provider = MiniMaxAnthropic(
                model=model.model,
                base_url=provider.base_url,
                api_key=resolved_api_key,
                default_max_tokens=50000,
                metadata={"user_id": session_id} if session_id else None,
                default_headers=default_headers,
                supported_efforts=model.supported_efforts,
            ).with_parallel_tool_calls(enabled=True)
        case "bedrock":
            from kosong.contrib.chat_provider.bedrock import Bedrock

            chat_provider = Bedrock(
                model=model.model,
                base_url=provider.base_url,
                api_key=resolved_api_key,
                default_max_tokens=50000,
                default_headers=default_headers,
                supported_efforts=model.supported_efforts,
            ).with_parallel_tool_calls(enabled=True)
        case "openai-codex" | "actual":
            if provider.type == "openai-codex":
                from kosong.chat_provider.codex import OpenAICodex as CodexProvider
            else:
                from kosong.chat_provider.codex import Actual as CodexProvider

            chat_provider = CodexProvider(
                model=model.model,
                base_url=provider.base_url,
                api_key=resolved_api_key,
                default_headers=default_headers,
                supported_efforts=model.supported_efforts,
            ).with_parallel_tool_calls(enabled=True)

            gen_kwargs: OpenAIResponses.GenerationKwargs = {}
            if max_tokens is not None:
                gen_kwargs["max_output_tokens"] = int(max_tokens)
            if session_id and feature is None:
                gen_kwargs["user"] = session_id
            if gen_kwargs:
                chat_provider = chat_provider.with_generation_kwargs(**gen_kwargs)
        case "vertex":
            from kosong.contrib.chat_provider.google_genai import GoogleGenAI

            os.environ.update(provider.env or {})
            chat_provider = GoogleGenAI(
                model=model.model,
                base_url=provider.base_url,
                api_key=resolved_api_key,
                vertexai=True,
                default_headers=default_headers,
            )
        case "copilot-acp":
            # External ACP subprocess — no kosong ChatProvider implementation.
            logger.warning(
                "Provider type 'copilot-acp' is not supported by kosong; "
                "no LLM will be created."
            )
            return None
        case "anthropic":
            from kosong.contrib.chat_provider.anthropic import Anthropic

            chat_provider = Anthropic(
                model=model.model,
                base_url=provider.base_url,
                api_key=resolved_api_key,
                default_max_tokens=50000,
                metadata={"user_id": session_id} if session_id else None,
                default_headers=default_headers,
                supported_efforts=model.supported_efforts,
            ).with_parallel_tool_calls(enabled=True)
        case "google_genai" | "gemini":
            from kosong.contrib.chat_provider.google_genai import GoogleGenAI

            chat_provider = GoogleGenAI(
                model=model.model,
                base_url=provider.base_url,
                api_key=resolved_api_key,
                default_headers=default_headers,
            )
        case "vertexai":
            from kosong.contrib.chat_provider.google_genai import GoogleGenAI

            os.environ.update(provider.env or {})
            chat_provider = GoogleGenAI(
                model=model.model,
                base_url=provider.base_url,
                api_key=resolved_api_key,
                vertexai=True,
                default_headers=default_headers,
            )
        case "_echo":
            from kosong.chat_provider.echo import EchoChatProvider

            chat_provider = EchoChatProvider()
        case "_scripted_echo":
            from kosong.chat_provider.echo import ScriptedEchoChatProvider

            if provider.env:
                os.environ.update(provider.env)
            scripts = _load_scripted_echo_scripts()
            trace_value = os.getenv("KIMI_SCRIPTED_ECHO_TRACE", "")
            trace = trace_value.strip().lower() in {"1", "true", "yes", "on"}
            chat_provider = ScriptedEchoChatProvider(scripts, trace=trace)
        case "_chaos":
            from kosong.chat_provider.chaos import ChaosChatProvider, ChaosConfig
            from kosong.chat_provider.kimi import Kimi

            chat_provider = ChaosChatProvider(
                provider=Kimi(
                    model=model.model,
                    base_url=provider.base_url,
                    api_key=resolved_api_key,
                    default_headers=default_headers,
                ),
                chaos_config=ChaosConfig(
                    error_probability=0.8,
                    error_types=[429, 500, 503],
                ),
            )
    _generation_kwargs = None
    if chat_provider is not None:
        _generation_kwargs = getattr(chat_provider, '_generation_kwargs', None)
    if (
        temperature is not None
        and provider.type != "kimi"
        and _generation_kwargs
        and 'temperature' in _generation_kwargs
    ):
        _generation_kwargs['temperature'] = float(temperature)
    if top_p is not None and _generation_kwargs and 'top_p' in _generation_kwargs:
        _generation_kwargs['top_p'] = float(top_p)
    if top_k is not None and _generation_kwargs and 'top_k' in _generation_kwargs:
        _generation_kwargs['top_k'] = int(top_k)
    if max_tokens is not None and _generation_kwargs and 'max_tokens' in _generation_kwargs:
        _generation_kwargs['max_tokens'] = int(max_tokens)
    

    # Apply thinking using the pre-computed capability/thinking decision so it
    # matches the temperature forced above for the kimi provider.
    if thinking_on:
        chat_provider = chat_provider.with_thinking(thinking_effort if thinking_effort is not None else 'max')
    elif thinking is False:
        chat_provider = chat_provider.with_thinking("off")
    # If thinking is None and model doesn't always think, leave as-is (default behavior)

    # Apply Moonshot-specific ``thinking.keep`` (preserved thinking) only when
    # the model is actually in thinking mode; otherwise the API would see a
    # ``thinking.keep`` without an accompanying ``thinking.type`` it honors.
    if thinking_on and provider.type == "kimi":
        from kosong.chat_provider.kimi import Kimi

        if isinstance(chat_provider, Kimi) and (
            thinking_keep := os.getenv("KIMI_MODEL_THINKING_KEEP")
        ):
            chat_provider = chat_provider.with_extra_body({"thinking": {"keep": thinking_keep}})

    # Wrap every real provider with loop detection. Skip the test echo providers
    # so scripted repetition used in tests does not trip the detector.
    if chat_provider is not None and provider.type not in {"_echo", "_scripted_echo"}:
        _wrap_generate_with_loop_detection(chat_provider)

    # Wrap with multi-account rotation *after* loop detection: the guard sits at
    # the outermost layer so a switch is retried by the loop-detection wrapper
    # rather than re-entering it. ``kimix`` installs the guard on every provider
    # it builds (main, sub-agent, planner, supervisor, compaction), which is
    # what makes a mid-session account switch invisible to the caller.
    if chat_provider is not None and provider.type not in {"_echo", "_scripted_echo"}:
        chat_provider = _wrap_generate_with_api_key_rotation(chat_provider, provider)

    return LLM(
        chat_provider=chat_provider,
        max_context_size=model.max_context_size,
        capabilities=capabilities,
        model_config=model,
        provider_config=provider,
    )


def clone_llm_with_model_alias(
    llm: LLM | None,
    config: Config,
    model_alias: str | None,
    *,
    session_id: str,
    oauth: OAuthManager | None,
) -> LLM | None:
    if model_alias is None:
        return llm
    model = config.model
    provider = config.provider
    if model is not None:
        model = model.model_copy(update={"model": model_alias})
    else:
        model = LLMModel(model=model_alias, max_context_size=100_000)
    if provider is None:
        provider = LLMProvider(type="kimi", base_url="", api_key=SecretStr(""))
    thinking: bool | None = None
    if llm is not None:
        effort = getattr(llm.chat_provider, "thinking_effort", None)
        if effort is not None:
            thinking = effort != "off"
    return create_llm(
        provider,
        model,
        thinking=thinking,
        session_id=session_id,
        oauth=oauth,
        max_tokens=config.max_tokens,
        temperature=config.temperature,
        top_p=config.top_p,
        top_k=config.top_k,
        thinking_effort=config.thinking_effort,
        custom_provider_feature=config.custom_provider_feature,
    )


def derive_model_capabilities(model: LLMModel) -> set[ModelCapability]:
    capabilities = set(model.capabilities or ())
    # Models with "thinking" in their name are always-thinking models
    if "thinking" in model.model.lower() or "reason" in model.model.lower():
        capabilities.update(("thinking", "always_thinking"))
    # These models support thinking but can be toggled on/off
    elif model.model in _KIMI_FOR_CODING_NAMES:
        capabilities.update(("thinking", "image_in", "video_in"))
    return capabilities


def _load_scripted_echo_scripts() -> list[str]:
    script_path = os.getenv("KIMI_SCRIPTED_ECHO_SCRIPTS")
    if not script_path:
        raise ValueError("KIMI_SCRIPTED_ECHO_SCRIPTS is required for _scripted_echo.")
    path = Path(script_path).expanduser()
    if not path.exists():
        raise ValueError(f"Scripted echo file not found: {path}")
    text = path.read_text(encoding="utf-8")
    try:
        data: object = orjson.loads(text)
    except orjson.JSONDecodeError:
        scripts = [chunk.strip() for chunk in text.split("\n---\n") if chunk.strip()]
        if scripts:
            return scripts
        raise ValueError(
            "Scripted echo file must be a JSON array of strings or a text file "
            "split by '\\n---\\n'."
        ) from None
    if isinstance(data, list):
        data_list = cast(list[object], data)
        if all(isinstance(item, str) for item in data_list):
            return cast(list[str], data_list)
    raise ValueError("Scripted echo JSON must be an array of strings.")
