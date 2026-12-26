from __future__ import annotations

import pytest
from kosong.chat_provider.mock import MockChatProvider
from kosong.message import TextPart, ThinkPart

from kimi_cli.llm import (
    LoopDetectedError,
    TextLoopDetector,
    _wrap_generate_with_loop_detection,
)


def test_char_loop_detected() -> None:
    detector = TextLoopDetector(char_threshold=50)
    assert detector.feed("a" * 50)


def test_char_loop_not_triggered_by_short_run() -> None:
    detector = TextLoopDetector(char_threshold=50)
    assert not detector.feed("a" * 49)


def test_char_loop_not_triggered_by_whitespace() -> None:
    detector = TextLoopDetector(char_threshold=50)
    assert not detector.feed(" " * 50)


def test_word_loop_detected() -> None:
    detector = TextLoopDetector(word_threshold=5, word_window=10)
    assert detector.feed("foo " * 5)


def test_word_loop_not_triggered_below_threshold() -> None:
    detector = TextLoopDetector(word_threshold=5, word_window=10)
    assert not detector.feed("foo " * 4)


def test_word_loop_across_chunks() -> None:
    detector = TextLoopDetector(word_threshold=5, word_window=10)
    for _ in range(4):
        assert not detector.feed("foo ")
    assert not detector.feed("fo")
    assert detector.feed("o ")


def test_word_loop_resets_across_whitespace_boundaries() -> None:
    detector = TextLoopDetector(word_threshold=3, word_window=10)
    assert not detector.feed("foo foo ")
    assert detector.feed("foo ")


def test_no_loop_on_normal_text() -> None:
    detector = TextLoopDetector()
    text = "The quick brown fox jumps over the lazy dog. "
    assert not detector.feed(text * 100)


def test_empty_feed_does_not_trigger() -> None:
    detector = TextLoopDetector()
    assert not detector.feed("")
    assert not detector.feed("foo")


@pytest.mark.parametrize("value, configured, expected", [
    (" off ", True, False),
    ("YES", False, True),
    ("", True, True),
    ("unknown", False, False),
])
def test_stream_loop_environment_override(monkeypatch, value, configured, expected):
    from kimi_cli.llm import stream_loop_guard

    monkeypatch.setenv("KIMIX_LOOP_DETECTION_ENABLED", value)
    with stream_loop_guard.set(configured):
        assert TextLoopDetector.enabled() is expected
        assert (TextLoopDetector.from_env() is not None) is expected


@pytest.mark.asyncio
async def test_reused_provider_only_checks_loops_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    from kimi_cli.llm import stream_loop_guard

    monkeypatch.delenv("KIMIX_LOOP_DETECTION_ENABLED", raising=False)
    assert TextLoopDetector.enabled()
    monkeypatch.setenv("KIMIX_LOOP_CHAR_THRESHOLD", "10")
    provider = MockChatProvider([TextPart(text="X" * 50)])
    _wrap_generate_with_loop_detection(provider)
    for enabled in (False, True, False):
        with stream_loop_guard.set(enabled):
            stream = await provider.generate("system", [], [])
            if enabled:
                with pytest.raises(LoopDetectedError):
                    async for _ in stream:
                        pass
            else:
                assert [part.text async for part in stream] == ["X" * 50]


@pytest.mark.asyncio
async def test_wrapper_raises_loop_detected_error_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIMIX_LOOP_DETECTION_ENABLED", "1")
    monkeypatch.setenv("KIMIX_LOOP_WORD_THRESHOLD", "5")
    parts = [TextPart(text="loop ")] * 60
    provider = MockChatProvider(parts)
    _wrap_generate_with_loop_detection(provider)
    stream = await provider.generate("system", [], [])
    with pytest.raises(LoopDetectedError):
        async for _ in stream:
            pass


@pytest.mark.asyncio
async def test_wrapper_raises_loop_detected_error_think(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIMIX_LOOP_DETECTION_ENABLED", "1")
    monkeypatch.setenv("KIMIX_LOOP_WORD_THRESHOLD", "5")
    parts = [ThinkPart(think="loop ")] * 60
    provider = MockChatProvider(parts)
    _wrap_generate_with_loop_detection(provider)
    stream = await provider.generate("system", [], [])
    with pytest.raises(LoopDetectedError):
        async for _ in stream:
            pass


@pytest.mark.asyncio
async def test_wrapper_ignores_encrypted_think(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIMIX_LOOP_DETECTION_ENABLED", "1")
    parts = [ThinkPart(think="loop ", encrypted="sig")] * 60
    provider = MockChatProvider(parts)
    _wrap_generate_with_loop_detection(provider)
    stream = await provider.generate("system", [], [])
    count = 0
    async for _ in stream:
        count += 1
    assert count == 60


@pytest.mark.asyncio
async def test_wrapper_no_loop_on_varied_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIMIX_LOOP_DETECTION_ENABLED", "1")
    parts = [TextPart(text="The quick brown fox jumps over the lazy dog. ")] * 5
    provider = MockChatProvider(parts)
    _wrap_generate_with_loop_detection(provider)
    stream = await provider.generate("system", [], [])
    count = 0
    async for _ in stream:
        count += 1
    assert count == 5


@pytest.mark.asyncio
async def test_wrapper_preserves_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIMIX_LOOP_DETECTION_ENABLED", "1")
    parts = [TextPart(text="hello ")]
    provider = MockChatProvider(parts)
    _wrap_generate_with_loop_detection(provider)
    stream = await provider.generate("system", [], [])
    assert stream.id == "mock"


# ---------------------------------------------------------------------------
# Sentence / phrase / block loop detection (provider infinite-loop bug)
# ---------------------------------------------------------------------------


def test_sentence_loop_detected_at_1000_default_threshold() -> None:
    detector = TextLoopDetector()
    sentence = "Wait, let me check that file again. "
    for i in range(1, 1000):
        assert not detector.feed(sentence), f"tripped early at {i}"
    assert detector.feed(sentence)
    assert "1000" in detector.last_reason
    assert "Wait, let me check that file again." in detector.last_reason


def test_sentence_loop_below_1000_does_not_trigger() -> None:
    detector = TextLoopDetector()
    sentence = "Let me re-read the instructions carefully.\n"
    for _ in range(999):
        assert not detector.feed(sentence)
    # Even 10_000 varied sentences never trip the detector.
    varied = TextLoopDetector()
    for i in range(2000):
        assert not varied.feed(f"Step {i}: check value {i * 7 + 3} against spec.\n")


def test_scattered_repeated_sentence_detected() -> None:
    detector = TextLoopDetector(phrase_threshold=5)
    for i in range(5):
        assert not detector.feed(f"Unique thought number {i}. ")
        if i == 4:
            break
        assert not detector.feed("I should check the file again. ")
    assert detector.feed("I should check the file again. ")
    assert "5 times in stream" in detector.last_reason


def test_multi_sentence_cycle_detected() -> None:
    detector = TextLoopDetector(phrase_threshold=10)
    cycle = "Wait, no. Actually, yes. Let me verify. "
    for _ in range(9):
        assert not detector.feed(cycle)
    assert detector.feed(cycle)
    assert "phrase/block" in detector.last_reason or "sentence" in detector.last_reason


def test_unpunctuated_cjk_loop_detected_across_chunks() -> None:
    detector = TextLoopDetector(phrase_threshold=1000)
    phrase = "让我再仔细检查一下这个问题"
    for _ in range(999):
        # Split mid-phrase to exercise cross-chunk state.
        assert not detector.feed(phrase[:5])
        assert not detector.feed(phrase[5:])
    assert not detector.feed(phrase[:5])
    assert detector.feed(phrase[5:])
    assert "phrase/block" in detector.last_reason


def test_consecutive_word_loop_uses_phrase_threshold_when_window_raised() -> None:
    detector = TextLoopDetector(word_threshold=50_000, word_window=100, phrase_threshold=1000)
    for _ in range(999):
        assert not detector.feed("repeat ")
    assert detector.feed("repeat ")
    assert "word 'repeat' repeated 1000 times consecutively" in detector.last_reason


def test_whitespace_variants_of_same_sentence_match() -> None:
    detector = TextLoopDetector(phrase_threshold=4)
    variants = [
        "Check the output carefully.\n",
        "  Check   the output carefully. ",
        "Check the output carefully.\t",
        "Check the output carefully.\r\n",
    ]
    for variant in variants[:-1]:
        assert not detector.feed(variant)
    assert detector.feed(variants[-1])
    assert "sentence repeated 4 times consecutively" in detector.last_reason


def test_runaway_single_chunk_stream_detected() -> None:
    """A buffered/non-streaming provider delivering the whole loop in one chunk."""
    detector = TextLoopDetector()
    huge = "The model is stuck repeating this exact sentence. " * 1000
    assert detector.feed(huge)
    assert "1000" in detector.last_reason


@pytest.mark.parametrize("unit", ["abcde", "ab", "abcdefghijklmnopqrst"])
def test_runaway_single_unpunctuated_chunk_detected(unit: str) -> None:
    """Single-chunk delimiter-less loops must count repeats before trimming the
    bounded tail buffer, including periods shorter than the 12-char anchor."""
    detector = TextLoopDetector()
    assert not detector.feed(unit * 999)
    detector = TextLoopDetector()
    assert detector.feed(unit * 1000)
    assert "1000" in detector.last_reason


@pytest.mark.asyncio
async def test_wrapper_stops_after_1000_reasoning_sentence_repeats_and_closes_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KIMIX_LOOP_DETECTION_ENABLED", "1")
    from kosong.contrib.chat_provider.common import BaseStreamedMessage

    closed = False
    consumed = 0

    class _LoopingStream(BaseStreamedMessage):
        def __init__(self) -> None:
            super().__init__()
            self._iter = self._generate()

        async def _generate(self):
            nonlocal consumed, closed
            try:
                for _ in range(5000):
                    consumed += 1
                    yield ThinkPart(think="Wait, I need to check that again. ")
            finally:
                closed = True

    class _Provider(MockChatProvider):
        async def generate(self, system_prompt, tools, history):
            return _LoopingStream()

    provider = _Provider([])
    _wrap_generate_with_loop_detection(provider)
    stream = await provider.generate("system", [], [])

    count = 0
    with pytest.raises(LoopDetectedError, match="reasoning stream") as exc_info:
        async for _ in stream:
            count += 1

    # The 1000th duplicate part is intercepted before being yielded downstream.
    assert count == 999
    assert consumed == 1000, "must abort the upstream stream as soon as the 1000th repeat arrives"
    assert closed, "the underlying provider stream must be closed immediately"
    assert "Wait, I need to check that again." in str(exc_info.value)


@pytest.mark.asyncio
async def test_wrapper_separates_reasoning_and_text_channels(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIMIX_LOOP_DETECTION_ENABLED", "1")
    monkeypatch.setenv("KIMIX_LOOP_PHRASE_THRESHOLD", "4")
    monkeypatch.setenv("KIMIX_LOOP_WORD_THRESHOLD", "500")
    parts = [ThinkPart(think="Same line.\n")] * 3 + [TextPart(text="Same line.\n")] * 3
    provider = MockChatProvider(parts)
    _wrap_generate_with_loop_detection(provider)
    stream = await provider.generate("system", [], [])
    received = [part async for part in stream]
    assert len(received) == 6


@pytest.mark.asyncio
async def test_clone_provider_preserves_phrase_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    from kimi_cli.llm import clone_provider_with_generation_kwargs

    monkeypatch.setenv("KIMIX_LOOP_DETECTION_ENABLED", "1")
    monkeypatch.setenv("KIMIX_LOOP_PHRASE_THRESHOLD", "7")
    class _ClonableProvider(MockChatProvider):
        def with_generation_kwargs(self, **kwargs):
            import copy

            cloned = copy.copy(self)
            cloned._generation_kwargs = dict(getattr(self, "_generation_kwargs", {}), **kwargs)
            return cloned

    parts = [ThinkPart(think="Repeat me.\n")] * 20
    provider = _ClonableProvider(parts)
    _wrap_generate_with_loop_detection(provider)
    cloned = clone_provider_with_generation_kwargs(provider, max_tokens=128)

    stream = await cloned.generate("system", [], [])
    count = 0
    with pytest.raises(LoopDetectedError):
        async for _ in stream:
            count += 1
    # The 7th duplicate part trips the detector before being yielded.
    assert count == 6



# ---------------------------------------------------------------------------
# False-positive regressions (sentence fragments, ellipses, unbounded counts)
# ---------------------------------------------------------------------------


def test_ellipses_and_punctuation_do_not_trip_sentence_counter() -> None:
    """Regression: 500 ellipses used to produce 1000 standalone '.' sentences.

    Previously this tripped ``sentence repeated 1000 times in stream: '.'``
    and killed healthy reasoning streams.
    """
    detector = TextLoopDetector()
    for _ in range(600):
        assert not detector.feed("Hmm... let me think about this carefully.\n")
    assert detector._sentence_counts.get(".") is None

    other = TextLoopDetector()
    for i in range(600):
        assert not other.feed(f"Point {i} is clear?! Yes... wait... no?! ... {i}\n")


def test_short_interjections_scattered_over_long_stream_do_not_trip() -> None:
    """Short non-consecutive fragments ('OK.') spread over a huge output are
    not an infinite repetition loop."""
    detector = TextLoopDetector()
    for i in range(1500):
        assert not detector.feed(
            f"entry{i} note{i} value{i} checked carefully. OK. "
        )


def test_consecutive_punctuation_loop_is_still_detected() -> None:
    """Removing punctuation-only sentences from the counter must not let a
    genuine consecutive punctuation loop run forever."""
    assert TextLoopDetector().feed(". " * 1000)
    assert TextLoopDetector().feed("..." * 1000)
    assert TextLoopDetector().feed("。" * 1000)


def test_scattered_sentence_counter_uses_bounded_sliding_window() -> None:
    detector = TextLoopDetector(
        phrase_threshold=5, sentence_window=20, word_threshold=100_000
    )
    # Four occurrences interleaved with other sentences (never consecutive).
    for i in range(4):
        assert not detector.feed(f"Setup context number {i} is here. ")
        assert not detector.feed("I should check the file again. ")
    # 25 distinct countable sentences push all earlier ones out of the 20-slot window.
    for j in range(25):
        assert not detector.feed(f"Unrelated observation number {j} follows here. ")
    assert detector._sentence_counts.get("I should check the file again.") is None
    assert len(detector._sentence_counts) <= 20
    assert len(detector._sentence_window) <= 20

    # Another four occurrences are also within threshold: window count stays <= 4.
    for i in range(4):
        assert not detector.feed(f"Fresh context item number {i} is ready. ")
        assert not detector.feed("I should check the file again. ")
    assert detector._sentence_counts["I should check the file again."] == 4


def test_runon_overflow_does_not_record_tail_fragment_sentence() -> None:
    detector = TextLoopDetector(phrase_threshold=4, word_threshold=100_000)
    for i in range(8):
        long_prefix = "".join(f"tok{i}_{j} " for j in range(150))  # > 512 chars
        assert not detector.feed(long_prefix + f" trailing fragment {i}.\n")
    assert not detector._sentence_counts

    # The overflow flag is cleared at the segment boundary: a normal sentence
    # arriving afterwards is still counted normally.
    assert not detector.feed("This ordinary sentence has enough words to count.\n")
    assert detector._sentence_counts == {
        "This ordinary sentence has enough words to count.": 1
    }


def test_from_env_reads_sentence_window_and_zero_window_is_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KIMIX_LOOP_DETECTION_ENABLED", "1")
    monkeypatch.setenv("KIMIX_LOOP_SENTENCE_WINDOW", "77")
    detector = TextLoopDetector.from_env()
    assert detector is not None
    assert detector.sentence_window == 77

    # A zero/negative window must clamp instead of raising IndexError on popleft.
    tiny = TextLoopDetector(word_window=0, sentence_window=0)
    for i in range(10):
        assert not tiny.feed(f"alpha{i} beta{i}. ")


@pytest.mark.asyncio
async def test_custom_sentence_window_survives_clone_and_thinking_effort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kimi_cli.llm import clone_provider_with_generation_kwargs, with_thinking_effort

    monkeypatch.setenv("KIMIX_LOOP_DETECTION_ENABLED", "1")
    monkeypatch.setenv("KIMIX_LOOP_SENTENCE_WINDOW", "33")
    monkeypatch.setenv("KIMIX_LOOP_MAX_PHRASE_CHARS", "42")

    class _ClonableProvider(MockChatProvider):
        def with_generation_kwargs(self, **kwargs):
            import copy

            cloned = copy.copy(self)
            cloned._generation_kwargs = dict(
                getattr(self, "_generation_kwargs", {}), **kwargs
            )
            return cloned

        def with_thinking(self, effort: str):
            import copy

            return copy.copy(self)

    provider = _ClonableProvider([ThinkPart(think="hello there.\n")])
    _wrap_generate_with_loop_detection(provider)
    assert provider._loop_detection_state[6] == 33  # type: ignore[attr-defined]

    cloned = clone_provider_with_generation_kwargs(provider, max_tokens=64)
    stream = await cloned.generate("system", [], [])
    assert stream._detector_factory().sentence_window == 33  # type: ignore[attr-defined]
    assert stream._detector_factory().max_phrase_chars == 42  # type: ignore[attr-defined]

    effort_cloned = with_thinking_effort(provider, "high")
    stream2 = await effort_cloned.generate("system", [], [])
    assert stream2._detector_factory().sentence_window == 33  # type: ignore[attr-defined]
    assert stream2._detector_factory().max_phrase_chars == 42  # type: ignore[attr-defined]

# ---------------------------------------------------------------------------
# Regression: the reported "sentence repeated 1000 times in stream: '.'" false
# positive happened on a *chunked* reasoning stream (each "..." arrived in tiny
# chunks). Sentence counting must ignore punctuation-only fragments no matter
# how the stream is split, while genuine repeated sentences stay detected.
# ---------------------------------------------------------------------------


def test_streamed_ellipsis_chunks_do_not_trip_sentence_counter() -> None:
    text = "Hmm... let me think about this carefully. OK. Wait...\n" * 800
    for chunk_size in (1, 2, 3, 7):
        detector = TextLoopDetector()
        for start in range(0, len(text), chunk_size):
            assert not detector.feed(text[start : start + chunk_size]), (
                f"chunk_size={chunk_size} tripped at {start}: {detector.last_reason}"
            )
        assert not any(
            sentence.strip(".!?。！？；; ") == "" for sentence in detector._sentence_counts
        ), detector._sentence_counts


def test_sentence_split_across_chunks_still_detected() -> None:
    detector = TextLoopDetector(phrase_threshold=4, word_threshold=100_000)
    stream = ("Wait, I need to check that again. ") * 5
    tripped = False
    for start in range(0, len(stream), 5):
        if detector.feed(stream[start : start + 5]):
            tripped = True
            break
    assert tripped, "a repeated sentence split across chunks must still be detected"
    assert "sentence repeated" in detector.last_reason


def test_from_env_malformed_numbers_fall_back_to_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KIMIX_LOOP_DETECTION_ENABLED", "1")
    monkeypatch.setenv("KIMIX_LOOP_CHAR_THRESHOLD", "abc")
    monkeypatch.setenv("KIMIX_LOOP_WORD_THRESHOLD", "")
    monkeypatch.setenv("KIMIX_LOOP_WORD_WINDOW", "  ")
    monkeypatch.setenv("KIMIX_LOOP_PHRASE_THRESHOLD", "not-a-number")
    monkeypatch.setenv("KIMIX_LOOP_MAX_PHRASE_CHARS", "")
    monkeypatch.setenv("KIMIX_LOOP_SENTENCE_WINDOW", "xyz")
    detector = TextLoopDetector.from_env()
    assert detector is not None
    assert detector.char_threshold == 500
    assert detector.word_threshold == 500
    assert detector.word_window == 10
    assert detector.phrase_threshold == 1000
    assert detector.max_phrase_chars == 512
    assert detector.sentence_window == 2000


# ---------------------------------------------------------------------------
# Regression: only complete words may trigger repetition detection.
# Partial fragments (punctuation tokens, numeric fragments, periodic substrings
# inside a larger token, dotted identifiers split at chunks) must not count.
# ---------------------------------------------------------------------------


def test_word_counter_ignores_punctuation_only_and_numeric_tokens() -> None:
    detector = TextLoopDetector(word_threshold=3, word_window=10, phrase_threshold=1000)
    # Markdown table cells / separators are punctuation tokens, not words.
    for _ in range(20):
        assert not detector.feed("| | | | | | ")
    assert detector._counts.get("|") is None

    numeric = TextLoopDetector(word_threshold=3, word_window=10, phrase_threshold=1000)
    for _ in range(20):
        assert not numeric.feed("0 0 0 0 0 0 ")
    assert numeric._counts.get("0") is None


def test_block_repeat_inside_longer_word_does_not_trigger() -> None:
    detector = TextLoopDetector(phrase_threshold=4, word_threshold=100_000)
    assert not detector.feed("prefix" + "ab" * 20)
    assert not detector.feed("x" + "hello" * 8)

    # The same partial-word run split across chunks must also stay suppressed
    # even after the bounded block buffer drops the original prefix.
    chunked = TextLoopDetector(phrase_threshold=1000, word_threshold=100_000)
    assert not chunked.feed("prefix")
    for _ in range(1000):
        assert not chunked.feed("ab")

    # Genuine complete-word / delimiter-less loops still trigger.
    assert TextLoopDetector(phrase_threshold=4, word_threshold=100_000).feed(
        "hello hello hello hello "
    )
    assert TextLoopDetector(phrase_threshold=4, word_threshold=100_000).feed("ab" * 4)


def test_whitespace_runs_do_not_trip_block_detector() -> None:
    detector = TextLoopDetector(
        phrase_threshold=4, char_threshold=1000, word_threshold=1000
    )
    assert not detector.feed(" " * 4)
    assert not detector.feed("\n\n\n\n")
    assert not detector.feed(" \t" * 4)


def test_sentence_terminator_inside_word_is_not_a_boundary() -> None:
    # Dotted identifiers / decimals split at chunk boundaries must not produce
    # fake sentence fragments such as "configuration.".
    detector = TextLoopDetector(phrase_threshold=1000, word_threshold=100_000)
    for chunk in ("configur", "ation.", "manage", "ment.settings "):
        assert not detector.feed(chunk)
    assert not any("configuration" in key for key in detector._sentence_counts)
    assert not any("management" in key for key in detector._sentence_counts)

    numeric = TextLoopDetector(phrase_threshold=1000, word_threshold=100_000)
    numeric._feed_sentences("12345678. 12345678. ")
    assert not numeric._sentence_counts
    numeric._feed_sentences("This is a real sentence. ")
    assert numeric._sentence_counts == {"This is a real sentence.": 1}


def test_unpunctuated_loop_detected_across_arbitrary_chunk_splits() -> None:
    phrase = "让我再仔细检查一下这个问题"
    for chunk_size in (1, 2, 3, 5, 7, 13, 26):
        detector = TextLoopDetector()
        text = phrase * 1000
        tripped = False
        for start in range(0, len(text), chunk_size):
            if detector.feed(text[start : start + chunk_size]):
                tripped = True
                break
        assert tripped, f"chunk_size={chunk_size} missed a real CJK loop"


def test_from_env_non_positive_values_fall_back_to_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KIMIX_LOOP_DETECTION_ENABLED", "1")
    monkeypatch.setenv("KIMIX_LOOP_CHAR_THRESHOLD", "0")
    monkeypatch.setenv("KIMIX_LOOP_WORD_THRESHOLD", "-5")
    monkeypatch.setenv("KIMIX_LOOP_WORD_WINDOW", "0")
    monkeypatch.setenv("KIMIX_LOOP_PHRASE_THRESHOLD", "-1")
    monkeypatch.setenv("KIMIX_LOOP_MAX_PHRASE_CHARS", "0")
    monkeypatch.setenv("KIMIX_LOOP_SENTENCE_WINDOW", "-7")
    detector = TextLoopDetector.from_env()
    assert detector is not None
    assert detector.char_threshold == 500
    assert detector.word_threshold == 500
    assert detector.word_window == 10
    assert detector.phrase_threshold == 1000
    assert detector.max_phrase_chars == 512
    assert detector.sentence_window == 2000
