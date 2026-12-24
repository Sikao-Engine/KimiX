"""BM25 tool-schema search index and bounded server-grouped deferred catalog."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import regex as re

from kosong.tooling import normalize_tool_name, tool_brief_description

from kimi_cli.utils.tokens import count_tokens

if TYPE_CHECKING:
    from kimi_cli.soul.toolset import KimiToolset, ToolType

_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_CJK_TOKEN_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]+")
_WORD_RE = re.compile(r"[a-z0-9]+")


def _extract_param_text(parameters: dict[str, Any] | None) -> str:
    """Flatten JSON Schema parameter names & descriptions into searchable text."""
    if not isinstance(parameters, dict):
        return ""
    parts: list[str] = []
    props = parameters.get("properties")
    if isinstance(props, dict):
        for pname, pschema in props.items():
            parts.append(str(pname))
            if isinstance(pschema, dict):
                desc = pschema.get("description")
                if isinstance(desc, str) and desc:
                    parts.append(desc)
                enum_vals = pschema.get("enum")
                if isinstance(enum_vals, list):
                    parts.extend(str(v) for v in enum_vals[:12])
    return " ".join(parts)


def _tokenize_fallback(text: str) -> list[str]:
    if not text:
        return []
    prepared = _CAMEL_RE.sub(" ", text).lower()
    tokens: list[str] = _WORD_RE.findall(prepared)
    for run in _CJK_TOKEN_RE.findall(prepared):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


_RETRIEVAL_WARM = False


def warm_retrieval_import() -> bool:
    """Import ``kimix.retrieval`` (numpy/OpenBLAS) on the *calling* thread.

    Must be called from the **main thread** before any worker thread touches
    ``kimix.retrieval``: a first-time numpy import from a worker thread can
    deadlock on Windows inside the DLL loader lock (the thread parks in
    ``importlib`` ``create_module`` forever), whereas the same import on the
    main thread takes ~50 ms.

    Returns ``True`` when the accelerated modules are importable; ``False``
    leaves ``ToolSearchIndex`` on its pure-Python BM25 fallback. Never raises.
    """
    global _RETRIEVAL_WARM
    if _RETRIEVAL_WARM:
        return True
    try:
        import kimix.retrieval  # noqa: F401
    except Exception:
        return False
    _RETRIEVAL_WARM = True
    return True


@dataclass(frozen=True, slots=True)
class ToolSearchEntry:
    name: str
    raw_name: str
    server: str
    source: str
    description: str
    parameters: dict[str, Any]
    deferred: bool
    second_class: bool = False


@dataclass(frozen=True, slots=True)
class ToolSearchHit:
    entry: ToolSearchEntry
    score: float


class ToolSearchIndex:
    """BM25 search index over extension/deferred tool schemas.

    Uses ``kimix.retrieval`` (``InvertedIndex`` + ``BM25Scorer`` +
    ``HybridWordCjkTokenizer``) when installed, with a zero-dependency
    pure-Python BM25 fallback for standalone ``kimi-cli`` installs.
    """

    def __init__(self, entries: list[ToolSearchEntry]) -> None:
        self._entries: list[ToolSearchEntry] = sorted(entries, key=lambda e: (e.server, e.name))
        self._by_name: dict[str, ToolSearchEntry] = {e.name: e for e in self._entries}
        self._by_raw_name: dict[str, list[ToolSearchEntry]] = {}
        for entry in self._entries:
            self._by_raw_name.setdefault(entry.raw_name, []).append(entry)

        self._use_kimix = False
        self._tokenizer: Any = None
        self._index: Any = None
        self._scorer: Any = None
        self._fallback_docs: list[Counter[str]] = []
        self._fallback_df: Counter[str] = Counter()
        self._fallback_avgdl: float = 0.0
        self._build_index()

    def _entry_document_text(self, entry: ToolSearchEntry) -> str:
        param_text = _extract_param_text(entry.parameters)
        # Repeat name/raw_name/server once to naturally weight identifier matches.
        return (
            f"{entry.name} {entry.raw_name} {entry.raw_name} "
            f"{entry.server} {entry.description} {param_text}"
        )

    def _build_index(self) -> None:
        if not self._entries:
            return
        try:
            from kimix.retrieval import BM25Scorer, HybridWordCjkTokenizer, InvertedIndex

            tok = HybridWordCjkTokenizer(stem=True, split_camel=True)
            idx = InvertedIndex()
            for doc_id, entry in enumerate(self._entries):
                tokens = tok.tokenize(self._entry_document_text(entry))
                idx.add_document(doc_id, tokens)
            idx.finalize(stop_threshold=0.0)
            self._tokenizer = tok
            self._index = idx
            self._scorer = BM25Scorer(idx, k1=1.2, b=0.75)
            self._use_kimix = True
            return
        except Exception:
            self._use_kimix = False

        # Pure-Python BM25 fallback
        docs: list[Counter[str]] = []
        df: Counter[str] = Counter()
        total_len = 0
        for entry in self._entries:
            toks = _tokenize_fallback(self._entry_document_text(entry))
            counts = Counter(toks)
            docs.append(counts)
            total_len += len(toks)
            for t in counts:
                df[t] += 1
        self._fallback_docs = docs
        self._fallback_df = df
        self._fallback_avgdl = total_len / len(docs) if docs else 0.0

    @classmethod
    def from_toolset(
        cls,
        toolset: KimiToolset,
        *,
        include_non_deferred: bool = False,
    ) -> ToolSearchIndex:
        entries: list[ToolSearchEntry] = []
        for tool in toolset.all_registered_tools():
            name = tool.name
            if name in ("tool_search", "mcp_invoke"):
                continue
            if toolset.is_hidden(name):
                continue
            is_deferred = toolset.is_deferred(name)
            source = toolset.get_tool_source(name)
            if not include_non_deferred and not is_deferred and source not in ("mcp", "plugin"):
                continue
            raw_name = getattr(tool, "raw_tool_name", name)
            server = toolset.get_tool_server(name) or source
            base = tool.base
            entries.append(
                ToolSearchEntry(
                    name=name,
                    raw_name=str(raw_name),
                    server=server,
                    source=source,
                    description=base.description or "",
                    parameters=dict(base.parameters) if isinstance(base.parameters, dict) else {},
                    deferred=is_deferred,
                    second_class=toolset.is_second_class(name),
                )
            )
        return cls(entries)

    def get_exact(self, name: str) -> ToolSearchEntry | None:
        direct = self._by_name.get(name)
        if direct is not None:
            return direct
        matches = self._by_raw_name.get(name)
        if matches and len(matches) == 1:
            return matches[0]
        # The model capitalizes or re-separates names (`Broadcast`, `List_Agents`);
        # fold case and separators so `exact_name` still resolves.
        normalized = normalize_tool_name(name)
        folded = [entry for entry in self._entries if normalize_tool_name(entry.name) == normalized]
        if len(folded) == 1:
            return folded[0]
        return None

    def list_server(
        self,
        server: str,
        *,
        page: int = 1,
        page_size: int = 10,
    ) -> tuple[list[ToolSearchEntry], int]:
        needle = server.strip().lower()
        if needle.startswith("mcp__"):
            needle = needle[len("mcp__") :].strip("_")
        matched = [
            e
            for e in self._entries
            if e.server.lower() == needle
            or e.server.lower() == server.strip().lower()
            or e.name.lower().startswith(f"mcp__{needle}__")
        ]
        total = len(matched)
        start = (page - 1) * page_size
        return matched[start : start + page_size], total

    def search(
        self,
        query: str,
        *,
        server: str | None = None,
        page: int = 1,
        page_size: int = 10,
    ) -> tuple[list[ToolSearchHit], int]:
        if not self._entries:
            return [], 0

        candidate_ids: set[int] | None = None
        if server:
            needle = server.strip().lower()
            if needle.startswith("mcp__"):
                needle = needle[len("mcp__") :].strip("_")
            candidate_ids = {
                i
                for i, e in enumerate(self._entries)
                if e.server.lower() == needle
                or e.server.lower() == server.strip().lower()
                or e.name.lower().startswith(f"mcp__{needle}__")
            }
            if not candidate_ids:
                return [], 0

        if not query.strip():
            pool = [
                ToolSearchHit(entry=e, score=1.0)
                for i, e in enumerate(self._entries)
                if candidate_ids is None or i in candidate_ids
            ]
            total = len(pool)
            start = (page - 1) * page_size
            return pool[start : start + page_size], total

        scores: dict[int, float] = {}
        if self._use_kimix and self._scorer is not None and self._tokenizer is not None:
            q_tokens = self._tokenizer.tokenize(query)
            if q_tokens:
                scores = self._scorer.score(q_tokens, candidate_docs=candidate_ids)
        else:
            q_tokens = _tokenize_fallback(query)
            n_docs = len(self._fallback_docs)
            avgdl = self._fallback_avgdl or 1.0
            k1, b = 1.2, 0.75
            for i, doc_counts in enumerate(self._fallback_docs):
                if candidate_ids is not None and i not in candidate_ids:
                    continue
                dl = sum(doc_counts.values())
                s = 0.0
                for qt in q_tokens:
                    tf = doc_counts.get(qt, 0)
                    if tf == 0:
                        continue
                    df = self._fallback_df.get(qt, 0)
                    idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                    s += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avgdl))
                if s > 0.0:
                    scores[i] = s

        # Light substring boost so exact identifier fragments always rank at top
        q_lower = query.strip().lower()
        for i, entry in enumerate(self._entries):
            if candidate_ids is not None and i not in candidate_ids:
                continue
            if q_lower == entry.name.lower() or q_lower == entry.raw_name.lower():
                scores[i] = scores.get(i, 0.0) + 10.0
            elif q_lower in entry.name.lower() or q_lower in entry.raw_name.lower():
                scores[i] = scores.get(i, 0.0) + 2.5

        ranked_ids = sorted(scores.keys(), key=lambda i: (-scores[i], self._entries[i].name))
        total = len(ranked_ids)
        start = (page - 1) * page_size
        page_hits = [
            ToolSearchHit(entry=self._entries[i], score=round(scores[i], 4))
            for i in ranked_ids[start : start + page_size]
        ]
        return page_hits, total


def render_deferred_catalog(
    tools: list[ToolType],
    tool_servers: dict[str, str],
    tool_sources: dict[str, str],
    *,
    max_tokens: int = 2_000,
    second_class: frozenset[str] | set[str] | None = None,
) -> str:
    """Render a deterministic, server-grouped catalog of deferred tools within *max_tokens*.

    Two tiers are distinguished:

    * **builtin second-class tools** — each is listed with its ``brief_description``
      (a one-line summary) so the model knows the tool exists at session start while
      the full description and schema stay behind ``tool_search``.
    * **mcp/plugin extension groups** — rendered with sample names, because that
      list scales to dozens of servers and cannot fit in one tool description.
    """
    if not tools or max_tokens <= 0:
        return ""

    second_class_names = set(second_class or ())
    groups: dict[str, list[str]] = {}
    builtin_second_class: list[ToolType] = []
    for tool in tools:
        if tool.name in second_class_names:
            builtin_second_class.append(tool)
            continue
        group = tool_servers.get(tool.name) or tool_sources.get(tool.name) or "extensions"
        groups.setdefault(group, []).append(tool.name)

    builtin_second_class.sort(key=lambda t: t.name)
    sorted_groups = [
        (group, sorted(names)) for group, names in sorted(groups.items(), key=lambda kv: kv[0])
    ]
    has_extension = bool(sorted_groups)

    header_lines = [
        "<deferred-tools-catalog>",
        "These tools are registered but withheld from the initial tool list to save context.",
    ]
    if builtin_second_class:
        header_lines.append(
            "- builtin second-class tools (brief summaries below) — call `tool_search` for a "
            "tool's full description and parameter schema before calling it directly; calling "
            "it before `tool_search` is rejected:"
        )
    if has_extension:
        header_lines.append(
            "- mcp/plugin groups (named below) — inspect schemas with `tool_search`, then "
            "execute via `mcp_invoke`."
        )
    header = "\n".join(header_lines) + "\n"
    footer = "</deferred-tools-catalog>"

    def _brief_line(tool: ToolType) -> str:
        brief = tool_brief_description(tool)
        if not brief:
            # Fallback for manifest-demoted tools without a declared brief: the
            # first sentence of the withheld description, kept short.
            text = " ".join((getattr(tool, "description", "") or "").split())
            brief = text.split(". ", 1)[0]
            if len(brief) > 80:
                brief = brief[:79].rstrip() + "…"
        return f"- `{tool.name}`: {brief}" if brief else f"- `{tool.name}`"

    def _format_with_sample(
        sample_cap: int,
        max_groups: int | None = None,
        builtin_cap: int | None = None,
    ) -> str:
        lines: list[str] = []
        if builtin_second_class:
            shown_builtin = (
                builtin_second_class
                if builtin_cap is None
                else builtin_second_class[:builtin_cap]
            )
            lines.extend(_brief_line(tool) for tool in shown_builtin)
            rem_builtin = len(builtin_second_class) - len(shown_builtin)
            if rem_builtin > 0:
                lines.append(
                    f"- ... (+{rem_builtin} more second-class tools; use tool_search)"
                )
        shown_groups = sorted_groups[:max_groups] if max_groups is not None else sorted_groups
        for group, names in shown_groups:
            total = len(names)
            if sample_cap <= 0:
                lines.append(f"- {group} ({total} tools)")
            else:
                shown = names[:sample_cap]
                rem = total - len(shown)
                suffix = f" (+{rem} more)" if rem > 0 else ""
                lines.append(f"- {group} ({total} tools): {', '.join(shown)}{suffix}")
        if max_groups is not None and len(sorted_groups) > max_groups:
            omitted = len(sorted_groups) - max_groups
            omitted_tools = sum(len(names) for _, names in sorted_groups[max_groups:])
            lines.append(f"- ... (+{omitted} more servers / {omitted_tools} tools; use tool_search)")
        return header + "\n".join(lines) + "\n" + footer

    # Progressively tighten sample names per group until strictly within max_tokens.
    for cap in (12, 8, 5, 3, 2, 1, 0):
        candidate = _format_with_sample(cap)
        if count_tokens(candidate) <= max_tokens:
            return candidate

    # Many builtin second-class briefs: trim the list before trimming servers.
    remaining_builtin = len(builtin_second_class)
    while remaining_builtin > 0:
        remaining_builtin //= 2
        candidate = _format_with_sample(0, builtin_cap=remaining_builtin)
        if count_tokens(candidate) <= max_tokens:
            return candidate

    # If even 0-sample server list exceeds budget (hundreds of servers), trim group count.
    if not sorted_groups:
        return _format_with_sample(0, builtin_cap=0)
    lo, hi = 1, len(sorted_groups)
    best = _format_with_sample(0, max_groups=1, builtin_cap=0)
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = _format_with_sample(0, max_groups=mid, builtin_cap=0)
        if count_tokens(candidate) <= max_tokens:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best
