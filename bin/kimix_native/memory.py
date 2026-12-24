"""kimix_native.memory -- RepoMem kernel and service shim (C++ runtime_py.memory + Python fallback).

Gate contract (mirrors kimix_native.fs):
* Native dispatch is active iff ``kimix_native._native`` imported and passed the
  version gate, ``use_native("MEMORY")`` is true (re-reads ``KIMIX_NATIVE`` /
  ``KIMIX_NATIVE_MEMORY`` on every call), and ``runtime_py.memory`` exists.
* A failure raised by a native kernel/service call is NEVER caught and replayed
  in Python. Domain errors are returned by C++ as structured envelopes and
  re-raised here as the matching Python Repomem exception class (not re-executed).
"""

from __future__ import annotations

import sys
from typing import Any

import orjson

from . import _memory_compat as _py
from . import use_native

__all__ = [
    "CppMemoryService",
    "native_active",
    "blob_hash",
    "range_hash",
    "norm_hash",
    "identifier_tokens",
    "ngram_tokens",
    "build_word_match_query",
    "build_ngram_match_query",
    "like_pattern",
    "normalize_repo_path",
    "path_glob_match",
    "redact_secrets",
    "diff_hunks_from_texts",
    "map_span_lines",
]


def _native_memory() -> Any | None:
    if not use_native("MEMORY"):
        return None
    pkg = sys.modules.get(__package__)
    native = getattr(pkg, "_native", None) if pkg is not None else None
    if native is None:
        return None
    return getattr(native, "memory", None)


def native_active() -> bool:
    return _native_memory() is not None


def _loads(data: Any) -> Any:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return orjson.loads(bytes(data))


def blob_hash(data: bytes) -> str:
    nm = _native_memory()
    if nm is not None:
        return str(nm.blob_hash(bytes(data)))
    return _py.blob_hash(bytes(data))


def range_hash(text: str, start_line: int, end_line: int) -> str:
    nm = _native_memory()
    if nm is not None:
        try:
            return str(nm.range_hash(text, int(start_line), int(end_line)))
        except ValueError as exc:
            raise _py.ValidationError(
                str(exc), start_line=int(start_line), end_line=int(end_line)
            ) from None
    return _py.range_hash(text, int(start_line), int(end_line))


def norm_hash(text: str, start_line: int, end_line: int) -> str:
    nm = _native_memory()
    if nm is not None:
        try:
            return str(nm.norm_hash(text, int(start_line), int(end_line)))
        except ValueError as exc:
            raise _py.ValidationError(
                str(exc), start_line=int(start_line), end_line=int(end_line)
            ) from None
    return _py.norm_hash(text, int(start_line), int(end_line))


def identifier_tokens(text: str) -> list[str]:
    nm = _native_memory()
    if nm is not None:
        return [str(x) for x in nm.identifier_tokens(text)]
    return _py.identifier_tokens(text)


def ngram_tokens(text: str) -> list[str]:
    nm = _native_memory()
    if nm is not None:
        return [str(x) for x in nm.ngram_tokens(text)]
    return _py.ngram_tokens(text)


def build_word_match_query(query: str, keywords: list[str] | None = None) -> str:
    nm = _native_memory()
    if nm is not None:
        return str(nm.build_word_match_query(query, list(keywords or [])))
    return _py.build_word_match_query(query, list(keywords or []))


def build_ngram_match_query(query: str) -> tuple[str, str]:
    nm = _native_memory()
    if nm is not None:
        res = nm.build_ngram_match_query(query)
        return str(res[0]), str(res[1])
    return _py.build_ngram_match_query(query)


def like_pattern(query: str) -> str:
    nm = _native_memory()
    if nm is not None:
        return str(nm.like_pattern(query))
    return _py.like_pattern(query)


def normalize_repo_path(path: str, allow_glob: bool = False) -> str:
    nm = _native_memory()
    if nm is not None:
        try:
            return str(nm.normalize_repo_path(path, bool(allow_glob)))
        except ValueError as exc:
            raise _py.ValidationError(str(exc)) from None
    return _py.normalize_repo_path(path, allow_glob=allow_glob)


def path_glob_match(pattern: str, path: str) -> bool:
    nm = _native_memory()
    if nm is not None:
        return bool(nm.path_glob_match(pattern, path))
    return _py.path_glob_match(pattern, path)


def redact_secrets(text: str) -> str:
    nm = _native_memory()
    if nm is not None:
        return str(nm.redact_secrets(text))
    return _py.redact_secrets(text)


def diff_hunks_from_texts(old_text: str, new_text: str) -> list[dict[str, int]]:
    nm = _native_memory()
    if nm is not None:
        return list(_loads(nm.diff_hunks_json(old_text, new_text)))
    return _py.diff_hunks_from_texts(old_text, new_text)


def map_span_lines(
    old_text: str,
    new_text: str,
    start_line: int,
    end_line: int,
    bound_norm_hash: str | None,
    bound_sig_hash: str | None = None,
    watch_scope: str = "range",
) -> dict[str, Any]:
    nm = _native_memory()
    if nm is not None:
        req = orjson.dumps(
            {
                "start_line": int(start_line),
                "end_line": int(end_line),
                "bound_norm_hash": bound_norm_hash,
                "bound_sig_hash": bound_sig_hash,
                "watch_scope": watch_scope,
            },
            option=orjson.OPT_SORT_KEYS,
        )
        return dict(_loads(nm.map_span_json(old_text, new_text, req)))
    return _py.map_span_lines(
        old_text,
        new_text,
        start_line,
        end_line,
        bound_norm_hash,
        bound_sig_hash,
        watch_scope,
    )


def raise_envelope_error(err: dict[str, Any]) -> None:
    code = str(err.get("code") or "repomem_error")
    msg = str(err.get("message") or code)
    details = err.get("details")
    if not isinstance(details, dict):
        details = {}
    cls = _py.ERROR_CLASSES.get(code, _py.RepomemError)
    exc = cls(msg, **details)
    raise exc


class CppMemoryService:
    """Thin wrapper over runtime_py.memory.MemoryService."""

    def __init__(
        self,
        work_dir: str,
        db_path: str,
        options_json: bytes | str,
    ) -> None:
        nm = _native_memory()
        if nm is None:
            raise RuntimeError("runtime_py.memory native backend is not active")
        opt_bytes = options_json.encode("utf-8") if isinstance(options_json, str) else bytes(options_json)
        self._svc: Any = nm.MemoryService(work_dir, db_path, opt_bytes)
        self._closed = False

    def call(self, method: str, params: dict[str, Any] | None = None) -> Any:
        if self._closed and method != "close":
            raise _py.RepomemError("Memory service is closed")
        raw = self._svc.call(method, orjson.dumps(params or {}, option=orjson.OPT_SORT_KEYS))
        env = _loads(raw)
        if not isinstance(env, dict) or "ok" not in env:
            raise _py.RepomemError("Malformed native memory response envelope")
        if not env["ok"]:
            raise_envelope_error(env.get("error") or {})
        return env.get("data")

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._svc.call("close", b"{}")
