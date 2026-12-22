"""Per-account token usage for providers declaring an ``api_key`` array.

Two independent sources are merged into :class:`ApiKeyUsage`:

``ledger`` (authoritative, always available)
    Every LLM step reports provider-accurate :class:`kosong.chat_provider.TokenUsage`
    on its ``StatusUpdate``.  :func:`record_token_usage` appends those counts to a
    per-account ledger under ``.kimix_cache`` so ``/usage`` can show how much each
    account has actually spent through *this* agent, including the cached-input
    split and the last step's timing.

``probe`` (best effort, needs the network)
    None of the three supported endpoint families exposes a public billing or
    quota route (verified against ``D:/ds_ali.json`` — an Anthropic-compatible
    gateway, ``D:/opencode.json`` and ``D:/cmdcode.json`` — both
    OpenAI-compatible): every ``/usage``-style route answers 404, and usage is
    only ever reported per completion.  So the probe uses the standard
    reachability/auth check of each policy -- ``GET {base}/models`` for
    OpenAI-compatible endpoints, ``POST {base}/v1/messages/count_tokens`` for
    Anthropic-compatible ones -- and reports whether *this* account is usable
    right now (``live`` / ``auth_error`` / ``unreachable``).  It never fabricates
    a quota number: an endpoint that answers with provider-reported limits
    (``x-ratelimit-*`` headers) is surfaced verbatim as ``limits``.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

import httpx
import orjson
import xxhash

from kimix.utils.api_keys import (
    api_keys,
    cached_index,
    mask_api_key,
    resolve_index,
)

__all__ = [
    "ApiKeyUsage",
    "UsageRecord",
    "collect_api_key_usage",
    "format_usage_report",
    "ledger_path",
    "record_token_usage",
]

#: Provider types that speak the OpenAI (``/models``) shape.
_OPENAI_STYLE_TYPES: frozenset[str] = frozenset(
    {
        "openai",
        "openai_legacy",
        "openai_responses",
        "azure-foundry",
        "custom",
        "deepseek",
        "google_genai",
        "gemini",
        "kimi-coding",
        "moonshot",
        "alibaba",
        "alibaba-coding-plan",
    }
)
#: Provider types that speak the Anthropic (``/v1/messages``) shape.
_ANTHROPIC_STYLE_TYPES: frozenset[str] = frozenset({"anthropic", "claude", "bedrock"})

_PROBE_TIMEOUT_S = 20.0

#: ``x-ratelimit-*`` / ``anthropic-ratelimit-*`` response headers worth showing.
_RATE_LIMIT_HEADER_MARKERS = ("ratelimit", "quota", "credit")


def _usage_policy(provider_type: str) -> str:
    """``"openai"`` / ``"anthropic"`` — the probe policy for *provider_type*."""
    normalized = (provider_type or "").strip().lower()
    if normalized in _ANTHROPIC_STYLE_TYPES:
        return "anthropic"
    if normalized in _OPENAI_STYLE_TYPES:
        return "openai"
    # Unknown type: an OpenAI-shaped ``/models`` probe is the safer guess, it
    # only reports reachability and never mutates server state.
    return "openai"


# ── Ledger ─────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class UsageRecord:
    """Cumulative usage of one api key, as reported by the provider."""

    index: int
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    steps: int = 0
    last_step_seconds: float | None = None
    last_tokens_per_second: float | None = None
    last_used_at: float | None = None

    @property
    def total_tokens(self) -> int:
        """Input + output tokens, cached input included (as the provider reports it)."""
        return self.input_tokens + self.output_tokens

    @property
    def input_all(self) -> int:
        """Total input tokens, cached reads/writes included."""
        return self.input_tokens + self.cache_read_tokens + self.cache_creation_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_creation_tokens": self.cache_creation_tokens,
            "steps": self.steps,
            "last_step_seconds": self.last_step_seconds,
            "last_tokens_per_second": self.last_tokens_per_second,
            "last_used_at": self.last_used_at,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "UsageRecord | None":
        if not isinstance(data, dict):
            return None
        try:
            record = cls(index=int(data.get("index", 0)))
        except (TypeError, ValueError):
            return None
        for attr in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens", "steps"):
            raw = data.get(attr, 0)
            setattr(record, attr, raw if isinstance(raw, int) and not isinstance(raw, bool) else 0)
        for attr in ("last_step_seconds", "last_tokens_per_second", "last_used_at"):
            raw = data.get(attr)
            setattr(record, attr, float(raw) if isinstance(raw, (int, float)) else None)
        return record


@dataclass(slots=True)
class ApiKeyUsage:
    """Everything ``/usage`` reports for one provider entry."""

    index: int
    count: int
    cache_index: int
    active: bool
    masked_key: str
    ledger: UsageRecord
    url: str = ""
    model: str = ""
    provider_type: str = ""
    policy: str = "openai"
    status: str = "unknown"
    """``live`` | ``auth_error`` | ``rate_limited`` | ``unreachable`` | ``error`` |
    ``skipped`` | ``unknown``."""
    detail: str = ""
    limits: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "count": self.count,
            "cache_index": self.cache_index,
            "active": self.active,
            "masked_key": self.masked_key,
            "url": self.url,
            "model": self.model,
            "provider_type": self.provider_type,
            "policy": self.policy,
            "status": self.status,
            "detail": self.detail,
            "limits": dict(self.limits),
            "usage": self.ledger.to_dict(),
        }


def ledger_path(work_dir: str | Path | None = None) -> Path:
    """Where per-account usage is persisted (``<work dir>/.kimix_cache``)."""
    root = Path(work_dir) if work_dir is not None else Path.cwd()
    return root / ".kimix_cache" / "api_key_usage.json"


def _ledger_key(url: str, key: str) -> str:
    """Stable per-(endpoint, account) ledger key; never the raw key itself."""
    digest = xxhash.xxh64(f"{url}\x00{key}".encode("utf-8")).hexdigest()
    return digest


def _load_ledger(path: Path) -> dict[str, Any]:
    try:
        data = orjson.loads(path.read_bytes())
    except (OSError, orjson.JSONDecodeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_ledger(path: Path, data: dict[str, Any]) -> None:
    """Persist the ledger atomically; a failure must never break a turn.

    ``atomic_write_bytes`` gives a unique temp sibling per writer (``st_ino`` is
    per *file*, so two concurrent kimix processes would otherwise derive the
    same temp name and tear the ledger) and retries ``os.replace`` on Windows
    sharing violations.
    """
    try:
        from kimi_cli.utils.io import atomic_write_bytes

        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(path, orjson.dumps(data, option=orjson.OPT_INDENT_2))
    except (OSError, ImportError):
        # A ledger that cannot be written must never fail the turn it records.
        pass


# ── Concurrency guards ────────────────────────────────────────────────────

#: Serializes read-modify-write across threads in this process.
_LEDGER_THREAD_LOCK = threading.RLock()
#: Bounded wait for the cross-process lock file.
_LOCK_TIMEOUT_S = 2.0
_LOCK_POLL_S = 0.002
#: Bounded in-process dedup cache of already-recorded step identities.
_DEDUP_MAX_ENTRIES = 4096
_RECORDED_STEP_IDS: dict[str, float] = {}


@contextlib.contextmanager
def _cross_process_lock(
    lock_path: Path, timeout: float = _LOCK_TIMEOUT_S
) -> Iterator[bool]:
    """Best-effort cross-process exclusive lock (msvcrt on Windows / flock POSIX).

    Yields True when acquired, False on timeout / OSError.  Callers still
    proceed on contention so accounting stays failure-isolated rather than
    breaking a turn.
    """
    fd: int | None = None
    locked = False
    try:
        try:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
            if os.name == "nt":
                try:
                    if os.fstat(fd).st_size == 0:
                        os.write(fd, b"\0")
                except OSError:
                    pass
        except OSError:
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)
            yield False
            return
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(_LOCK_POLL_S)
        yield locked
    finally:
        if fd is not None:
            if locked:
                with contextlib.suppress(OSError):
                    if os.name == "nt":
                        import msvcrt

                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(fd)


def _dedup_lookup(key: str) -> bool:
    """True when *key* was already recorded (bounded, process-local)."""
    now = time.monotonic()
    if key in _RECORDED_STEP_IDS:
        return True
    if len(_RECORDED_STEP_IDS) >= _DEDUP_MAX_ENTRIES:
        # Drop the oldest ~10% entries (dict preserves insertion order).
        for old_key in list(_RECORDED_STEP_IDS.keys())[: max(1, _DEDUP_MAX_ENTRIES // 10)]:
            _RECORDED_STEP_IDS.pop(old_key, None)
    _RECORDED_STEP_IDS[key] = now
    return False


def record_token_usage(
    provider_dict: Any,
    *,
    token_usage: Any = None,
    stream_seconds: float | None = None,
    tokens_per_second: float | None = None,
    now: float | None = None,
    work_dir: str | Path | None = None,
    dedup_key: str | None = None,
) -> UsageRecord | None:
    """Add one LLM step's provider-reported usage to the active account's ledger.

    *token_usage* is a ``kosong.chat_provider.TokenUsage`` (``input_other`` /
    ``output`` / ``input_cache_read`` / ``input_cache_creation``).  Returns the
    updated record, or ``None`` when the provider has no api key or no usage is
    available.  Never raises: usage accounting is observability, not control
    flow.

    Writes the ledger once per LLM step (a read-parse-rewrite of a small JSON
    file).  That cost is deliberately paid on the hot path: durably recording
    the step means a crash, cancel or provider failure later in the turn cannot
    lose the spend that *did* happen, and it is orders of magnitude cheaper than
    the LLM round-trip it records.  The write is atomic and failure-isolated, so
    the worst case is a missing usage row, never a broken turn.

    Concurrent safety: an in-process ``threading.RLock`` plus a cross-process
    sibling ``.api_usage.lock`` (bounded retry) wrap the read-modify-write, so
    parallel subagents/threads/processes cannot lose increments.

    *dedup_key* (typically the LLM message id) makes recording idempotent
    within this process: a second report of the same step is a no-op.
    """
    if token_usage is None:
        return None
    keys = api_keys(provider_dict)
    if not keys:
        return None
    url = str(
        (provider_dict.get("base_url") or provider_dict.get("url") or "")
        if isinstance(provider_dict, dict)
        else ""
    )
    index = resolve_index(provider_dict)
    key = keys[index]
    input_other = int(getattr(token_usage, "input_other", 0) or 0)
    output = int(getattr(token_usage, "output", 0) or 0)
    cache_read = int(getattr(token_usage, "input_cache_read", 0) or 0)
    cache_creation = int(getattr(token_usage, "input_cache_creation", 0) or 0)
    if not any((input_other, output, cache_read, cache_creation)):
        return None

    path = ledger_path(work_dir)
    ledger_key = _ledger_key(url, key)
    dedup_id = f"{ledger_key}\x00{dedup_key}" if dedup_key else None
    try:
        with _LEDGER_THREAD_LOCK:
            if dedup_id is not None and _dedup_lookup(dedup_id):
                data = _load_ledger(path)
                record = UsageRecord.from_dict(data.get(ledger_key))
                if record is not None:
                    record.index = index
                    return record
                return None
            lock_path = path.with_name(".api_usage.lock")
            with _cross_process_lock(lock_path):
                data = _load_ledger(path)
                record = UsageRecord.from_dict(data.get(ledger_key)) or UsageRecord(index=index)
                record.index = index
                record.input_tokens += input_other
                record.output_tokens += output
                record.cache_read_tokens += cache_read
                record.cache_creation_tokens += cache_creation
                record.steps += 1
                if stream_seconds is not None:
                    record.last_step_seconds = float(stream_seconds)
                if tokens_per_second is not None:
                    record.last_tokens_per_second = float(tokens_per_second)
                record.last_used_at = float(now if now is not None else time.time())
                data[ledger_key] = record.to_dict()
                _save_ledger(path, data)
                return record
    except Exception:  # pragma: no cover - accounting must never break a turn
        return None


def _ledger_record(provider_dict: Any, index: int, work_dir: str | Path | None) -> UsageRecord:
    """The persisted record of account *index* (blank record when unseen)."""
    keys = api_keys(provider_dict)
    if not keys or not (0 <= index < len(keys)):
        return UsageRecord(index=index)
    url = str(
        (provider_dict.get("base_url") or provider_dict.get("url") or "")
        if isinstance(provider_dict, dict)
        else ""
    )
    data = _load_ledger(ledger_path(work_dir))
    record = UsageRecord.from_dict(data.get(_ledger_key(url, keys[index])))
    if record is None:
        return UsageRecord(index=index)
    record.index = index
    return record


# ── Network probe (openai / anthropic policy) ──────────────────────────────


def _endpoint_base(provider_dict: dict[str, Any]) -> str:
    raw = provider_dict.get("base_url") or provider_dict.get("url") or ""
    return str(raw).strip().rstrip("/")


def _rate_limit_headers(headers: Any) -> dict[str, str]:
    """Provider-reported limit headers, verbatim (never parsed into a guess)."""
    limits: dict[str, str] = {}
    try:
        items = headers.items()
    except Exception:
        return limits
    for name, value in items:
        lowered = name.lower()
        if any(marker in lowered for marker in _RATE_LIMIT_HEADER_MARKERS):
            limits[name] = str(value)
    return limits


def _opencode_session_headers(provider_dict: dict[str, Any]) -> dict[str, str]:
    """The session header some OpenAI-compatible gateways require.

    ``opencode.ai`` answers ``MissingSessionID`` (400) when ``x-opencode-session``
    is absent, before any auth check runs — which would make an invalid key look
    like a valid one.  A fresh id per probe keeps requests independent.
    """
    if provider_dict.get("opencode") is not True:
        return {}
    import uuid

    return {"x-opencode-session": uuid.uuid4().hex}


async def _probe_one(provider_dict: dict[str, Any], key: str, policy: str) -> tuple[str, str, dict[str, str]]:
    """Probe one account.  Returns ``(status, detail, limits)``; never raises."""
    base = _endpoint_base(provider_dict)
    if not base or not key:
        return "skipped", "no endpoint or api key configured", {}
    model = str(provider_dict.get("model") or "")
    headers = {"Authorization": f"Bearer {key}", "accept": "application/json"}
    try:
        # ``follow_redirects=False`` is a security requirement, not a style
        # choice: httpx strips only ``Authorization`` on a cross-origin hop and
        # nothing at all for ``x-api-key``, so following a redirect would hand a
        # provider's api key to whatever host the redirect names.  A probe has no
        # reason to chase redirects; a 3xx is reported as an error instead.
        async with httpx.AsyncClient(timeout=_PROBE_TIMEOUT_S, follow_redirects=False) as client:
            if policy == "anthropic":
                headers.update(
                    {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
                )
                response = await client.post(
                    f"{base}/v1/messages/count_tokens",
                    headers=headers,
                    json={"model": model, "messages": [{"role": "user", "content": "ping"}]},
                )
            else:
                # ``GET /models`` is NOT an auth check on every gateway: some
                # (verified: api.commandcode.ai) serve the catalogue publicly and
                # answer 200 for an invalid token.  So the OpenAI policy uses the
                # one request that always re-authenticates yet costs no tokens:
                # a chat completion with an empty ``messages`` array.  A valid
                # key answers 400 "invalid request"; an invalid one answers 401.
                # ``x-opencode-session`` is required by some gateways to route
                # the request at all (verified: opencode.ai); it is a random id.
                headers["content-type"] = "application/json"
                headers.update(_opencode_session_headers(provider_dict))
                response = await client.post(
                    f"{base}/chat/completions",
                    headers=headers,
                    json={"model": model, "messages": [], "max_tokens": 1},
                )
    except (httpx.HTTPError, OSError, asyncio.TimeoutError) as exc:
        return "unreachable", f"{type(exc).__name__}: {exc}", {}

    limits = _rate_limit_headers(response.headers)
    status_code = response.status_code
    if 200 <= status_code < 300:
        detail = f"HTTP {status_code}"
        if policy == "anthropic":
            with contextlib.suppress(orjson.JSONDecodeError, ValueError):
                counted = orjson.loads(response.content).get("input_tokens")
                if isinstance(counted, int):
                    detail = f"HTTP {status_code}, prompt would use {counted} tokens"
        return "live", detail, limits
    if policy != "anthropic" and status_code in (400, 422):
        # The endpoint parsed our deliberately empty request and rejected it on
        # content: the credentials were accepted.  This is the expected "your
        # key works" answer for the OpenAI policy, and it costs no tokens.
        return "live", f"HTTP {status_code} (authenticated, invalid probe body)", limits
    if status_code in (401, 403):
        return "auth_error", f"HTTP {status_code}", limits
    if status_code == 429:
        return "rate_limited", "HTTP 429", limits
    if status_code == 402:
        return "quota_exceeded", "HTTP 402", limits
    if 300 <= status_code < 400:
        # Deliberately not followed: see the follow_redirects note above.
        return "error", f"HTTP {status_code} redirect not followed", limits
    return "error", f"HTTP {status_code}", limits


async def collect_api_key_usage(
    provider_dict: Any,
    *,
    indexes: Iterable[int] | None = None,
    probe: bool = True,
    work_dir: str | Path | None = None,
) -> list[ApiKeyUsage]:
    """Build the usage report for *provider_dict* (all accounts or *indexes*).

    *indexes* selects specific accounts (``/usage:<number>``); out-of-range
    numbers are clamped into the configured range so an out-of-bounds
    ``_cached_index`` never hides an account.  With ``probe=False`` no network
    request is made and ``status`` stays ``"unknown"``.
    """
    keys = api_keys(provider_dict)
    if not keys:
        return []
    if not isinstance(provider_dict, dict):
        return []
    count = len(keys)
    cache_index = cached_index(provider_dict)
    current = cache_index % count
    if indexes is None:
        selected = list(range(count))
    else:
        selected = []
        for raw in indexes:
            try:
                value = int(raw)
            except (TypeError, ValueError):
                continue
            resolved = value % count
            if resolved not in selected:
                selected.append(resolved)
    url = _endpoint_base(provider_dict)
    model = str(provider_dict.get("model") or "")
    provider_type = str(provider_dict.get("type") or "")
    policy = _usage_policy(provider_type)

    probes: dict[int, tuple[str, str, dict[str, str]]] = {}
    if probe:
        results = await asyncio.gather(
            *(_probe_one(provider_dict, keys[i], policy) for i in selected),
            return_exceptions=True,
        )
        for index, result in zip(selected, results):
            if isinstance(result, BaseException):
                probes[index] = ("error", f"{type(result).__name__}: {result}", {})
            else:
                probes[index] = result

    report: list[ApiKeyUsage] = []
    for index in selected:
        status, detail, limits = probes.get(index, ("unknown", "", {}))
        report.append(
            ApiKeyUsage(
                index=index,
                count=count,
                cache_index=cache_index,
                active=index == current,
                masked_key=mask_api_key(keys[index]),
                ledger=_ledger_record(provider_dict, index, work_dir),
                url=url,
                model=model,
                provider_type=provider_type,
                policy=policy,
                status=status,
                detail=detail,
                limits=limits,
            )
        )
    return report


# ── Rendering ──────────────────────────────────────────────────────────────

_STATUS_LABELS: dict[str, str] = {
    "live": "usable",
    "auth_error": "auth failed",
    "rate_limited": "rate limited",
    "quota_exceeded": "quota exceeded",
    "unreachable": "unreachable",
    "error": "error",
    "skipped": "skipped",
    "unknown": "not probed",
}


def _human_tokens(value: int) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return str(value)


def format_usage_report(report: list[ApiKeyUsage], *, title: str | None = None) -> str:
    """Render a :func:`collect_api_key_usage` report as plain monospace text."""
    if not report:
        return "No api keys configured for the current provider."
    lines: list[str] = []
    head = report[0]
    if title:
        lines.append(title)
    lines.append(
        f"Provider: {head.provider_type or '?'}  {head.url or '?'}"
        + (f"  model: {head.model}" if head.model else "")
    )
    lines.append(
        f"API keys: {head.count}  active: #{head.cache_index % head.count} "
        f"(_cached_index={head.cache_index})"
    )
    for item in report:
        marker = "*" if item.active else " "
        status = _STATUS_LABELS.get(item.status, item.status)
        fields = [
            f"{marker} #{item.index} {item.masked_key}",
            f"[{status}]",
        ]
        if item.detail:
            fields.append(f"({item.detail})")
        lines.append("  ".join(fields))
        usage = item.ledger
        if usage.steps:
            parts = [
                f"steps {usage.steps}",
                f"in {_human_tokens(usage.input_all)}",
                f"out {_human_tokens(usage.output_tokens)}",
                f"total {_human_tokens(usage.total_tokens)}",
            ]
            if usage.cache_read_tokens:
                parts.append(f"cache-read {_human_tokens(usage.cache_read_tokens)}")
            if usage.cache_creation_tokens:
                parts.append(f"cache-write {_human_tokens(usage.cache_creation_tokens)}")
            if usage.last_tokens_per_second:
                parts.append(f"last {usage.last_tokens_per_second:.1f} tok/s")
            lines.append(f"      usage: {', '.join(parts)}")
        else:
            lines.append("      usage: no steps recorded yet")
        if item.limits:
            rendered = ", ".join(f"{k}={v}" for k, v in sorted(item.limits.items()))
            lines.append(f"      server limits: {rendered}")
    if any(item.status == "unknown" for item in report):
        lines.append("  (network probe skipped; usage totals come from this agent's own ledger)")
    return "\n".join(lines)


