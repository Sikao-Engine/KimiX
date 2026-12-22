"""Content hashing + expected-version matching helpers (Phase 4 §2.3).

Shared by ``write`` / ``edit`` / ``apply_patch`` for the optional
``expected_hash`` (xxh64, as exposed by ``read`` / ``snapshot_store``) and
``expected_sha256`` parameters.  Kept outside ``kimi_cli/tools`` because
``sha256`` legitimately needs the stdlib ``hashlib`` (the repository
performance policy replaces *non-crypto* hashing with xxhash).
"""

from __future__ import annotations

import hashlib

import xxhash


def xxh64_hex(text: str) -> str:
    """Full xxhash64 hex digest of *text* (UTF-8)."""
    return xxhash.xxh64(text.encode("utf-8", errors="replace")).hexdigest()


def xxh64_short(text: str) -> str:
    """First 8 hex characters of the xxhash64 digest (snapshot-store style)."""
    return xxh64_hex(text)[:8]


def snapshot_tag(text: str) -> str:
    """4-hex snapshot-store tag (xxHash32 low 16 bits, LF/BOM normalized)."""
    normalized = text
    if normalized.startswith("\ufeff"):
        normalized = normalized[1:]
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    digest = xxhash.xxh32(normalized.encode("utf-8", errors="replace"), 0).intdigest()
    return f"{digest & 0xFFFF:04X}"


def sha256_hex_bytes(data: bytes) -> str:
    """Full sha256 hex digest of raw *data*."""
    return hashlib.sha256(data).hexdigest()


def sha256_hex(text: str) -> str:
    """Full sha256 hex digest of *text* encoded as UTF-8."""
    return sha256_hex_bytes(text.encode("utf-8", errors="replace"))


def _strip_prefix(value: str) -> str:
    text = value.strip().lower()
    for prefix in ("sha256:", "sha256=", "xxh64:", "xxh64=", "xxhash:", "xxhash=", "0x"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
    return text


def expected_hash_matches(text: str, expected_hash: str | None) -> bool:
    """True when *expected_hash* matches the current *text* content.

    Accepts:
    * the full xxh64 hex digest (as exposed by ``read``'s ``content_xxh64``),
    * the first 8 hex characters (snapshot-store short tag),
    * the 4-hex snapshot-store xxHash32 tag (``compute_file_hash``),
    * a sha256 hex digest (for callers that standardize on sha256).
    """
    if not expected_hash:
        return True
    expected = _strip_prefix(expected_hash)
    if not expected:
        return True
    candidates = {
        xxh64_hex(text),
        xxh64_short(text),
        snapshot_tag(text).lower(),
        sha256_hex(text),
    }
    if expected in candidates:
        return True
    # Prefix matches (e.g. a shortened xxh64/sha256 digest of at least 8 chars).
    if len(expected) >= 8:
        return any(cand.startswith(expected) for cand in candidates)
    return False


def expected_sha256_matches(text: str, expected_sha256: str | None) -> bool:
    """True when *expected_sha256* matches the current *text* content."""
    if not expected_sha256:
        return True
    expected = _strip_prefix(expected_sha256)
    if not expected:
        return True
    actual = sha256_hex(text)
    if expected == actual:
        return True
    if len(expected) >= 8:
        return actual.startswith(expected)
    return False


def check_expected_version(
    text: str,
    *,
    expected_hash: str | None = None,
    expected_sha256: str | None = None,
) -> str | None:
    """Return an error message when an expected hash mismatches, else None."""
    if expected_sha256 and not expected_sha256_matches(text, expected_sha256):
        return (
            f"expected_sha256 ({expected_sha256.strip()}) does not match the "
            f"current content (sha256={sha256_hex(text)})."
        )
    if expected_hash and not expected_hash_matches(text, expected_hash):
        return (
            f"expected_hash ({expected_hash.strip()}) does not match the "
            f"current content (xxh64={xxh64_hex(text)})."
        )
    return None


__all__ = [
    "check_expected_version",
    "expected_hash_matches",
    "expected_sha256_matches",
    "sha256_hex",
    "sha256_hex_bytes",
    "snapshot_tag",
    "xxh64_hex",
    "xxh64_short",
]
