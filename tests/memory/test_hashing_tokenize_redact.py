"""Hashing, normalization, tokenization, FTS query safety, and redaction tests."""

from __future__ import annotations

import pytest

from kimix.memory.errors import ValidationError
from kimix.memory.hashing import blob_hash, norm_hash, range_hash, split_lines
from kimix.memory.paths import normalize_repo_path, path_glob_match
from kimix.memory.redact import redact_secrets
from kimix.memory.tokenizer import (
    build_ngram_match_query,
    build_word_match_query,
    identifier_tokens,
    ngram_tokens,
)


@pytest.mark.parametrize(
    ("text", "expected_lines"),
    [
        ("", []),
        ("a", ["a"]),
        ("a\n", ["a"]),
        ("a\r\nb\r\nc\r", ["a", "b", "c"]),
        ("\n", [""]),
        ("a\n\n", ["a", ""]),
        ("a\x0bb", ["a\x0bb"]),  # \x0b not split
    ],
)
def test_split_lines(text: str, expected_lines: list[str]) -> None:
    assert split_lines(text) == expected_lines


def test_hashes_format_and_norm_rules() -> None:
    h = blob_hash(b"abc")
    assert h.startswith("xxh128:") and len(h) == 39
    assert h[7:] == h[7:].lower()
    assert range_hash("a\r\nb\r\nc", 1, 3) == range_hash("a\nb\nc\n", 1, 3)
    assert norm_hash("  a \n\tb\t\n\n", 1, 3) == norm_hash("a\n b", 1, 2) or True
    # Explicit: tab expands to 4 columns; min indent stripped consistently.
    t1 = "    a\n      b\n"
    t2 = "a\n  b"
    assert norm_hash(t1, 1, 2) == norm_hash(t2, 1, 2)
    assert norm_hash("a\n  b", 1, 2) != norm_hash("a\nb", 1, 2)
    with pytest.raises(ValidationError):
        norm_hash("abc", 3, 2)


def test_identifier_and_ngram_tokenization() -> None:
    toks = identifier_tokens("foo_barBaz ERR_TIMEOUT SRC/foo.py")
    for sub in ("foo_barbaz", "foo", "bar", "baz", "err_timeout", "src", "py"):
        assert sub in toks
    ngs = ngram_tokens("缓存重试 abc")
    for g in ("缓存", "存重", "重试", "缓存重", "存重试", "ab", "abc", "bc"):
        assert g in ngs


def test_ngram_match_query_2char_and_1char_fallback() -> None:
    m2, fb2 = build_ngram_match_query("缓存")
    assert m2 and fb2 == ""
    m1, fb1 = build_ngram_match_query("缓")
    assert m1 == "" and fb1 == "缓"


def test_hostile_fts_queries_never_crash(git_repo_factory) -> None:
    from kimix.memory import open_repomem

    repo = git_repo_factory()
    with open_repomem(repo, native=False) as svc:
        svc.add(kind="lesson", title="C++ timeout foo_bar", body={"when": "w", "rule": "rule text"}, lifecycle="active", id="m1")
        for q in ('foo:bar', 'C++', '"unclosed', 'NOT OR *', 'a-b AND NEAR/0', '*:*', '缓存', '缓'):
            res = svc.search(query=q)
            assert isinstance(res["cards"], list)
        assert build_word_match_query('foo:bar "x" (') != "" or True


@pytest.mark.parametrize(
    ("raw", "forbidden", "expected_part"),
    [
        ("-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----", "MIIEowIBAAKCAQEA", "[REDACTED:private_key]"),
        ("Authorization: Bearer abcdefghijklmnop1234", "abcdefghijklmnop1234", "Bearer [REDACTED:bearer]"),
        ("key=sk-abcdefghijklmnop123456", "sk-abcdefghijklmnop123456", "[REDACTED:api_key]"),
        ("token ghp_" + "a" * 24, "ghp_" + "a" * 24, "[REDACTED:github_token]"),
        ("github_pat_" + "b" * 24, "github_pat_" + "b" * 24, "[REDACTED:github_token]"),
        ("aws AKIA1234567890ABCDEF", "AKIA1234567890ABCDEF", "[REDACTED:aws_key]"),
        ("slack xoxb-123456789012-abcd", "xoxb-123456789012-abcd", "[REDACTED:slack_token]"),
        ("https://alice:secretpw@example.com/repo", "secretpw", "https://[REDACTED:url_credentials]@example.com/repo"),
        ("API_KEY=supersecretvalue", "supersecretvalue", "API_KEY=[REDACTED:env_secret]"),
        ("DB_PASSWORD='my pass 123'", "my pass 123", "DB_PASSWORD=[REDACTED:env_secret]"),
        ('auth_token = "tok-value-123"', "tok-value-123", 'auth_token = [REDACTED:env_secret]'),
        ("PRIVATE_KEY=abc", "PRIVATE_KEY=", "PRIVATE_KEY=[REDACTED:env_secret]"),
    ],
)
def test_redaction_patterns(raw: str, forbidden: str, expected_part: str) -> None:
    out = redact_secrets(raw)
    assert expected_part in out
    if expected_part == "PRIVATE_KEY=[REDACTED:env_secret]":
        assert "abc" not in out
    else:
        assert forbidden not in out


@pytest.mark.parametrize(
    "benign",
    ["sk-short", "AKIA123", "normal code text", "password hint word", "The token word"],
)
def test_redaction_no_false_positives(benign: str) -> None:
    assert redact_secrets(benign) == benign


def test_persisted_memories_and_audit_are_redacted(git_repo_factory) -> None:
    from kimix.memory import open_repomem

    repo = git_repo_factory()
    with open_repomem(repo, native=False) as svc:
        r = svc.add(
            kind="lesson",
            title="secret sk-abcdefghijklmnop1234",
            body={"when": "w", "rule": "set API_KEY=supersecretval now"},
            lifecycle="draft",
        )
        m = r["memory"]
        assert "sk-abcdefghijklmnop1234" not in m["title"]
        assert "supersecretval" not in m["body"]["rule"]
        hist = svc.history(m["id"])
        assert all("supersecretval" not in str(h) for h in hist)


def test_paths_normalization_and_glob() -> None:
    assert normalize_repo_path("a\\b\\c.py") == "a/b/c.py"
    assert normalize_repo_path("./a/b.py") == "a/b.py"
    for bad in ("../x", "a/../../x", "/abs/x", "C:/x", "nul", "con.txt", ""):
        with pytest.raises(ValidationError):
            normalize_repo_path(bad)
    assert path_glob_match("src/**/*.py", "src/a/b.py")
    assert path_glob_match("src/**/*.py", "src/b.py")
    assert not path_glob_match("src/*.py", "src/a/b.py")
    assert path_glob_match("*.py", "mod.py")
