"""Tests for output_enhance.py: exit-code semantics, failure hints, redaction."""

import pytest

from kimi_cli.tools.file.bash.output_enhance import (
    annotate_failure,
    interpret_exit_code,
    is_expected_exit,
    redact_sensitive_output,
    shell_exit_hint,
    shell_failure_hint,
)


# ============================================================================
# interpret_exit_code
# ============================================================================

def test_missing_or_older_shim_cannot_exempt_ambiguous_failures(monkeypatch):
    from kimi_cli.tools.file.bash import output_enhance

    for shim in (None, object()):
        monkeypatch.setattr(output_enhance, "_compat_tools", lambda shim=shim: shim)
        assert output_enhance.classify_exit("false && grep x f", 1) == (None, None)
        assert not output_enhance.is_simple_search("grep x f")


def test_exit_apis_prefer_native_when_attribution_is_available(monkeypatch):
    from types import SimpleNamespace

    from kimi_cli.native_loader import get_compat
    from kimi_cli.tools.file.bash import output_enhance

    shim = get_compat("tools")
    native = SimpleNamespace(
        tools=SimpleNamespace(base_command_name=lambda cmd: "native"),
        builtin_tools=SimpleNamespace(
            shell=SimpleNamespace(
                classify_exit=lambda cmd, code: ("native_reason", "native meaning"),
                is_simple_search=lambda cmd: True,
            )
        ),
    )
    monkeypatch.setattr(shim, "_native", native)
    monkeypatch.setattr(shim, "_builtin_shell", None)
    monkeypatch.setattr(shim, "use_native", lambda _: True)
    assert shim.base_command_name("cmd") == "native"
    assert output_enhance.classify_exit("cmd", 1) == ("native_reason", "native meaning")
    assert is_expected_exit("cmd", 1)
    assert interpret_exit_code("cmd", 1) == "native meaning"
    assert output_enhance.is_simple_search("cmd")
    assert output_enhance.classify_exit("grep café", 1)[0] == "no_match"
    assert not output_enhance.is_simple_search("echo café")
    assert shim.classify_exit("cmd", 2**65) == (None, None)
    monkeypatch.setattr(shim, "use_native", lambda _: False)
    assert shim.classify_exit("cmd", 1) == (None, None)
    assert not shim.is_simple_search("cmd")


def test_legacy_shell_kernel_keeps_python_attribution(monkeypatch):
    from types import SimpleNamespace

    from kimi_cli.native_loader import get_compat

    shim = get_compat("tools")
    legacy = SimpleNamespace(
        is_expected_exit=lambda cmd, code: True,
        interpret_exit_code=lambda cmd, code: "No matches found",
    )
    monkeypatch.setattr(shim, "_native", SimpleNamespace(tools=legacy))
    monkeypatch.setattr(shim, "_builtin_shell", legacy)
    monkeypatch.setattr(shim, "use_native", lambda _: True)
    command = "false && grep x"
    assert shim.base_command_name(command) == ""
    assert shim.classify_exit(command, 1) == (None, None)
    assert not shim.is_expected_exit(command, 1)
    assert not shim.is_simple_search(command)
    assert shim.classify_exit("grep x", 1)[0] == "no_match"


class TestInterpretExitCode:
    @pytest.mark.parametrize(
        ("command", "code", "expected"),
        [
            ("grep foo file.txt", 1, "No matches found"),
            ("egrep foo file.txt", 1, "No matches found"),
            ("fgrep foo file.txt", 1, "No matches found"),
            ("rg foo", 1, "No matches found"),
            ("ag foo", 1, "No matches found"),
            ("ack foo", 1, "No matches found"),
            ("diff a b", 1, "Files differ"),
            ("colordiff a b", 1, "Files differ"),
            ("find / -name x", 1, "Some directories were inaccessible"),
            ("test -f x", 1, "Condition evaluated to false"),
            ("[ -f x ]", 1, "Condition evaluated to false"),
            ("curl https://example.com", 6, "Could not resolve host"),
            ("curl https://example.com", 7, "Failed to connect to host"),
            ("curl https://example.com", 22, "HTTP error"),
            ("curl https://example.com", 28, "timed out"),
            ("git diff", 1, "Non-zero exit"),
            ("/usr/bin/git status", 1, "Non-zero exit"),
            ("FOO=1 git diff", 1, "Non-zero exit"),
            ("echo a | grep foo", 1, "No matches found"),
            ("a && b; git diff", 1, "Non-zero exit"),
        ],
    )
    def test_known_meanings(self, command: str, code: int, expected: str) -> None:
        meaning = interpret_exit_code(command, code)
        assert meaning is not None, f"expected a meaning for {command!r} exit {code}"
        assert expected in meaning

    @pytest.mark.parametrize(
        ("command", "code"),
        [
            ("echo hi", 0),
            ("echo hi", None),
            ("nosuchcommand_xyz", 127),
            ("python script.py", 2),
            ("git diff", 2),
            ("grep foo file", 2),
        ],
    )
    def test_no_meaning(self, command: str, code: int | None) -> None:
        assert interpret_exit_code(command, code) is None

    def test_unknown_command_returns_none(self) -> None:
        assert interpret_exit_code("frobnicate --all", 42) is None

    @pytest.mark.parametrize(
        ("command", "code"),
        [
            ("seq 1 1000 | head -1", 141),
            ("producer | tail -5", 141),
            ("echo $(echo x | cat) | head -1", 141),
        ],
    )
    def test_sigpipe_in_pipeline_meaning(self, command: str, code: int) -> None:
        meaning = interpret_exit_code(command, code)
        assert meaning is not None
        assert "SIGPIPE" in meaning

    @pytest.mark.parametrize(
        ("command", "code"),
        [
            ("seq 1 1000", 141),  # no pipeline -> real crash, not truncation
            ("seq 1 1000 || head -1", 141),  # || is not a pipeline
            ("echo 'a | b'", 141),  # pipe inside quotes is data
        ],
    )
    def test_sigpipe_without_pipeline_has_no_meaning(
        self, command: str, code: int
    ) -> None:
        assert interpret_exit_code(command, code) is None

    @pytest.mark.parametrize(
        ("command", "code"),
        [
            # The incident shape: msiexec rejects verbatim //flags (rc 103).
            ("msiexec //a pkg.msi //qb", 103),
            ("msiexec //i wsl.msi //qn", 1639),
            ("cmd //c dir", 1),
            ("tasklist //fi x", 160),
        ],
    )
    def test_doubled_slash_flag_hint(self, command: str, code: int) -> None:
        meaning = interpret_exit_code(command, code)
        assert meaning is not None
        assert "single-slash" in meaning
        assert "path conversion" in meaning

    @pytest.mark.parametrize(
        ("command", "code"),
        [
            # Single-slash spelling: no hint (the failure has another cause).
            ("msiexec /a pkg.msi /qb", 103),
            ("msiexec /i wsl.msi /qn", 1639),
            # Success is never annotated.
            ("msiexec //a pkg.msi //qb", 0),
            # POSIX tools never get the hint.
            ("echo //a ok", 1),
        ],
    )
    def test_no_doubled_slash_flag_hint(self, command: str, code: int | None) -> None:
        assert interpret_exit_code(command, code) is None


# ============================================================================
# is_expected_exit
# ============================================================================

class TestIsExpectedExit:
    """Benign non-zero exits must be classifiable as expected outcomes so shell
    tools report grep/diff/test/find and truncated pipelines as informative
    successes instead of hard failures with retry guidance."""

    @pytest.mark.parametrize(
        ("command", "code"),
        [
            ("grep foo file.txt", 1),
            ("egrep foo file.txt", 1),
            ("fgrep foo file.txt", 1),
            ("rg foo", 1),
            ("ag foo", 1),
            ("ack foo", 1),
            ("diff a b", 1),
            ("colordiff a b", 1),
            ("find / -name x", 1),
            ("test -f x", 1),
            ("[ -f x ]", 1),
            ("echo a | grep foo", 1),
            ("seq 1 1000 | head -1", 141),
            ("producer | tail -5", 141),
        ],
    )
    def test_expected(self, command: str, code: int) -> None:
        assert is_expected_exit(command, code) is True

    @pytest.mark.parametrize(
        ("command", "code"),
        [
            ("echo hi", 0),
            ("echo hi", None),
            ("nosuchcommand_xyz", 127),
            ("python script.py", 2),
            ("git diff", 1),  # git 1 is ambiguous -> stays a failure
            ("grep foo file", 2),
            ("seq 1 1000", 141),  # no pipeline -> real crash
            ("seq 1 1000 || head -1", 141),  # || is not a pipeline
            ("echo 'a | b'", 141),  # pipe inside quotes is data
        ],
    )
    def test_not_expected(self, command: str, code: int | None) -> None:
        assert is_expected_exit(command, code) is False

    @pytest.mark.parametrize(
        ("command", "code", "expected"),
        [
            ("false && test -f existing", 1, False),
            ("false && grep x existing", 1, False),
            ("python -m unittest test_probe && test -f existing", 1, False),
            ("pytest &&\n grep x existing", 1, False),
            ("unknown | grep x", 1, False),  # pipefail could have propagated unknown's exit
            ("false && (grep x existing)", 1, False),
            ("unknown $(grep x existing)", 1, False),
            ("unknown # && grep x", 1, False),
            ("unknown 'x && grep' y", 1, False),
            ("unknown && producer | head", 141, False),
            ("producer | head && unknown", 141, False),
            ("grep x < missing", 1, False),  # shell redirection itself failed
            ("true && grep x existing", 1, True),
            (": && test -f missing", 1, True),
            ("false || grep x existing", 1, True),
            ("grep 'x && y' existing", 1, True),
            ('"/usr/bin/grep" x existing', 1, True),
            ('grep "x | y ; z" existing', 1, True),
            (r"grep x\&\&y existing", 1, True),
            ("test -f '空 && 格'", 1, True),
            ("seq 100000 | head -1", 141, True),
        ],
    )
    def test_exit_attribution(self, command: str, code: int, expected: bool) -> None:
        from kimi_cli.native_loader import get_compat

        shim = get_compat("tools")
        for classify, explain in (
            (is_expected_exit, interpret_exit_code),
            (shim.is_expected_exit, shim.interpret_exit_code),
            (shim._compat_is_expected_exit, shim._compat_interpret_exit_code),
        ):
            assert classify(command, code) is expected
            assert bool(explain(command, code)) is expected


# ============================================================================
# annotate_failure
# ============================================================================

class TestAnnotateFailure:
    @pytest.mark.parametrize(
        ("output", "expected"),
        [
            ("bash: foo: command not found", "command was not found"),
            (
                "'foo' is not recognized as an internal or external command",
                "command was not found",
            ),
            ("cat: nope: No such file or directory", "does not exist"),
            (
                "ls: cannot access 'x': No such file or directory",
                "does not exist",
            ),
            (
                "Traceback (most recent call last):\nModuleNotFoundError: No module named 'requests'",
                "Python module requests is missing",
            ),
            ("Permission denied", "Permission denied"),
            (
                "mkdir: cannot create directory 'x': Permission denied",
                "Permission denied",
            ),
        ],
    )
    def test_hints(self, output: str, expected: str) -> None:
        hint = annotate_failure(output, "some command", 1)
        assert hint is not None
        assert expected in hint

    def test_no_hint_on_clean_output(self) -> None:
        assert annotate_failure("everything looks fine", "ls", 0) is None

    def test_no_hint_on_empty_output(self) -> None:
        assert annotate_failure("", "ls", 1) is None

    def test_missing_path_hint_uses_current_tool_names(self) -> None:
        """The hint must name the current tools (`read`), never the
        retired `Glob`/`ReadFile` spellings, on BOTH the native and the
        pure-Python path."""
        legacy = ("`Glob`", "ReadFile", "`Grep`", "`Bash`", "TaskOutput")
        for native in (True, False):
            from unittest import mock

            import kimi_cli.tools.file.bash.output_enhance as mod

            with mock.patch.object(mod, "_native_use_native", lambda _k, _n=native: _n):
                hint = mod.annotate_failure("ls: cannot access 'x': No such file or directory", "ls", 2)
            assert hint is not None
            assert "`read`" in hint
            assert "`glob`" not in hint.lower()
            for name in legacy:
                assert name not in hint, f"legacy tool name {name!r} leaked on native={native}"


# ============================================================================
    # ============================================================================
    # shell_exit_hint / shell_failure_hint
    # ============================================================================
    class TestShellExitHint:
        @pytest.mark.parametrize(
            ("code", "output", "expected"),
            [
                # bash's own codes (GNU Bash manual 3.7.5)
                (2, "bash: -c: line 1: syntax error near unexpected token `)'", "syntax error"),
                (2, "bash: cd: too many arguments", "shell builtin"),
                (126, "bash: ./x: Is a directory", "Exit 126"),
                (127, "bash: x: command not found", "Exit 127"),
                (127, "bash: X: unbound variable", "`set -u`"),
                (130, "", "SIGINT"),
                (143, "", "SIGTERM"),
                (137, "Killed", "SIGKILL"),
                (141, "", "SIGPIPE"),
                # Git Bash reports a killed top-level shell as N<<8
                (3840, "", "SIGTERM"),
                (2304, "", "SIGKILL"),
            ],
        )
        def test_bash_hints(self, code: int, output: str, expected: str) -> None:
            hint = shell_exit_hint("bash", "some command", code, output)
            assert hint is not None
            assert expected in hint

        @pytest.mark.parametrize(
            ("code", "output", "expected"),
            [
                (1, "\x1b[31;1mParserError: \x1b[0m Missing closing ')'", "could not be parsed"),
                (1, "The term 'x' is not recognized as a name of a cmdlet", "could not resolve"),
                (1, "Write-Error: Exception: boom", "terminating error"),
                (64, "Usage: pwsh[.exe] [-Command ...]", "command line"),
                (4294967295, "", "unsigned form of -1"),
            ],
        )
        def test_pwsh_hints(self, code: int, output: str, expected: str) -> None:
            hint = shell_exit_hint("pwsh", "some command", code, output)
            assert hint is not None
            assert expected in hint

        @pytest.mark.parametrize(
            ("tool", "code", "output"),
            [
                ("bash", 2, ""),  # a deliberate `exit 2` is not a syntax error
                # A compiler's own "syntax error" (exit 2) must not be blamed
                # on bash.
                ("bash", 2, "compiler: syntax error in file.c:42"),
                ("bash", 2, "cd: too many arguments"),  # no bash: prefix
                ("bash", 255, ""),
                ("bash", 42, ""),
                ("bash", 0, "syntax error"),
                ("bash", None, "syntax error"),
                ("pwsh", 1, ""),  # a deliberate exit 1 / native code 1
                # A native program's own "Exception:" text is not PowerShell's
                # terminating-error marker (the wrapper prints Write-Error:).
                ("pwsh", 1, "Exception: boom"),
                # cmd.exe's own "not recognized" text is not PowerShell's
                # CommandNotFoundException.
                ("pwsh", 1, "'x' is not recognized as an internal or external command"),
                ("pwsh", 64, ""),  # a deliberate exit 64
                ("pwsh", 42, ""),
                ("zsh", 2, "syntax error"),
            ],
        )
        def test_no_hint_without_shell_signature(
            self, tool: str, code: int | None, output: str
        ) -> None:
            assert shell_exit_hint(tool, "some command", code, output) is None

        def test_combines_output_and_shell_hint(self) -> None:
            hint = shell_failure_hint(
                "bash", "nosuchcmd", 127, "bash: nosuchcmd: command not found"
            )
            assert hint is not None
            assert "command was not found" in hint
            assert "Exit 127" in hint

        def test_deduplicates(self) -> None:
            assert shell_failure_hint("bash", "ls", 42, "") is None
            assert shell_failure_hint("bash", "ls", 0, "syntax error") is None

    # foreground_background_guidance (shell timeout hint)
# ============================================================================

class TestForegroundBackgroundGuidance:
    def test_hint_names_job_output(self) -> None:
        """The long-running-command hint must name `job_output` (not the
        retired `TaskOutput` tool) on BOTH the native and the pure-Python path."""
        for native in (True, False):
            from unittest import mock

            import kimi_cli.tools.file.bash.safety as mod

            with mock.patch.object(mod, "_native_use_native", lambda _k, _n=native: _n):
                hint = mod.foreground_background_guidance("npm run dev")
            assert hint is not None
            assert "`job_output`" in hint
            assert "TaskOutput" not in hint

    def test_no_hint_for_ordinary_command(self) -> None:
        from kimi_cli.tools.file.bash.safety import foreground_background_guidance

        assert foreground_background_guidance("ls -la") is None


# ============================================================================
# redact_sensitive_output
# ============================================================================

_JWT = (
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
    "eyJzdWIiOiIxMjM0NTY3ODkwIn0."
    "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
)


class TestRedactSensitiveOutput:
    def test_jwt_masked(self) -> None:
        out = redact_sensitive_output(_JWT)
        assert "[REDACTED]" in out
        assert "eyJ" not in out

    def test_pem_private_key_masked(self) -> None:
        pem = (
            "-----BEGIN RSA PRIVATE KEY-----\n"
            "MIIEpAIBAAKCAQEA1234567890ABCDEF\n"
            "-----END RSA PRIVATE KEY-----"
        )
        out = redact_sensitive_output(pem)
        assert "[REDACTED]" in out
        assert "PRIVATE KEY" not in out

    def test_github_token_masked(self) -> None:
        out = redact_sensitive_output("token=ghp_1234567890123456789012")
        assert "ghp_" not in out
        assert "[REDACTED]" in out

    def test_github_pat_masked(self) -> None:
        out = redact_sensitive_output("github_pat_1234567890_ABCDEFGHIJKLMNOPQRST")
        assert "github_pat" not in out
        assert "[REDACTED]" in out

    def test_gitlab_token_masked(self) -> None:
        out = redact_sensitive_output("glpat-12345678901234567890")
        assert "[REDACTED]" in out
        assert "glpat" not in out

    def test_aws_key_masked(self) -> None:
        out = redact_sensitive_output("AKIAIOSFODNN7EXAMPLE")
        assert "[REDACTED]" in out
        assert "AKIA" not in out

    def test_auth_header_masked(self) -> None:
        out = redact_sensitive_output("Authorization: Bearer abcdefgh1234")
        assert "abcdefgh1234" not in out
        assert "authorization" not in out.lower()

    def test_api_key_header_masked(self) -> None:
        out = redact_sensitive_output("x-api-key: secret123")
        assert "secret123" not in out

    def test_url_userinfo_masked_keeps_scheme(self) -> None:
        out = redact_sensitive_output("https://user:pass123@example.com/path")
        assert "[REDACTED]" in out
        assert "pass123" not in out
        assert out.startswith("https://")

    def test_password_assignment_masked(self) -> None:
        out = redact_sensitive_output("password=hunter2secret")
        assert "hunter2secret" not in out
        assert "[REDACTED]" in out

    def test_short_password_not_masked(self) -> None:
        out = redact_sensitive_output("password=x")
        assert "password=x" in out

    def test_bearer_token_masked(self) -> None:
        out = redact_sensitive_output("token value: Bearer abcdefghijklmnopqrstuvwxyz012345")
        assert "[REDACTED]" in out

    def test_plain_text_unchanged(self) -> None:
        text = "build succeeded in 3.2s\nall tests passed"
        assert redact_sensitive_output(text) == text

    def test_empty_output(self) -> None:
        assert redact_sensitive_output("") == ""
