"""Tests for the python tool interpreter resolution, env building and hints."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from kimi_agent_sdk import ToolError, ToolOk
from kimi_cli.tools.py import Params as PythonParams
from kimi_cli.tools.py import python


def _long_output() -> str:
    """~176 KB of distinct lines that survive the dedup/micro-compress pipeline
    (random-ish per-line md5 suffix defeats near-duplicate folding)."""
    return "\n".join(
        f"line_{i:05d}_{hashlib.md5(f'rand-{i}-seed'.encode()).hexdigest()}"
        for i in range(4000)
    )


@pytest.fixture
def tool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> python:
    session = MagicMock()
    session.custom_data = {}
    # Deterministic config: empty config_json so `python.*` gates read defaults.
    session.custom_config = {"config_json": {}}
    session.dir = tmp_path / ".kimi" / "sessions" / "test"
    session.dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.delenv("KIMIX_PYTHON_EXECUTABLE", raising=False)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    # Deterministic PATH: no pre-existing python, so the sys.executable fallback
    # tests stay independent of the host machine's PATH.
    monkeypatch.setenv("PATH", "")
    # Isolate cwd from any real project .venv on this machine.
    monkeypatch.chdir(tmp_path)
    t = python(session=session)
    yield t  # type: ignore[misc]


def _venv_python(venv_dir: Path) -> Path:
    """Create (empty) the interpreter of *venv_dir* in this host's venv layout.

    Windows venvs use ``Scripts/python.exe``, POSIX venvs ``bin/python``; the
    tool only accepts the layout of the running host (a Windows ``.exe`` shim
    is not executable on POSIX), so the fixture must follow it too.
    """
    relative = Path("Scripts", "python.exe") if os.name == "nt" else Path("bin", "python")
    venv_py = venv_dir / relative
    venv_py.parent.mkdir(parents=True, exist_ok=True)
    venv_py.touch()
    return venv_py


class TestResolvepython:
    def test_fallback_to_sys_executable(self, tool: python) -> None:
        assert tool._resolve_python(PythonParams(mode="interactive")) == sys.executable

    def test_env_override(
        self, tool: python, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = tmp_path / "fakepython.exe"
        fake.touch()
        monkeypatch.setenv("KIMIX_PYTHON_EXECUTABLE", str(fake))
        assert tool._resolve_python(PythonParams(mode="interactive")) == str(fake)

    def test_env_override_nonexistent_ignored(
        self, tool: python, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("KIMIX_PYTHON_EXECUTABLE", str(tmp_path / "missing.exe"))
        assert tool._resolve_python(PythonParams(mode="interactive")) == sys.executable

    def test_project_venv_discovery(self, tool: python, tmp_path: Path) -> None:
        venv_py = _venv_python(tmp_path / ".venv")
        # session dir is under tmp_path, so discovery walks up and finds .venv
        assert tool._resolve_python(PythonParams(mode="interactive")) == str(venv_py)

    def test_virtual_env_fallback(
        self, tool: python, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # session dir is NOT under the venv root so only VIRTUAL_ENV matches
        venv_root = tmp_path / "elsewhere" / "myenv"
        venv_py = _venv_python(venv_root)
        monkeypatch.setenv("VIRTUAL_ENV", str(venv_root))
        assert tool._resolve_python(PythonParams(mode="interactive")) == str(venv_py)

    def test_priority_order(
        self, tool: python, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        venv_py = _venv_python(tmp_path / ".venv")
        override = tmp_path / "override.exe"
        override.touch()
        # project .venv beats VIRTUAL_ENV
        other_root = tmp_path / "other"
        _venv_python(other_root)
        monkeypatch.setenv("VIRTUAL_ENV", str(other_root))
        assert tool._resolve_python(PythonParams(mode="interactive")) == str(venv_py)
        # override beats project .venv
        monkeypatch.setenv("KIMIX_PYTHON_EXECUTABLE", str(override))
        tool._resolved_python = None  # bypass cache
        assert tool._resolve_python(PythonParams(mode="interactive")) == str(override)

    def test_cache_revalidated_when_deleted(self, tool: python, tmp_path: Path) -> None:
        venv_py = _venv_python(tmp_path / ".venv")
        assert tool._resolve_python(PythonParams(mode="interactive")) == str(venv_py)
        venv_py.unlink()
        assert tool._resolve_python(PythonParams(mode="interactive")) == sys.executable

    def test_host_layout_preferred_when_both_layouts_exist(
        self, tool: python, tmp_path: Path
    ) -> None:
        """A checkout shared with the other OS can hold both layouts; the host's
        own interpreter must win."""
        venv_dir = tmp_path / ".venv"
        native = _venv_python(venv_dir)
        # Present the *other* platform's layout as well.
        foreign_relative = (
            Path("bin", "python") if os.name == "nt" else Path("Scripts", "python.exe")
        )
        foreign = venv_dir / foreign_relative
        foreign.parent.mkdir(parents=True, exist_ok=True)
        foreign.touch()
        assert tool._resolve_python(PythonParams(mode="interactive")) == str(native)

    @pytest.mark.skipif(os.name == "nt", reason="POSIX-only regression guard")
    def test_windows_scripts_layout_is_ignored_on_posix(
        self, tool: python, tmp_path: Path
    ) -> None:
        """Regression: a Windows ``.venv/Scripts/python.exe`` in a repo mounted
        into WSL is not runnable there, so it must never be resolved (spawning
        it fails through interop with "can't open file")."""
        windows_py = tmp_path / ".venv" / "Scripts" / "python.exe"
        windows_py.parent.mkdir(parents=True)
        windows_py.touch()
        assert tool._resolve_python(PythonParams(mode="interactive")) == sys.executable

    def test_resolve_python_prefers_path_over_host_sys_executable(
        self, tool: python, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_dir = tmp_path / "fakebin"
        fake_dir.mkdir()
        fake = fake_dir / ("python.exe" if os.name == "nt" else "python")
        fake.write_text("")
        if os.name != "nt":
            fake.chmod(0o755)
        monkeypatch.setenv("PATH", str(fake_dir))
        monkeypatch.setenv("PATHEXT", ".EXE;.BAT;.CMD")
        resolved = tool._resolve_python(PythonParams(mode="interactive"))
        assert os.path.normcase(resolved) == os.path.normcase(str(fake))

    def test_resolve_python_skips_windows_apps_stub(
        self, tool: python, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stub_dir = tmp_path / "WindowsApps"
        stub_dir.mkdir()
        stub = stub_dir / ("python.exe" if os.name == "nt" else "python")
        stub.write_text("")
        if os.name != "nt":
            stub.chmod(0o755)
        monkeypatch.setenv("PATH", str(stub_dir))
        monkeypatch.setenv("PATHEXT", ".EXE;.BAT;.CMD")
        assert tool._resolve_python(PythonParams(mode="interactive")) == sys.executable

    def test_resolve_python_ignores_unrelated_cwd_venv_when_workspace_set(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A workspace without `.venv` must use PATH python, not an unrelated cwd `.venv`."""
        cwd_dir = tmp_path / "kimix_repo"
        cwd_dir.mkdir()
        _venv_python(cwd_dir / ".venv")

        work_dir = tmp_path / "bench_task"
        work_dir.mkdir()
        path_bin = tmp_path / "project_bin"
        path_bin.mkdir()
        path_py = path_bin / ("python.exe" if os.name == "nt" else "python")
        path_py.write_text("")
        if os.name != "nt":
            path_py.chmod(0o755)

        monkeypatch.chdir(cwd_dir)
        monkeypatch.setenv("PATH", str(path_bin))
        monkeypatch.setenv("PATHEXT", ".EXE;.BAT;.CMD")
        monkeypatch.delenv("KIMIX_PYTHON_EXECUTABLE", raising=False)
        monkeypatch.delenv("VIRTUAL_ENV", raising=False)
        from types import SimpleNamespace

        session = SimpleNamespace(
            dir=cwd_dir,
            work_dir=work_dir,
            id="s-bench",
            custom_config={},
        )
        t = python(session)
        resolved = t._resolve_python(PythonParams(mode="interactive"))
        assert os.path.normcase(resolved) == os.path.normcase(str(path_py))


class TestBuildEnv:
    @pytest.fixture
    def fake_share_dir(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        """Patch get_share_dir to a tmp_path containing a fake bin directory."""
        share = tmp_path / "share"
        (share / "bin").mkdir(parents=True)
        monkeypatch.setattr("kimi_cli.tools.py.get_share_dir", lambda: share)
        monkeypatch.delenv("VIRTUAL_ENV", raising=False)
        return share

    def test_env_for_non_venv_prepends_shared_bin(
        self, fake_share_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Ensure the shared bin is NOT already first so we exercise the build path.
        monkeypatch.setenv(
            "PATH", os.pathsep.join(["/usr/bin", "/bin", str(fake_share_dir / "bin")])
        )
        non_venv_python = str(fake_share_dir.parent / "python.exe")
        env = python._build_env(non_venv_python)
        assert env is not None
        assert env["PATH"].split(os.pathsep)[0] == str(fake_share_dir / "bin")
        assert env.get("VIRTUAL_ENV") is None

    def test_env_when_parent_not_scripts_bin(
        self, fake_share_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        exe = fake_share_dir.parent / "python.exe"
        exe.touch()
        monkeypatch.setenv("PATH", os.pathsep.join(["/usr/bin", "/bin"]))
        env = python._build_env(str(exe))
        assert env is not None
        assert env["PATH"].split(os.pathsep)[0] == str(fake_share_dir / "bin")
        assert env.get("VIRTUAL_ENV") is None

    def test_env_prepends_shared_bin_then_venv_bin_and_sets_virtual_env(
        self, fake_share_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        venv = fake_share_dir.parent / ".venv"
        scripts = venv / "Scripts"
        scripts.mkdir(parents=True)
        exe = scripts / "python.exe"
        exe.touch()
        (venv / "pyvenv.cfg").touch()
        monkeypatch.setenv("PATH", os.pathsep.join(["/usr/bin", "/bin"]))
        env = python._build_env(str(exe))
        assert env is not None
        path_entries = env["PATH"].split(os.pathsep)
        assert path_entries[0] == str(fake_share_dir / "bin")
        assert path_entries[1] == str(scripts)
        assert env["VIRTUAL_ENV"] == str(venv)

    def test_env_without_pyvenv_cfg(
        self, fake_share_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        scripts = fake_share_dir.parent / "weird" / "Scripts"
        scripts.mkdir(parents=True)
        exe = scripts / "python.exe"
        exe.touch()
        monkeypatch.setenv("PATH", os.pathsep.join(["/usr/bin", "/bin"]))
        env = python._build_env(str(exe))
        assert env is not None
        assert env["PATH"].split(os.pathsep)[0] == str(fake_share_dir / "bin")
        assert env.get("VIRTUAL_ENV") is None

    def test_global_rtk_is_shadowed_by_shared_bin(
        self, fake_share_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        global_rtk = fake_share_dir.parent / "global_rtk"
        global_rtk.mkdir()
        monkeypatch.setenv(
            "PATH", os.pathsep.join([str(global_rtk), "/usr/bin", "/bin"])
        )
        # Use a non-venv interpreter path so we exercise the non-venv branch.
        non_venv_python = str(fake_share_dir.parent / "python.exe")
        env = python._build_env(non_venv_python)
        assert env is not None
        path_entries = env["PATH"].split(os.pathsep)
        assert path_entries[0] == str(fake_share_dir / "bin")
        assert path_entries[1] == str(global_rtk)


class TestModuleNotFoundHint:
    def test_hint_present(self) -> None:
        output = "Traceback ...\nModuleNotFoundError: No module named 'foo'\n"
        hint = python._module_not_found_hint(output, r"C:\proj\.venv\Scripts\python.exe")
        assert r"C:\proj\.venv\Scripts\python.exe" in hint
        assert "-m pip install foo" in hint

    def test_no_hint_for_other_errors(self) -> None:
        assert python._module_not_found_hint("ValueError: bad", "python") == ""

    def test_module_not_found_hint_local_module_no_pip_install(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "solution.py").write_text("X = 1\n", encoding="utf-8")
        hint = python._module_not_found_hint(
            "ModuleNotFoundError: No module named 'solution'",
            r"C:\proj\.venv\Scripts\python.exe",
            work_dir=tmp_path,
        )
        assert "pip install solution" not in hint
        assert "local" in hint.lower()
        assert "PYTHONPATH" in hint

    def test_module_not_found_hint_host_venv_no_pip_pollution(
        self, tmp_path: Path
    ) -> None:
        hint = python._module_not_found_hint(
            "ModuleNotFoundError: No module named 'requests'",
            sys.executable,
            work_dir=tmp_path,
        )
        assert "-m pip install requests" not in hint
        assert "Kimix's own runtime venv" in hint


# ---------------------------------------------------------------------------
# WP2: cwd / workdir / deduplicate_output params removed
# ---------------------------------------------------------------------------
class TestNoCwdParam:
    def test_cwd_workdir_dedup_params_removed(self) -> None:
        props = PythonParams.model_json_schema()["properties"]
        for gone in ("cwd", "workdir", "deduplicate_output", "token_kill"):
            assert gone not in props, f"{gone} must be removed from Params"

    def test_extra_cwd_input_ignored(self) -> None:
        # Pydantic ignores unknown fields by default; the tool no longer
        # reads cwd, so a stray cwd input has no effect.
        p = PythonParams(code="print(1)", cwd=r"C:\work")  # type: ignore[call-arg]
        assert not hasattr(p, "cwd")


# ---------------------------------------------------------------------------
# WP2: ProcessTask wiring — scrub_env / redact kwargs (cwd removed)
# ---------------------------------------------------------------------------
def _fake_process_task(monkeypatch: pytest.MonkeyPatch, output: str = "fake output"):
    """Patch ``kimi_cli.tools.py.ProcessTask`` with a fake that records ctor kwargs
    and behaves like a successfully completed process."""
    import unittest.mock as um

    inst = um.AsyncMock()
    inst.start.return_value = "fake-task-id"
    inst.thread_is_alive.return_value = False
    inst.wait_with_monitor = um.AsyncMock(return_value=(True, 0.0, False))
    inst.stream = um.AsyncMock()
    inst.stream.pop_output.return_value = output
    inst.stream.success.return_value = True
    inst.stream.exit_code = 0
    mock_cls = um.Mock(return_value=inst)
    monkeypatch.setattr("kimi_cli.tools.py.ProcessTask", mock_cls)
    return mock_cls


class TestProcessTaskWiring:
    @pytest.mark.asyncio
    async def test_process_task_runs_in_workspace_cwd(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The python tool runs scripts with the workspace as cwd + PYTHONPATH."""
        mock_cls = _fake_process_task(monkeypatch)
        result = await tool(PythonParams(code="print('x')"))
        assert isinstance(result, ToolOk)
        mock_cls.assert_called_once()
        kwargs = mock_cls.call_args.kwargs
        assert kwargs["cwd"] is not None
        assert "PYTHONPATH" in kwargs["env"]

    @pytest.mark.asyncio
    async def test_defaults_forward_scrub_env_and_redact(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_cls = _fake_process_task(monkeypatch)
        await tool(PythonParams(code="print('x')"))
        kwargs = mock_cls.call_args.kwargs
        assert kwargs["scrub_env"] is True
        assert kwargs["redact"] is True

    @pytest.mark.asyncio
    async def test_config_disables_scrub_and_redact(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tool._session.custom_config = {
            "config_json": {"python": {"scrub_env": False, "redact_secrets": False}}
        }
        mock_cls = _fake_process_task(monkeypatch)
        await tool(PythonParams(code="print('x')"))
        kwargs = mock_cls.call_args.kwargs
        assert kwargs["scrub_env"] is False
        assert kwargs["redact"] is False

    @pytest.mark.asyncio
    async def test_env_passthrough_disables_scrub_only(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tool._session.custom_config = {
            "config_json": {"python": {"env_passthrough": True}}
        }
        mock_cls = _fake_process_task(monkeypatch)
        await tool(PythonParams(code="print('x')"))
        kwargs = mock_cls.call_args.kwargs
        assert kwargs["scrub_env"] is False
        assert kwargs["redact"] is True

    @pytest.mark.asyncio
    async def test_undict_config_json_falls_back_to_defaults(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tool._session.custom_config = {"config_json": "not-a-dict"}
        mock_cls = _fake_process_task(monkeypatch)
        await tool(PythonParams(code="print('x')"))
        kwargs = mock_cls.call_args.kwargs
        assert kwargs["scrub_env"] is True
        assert kwargs["redact"] is True


class TestOriginalSavedSuffix:
    @pytest.mark.asyncio
    async def test_message_includes_original_path_after_dedup(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repeat_output = "ERROR\n" * 10
        _fake_process_task(monkeypatch, output=repeat_output)
        tool._session.custom_config = {"config_json": {"python": {"dedup_output": True}}}
        result = await tool(PythonParams(code="print('x')"))
        assert isinstance(result, ToolOk)
        assert "[original saved to .kimix_cache/tmp_" in result.message

    @pytest.mark.asyncio
    async def test_message_includes_original_path_after_truncate(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        long_output = "\n".join(f"line_{i}" for i in range(500))
        _fake_process_task(monkeypatch, output=long_output)
        result = await tool(PythonParams(code="print('x')", max_lines=10))
        assert isinstance(result, ToolOk)
        assert "[original saved to .kimix_cache/tmp_" in result.message

    @pytest.mark.asyncio
    async def test_message_no_suffix_when_filter_unchanged(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Dedup is always on, but output with no repeats is left unchanged,
        so no original temp file is created and no suffix is appended."""
        _fake_process_task(monkeypatch, output="plain output")
        result = await tool(PythonParams(code="print('x')"))
        assert isinstance(result, ToolOk)
        assert "[original saved to" not in result.message

    @pytest.mark.asyncio
    async def test_message_includes_original_path_after_summarize(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A >64KB output that survives the (always-on) token filter unchanged
        is still preserved before summarization replaces it with a summary."""
        import unittest.mock as um

        long_output = _long_output()
        assert len(long_output) > 65536
        _fake_process_task(monkeypatch, output=long_output)
        tool._session.custom_config = {
            "config_json": {"python": {"summarize_long_output": True}}
        }
        monkeypatch.setattr(
            "kimi_cli.tools.py._summarize_long_output_async",
            um.AsyncMock(return_value="[summary]"),
        )
        result = await tool(PythonParams(code="print('x')"))
        assert isinstance(result, ToolOk)
        assert "output_truncated: true" in result.output
        assert "[original saved to .kimix_cache/tmp_" in result.message
        saved = result.message.split("[original saved to ", 1)[1].rstrip("]")
        assert Path(saved).read_text(encoding="utf-8") == long_output


# ---------------------------------------------------------------------------
# WP2: fail-fast syntax pre-check (no subprocess spawn on broken source)
# ---------------------------------------------------------------------------
class TestSyntaxPrecheck:
    @pytest.mark.asyncio
    async def test_broken_inline_code_fails_without_spawn(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        constructed: list[tuple] = []

        def boom(*args: object, **kwargs: object) -> None:
            constructed.append((args, kwargs))
            raise AssertionError("ProcessTask must not be constructed for broken syntax")

        monkeypatch.setattr("kimi_cli.tools.py.ProcessTask", boom)
        result = await tool(PythonParams(code="def broken(:"))
        assert isinstance(result, ToolError)
        assert result.brief == "Syntax error"
        assert "Syntax error detected before execution" in result.message
        assert result.output == ""
        assert constructed == []

    @pytest.mark.asyncio
    async def test_null_bytes_fail_without_spawn(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        constructed: list[tuple] = []

        def boom(*args: object, **kwargs: object) -> None:
            constructed.append((args, kwargs))
            raise AssertionError("ProcessTask must not be constructed")

        monkeypatch.setattr("kimi_cli.tools.py.ProcessTask", boom)
        # A real NUL byte in the source is rejected by compile() (ValueError).
        result = await tool(PythonParams(code="print('a\x00')"))
        assert isinstance(result, ToolError)
        assert result.brief == "Syntax error"
        assert constructed == []

    @pytest.mark.asyncio
    async def test_broken_file_mode_fails_without_spawn(
        self, tool: python, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        py_file = tmp_path / "broken.py"
        py_file.write_text("def broken(:", encoding="utf-8")
        constructed: list[tuple] = []

        def boom(*args: object, **kwargs: object) -> None:
            constructed.append((args, kwargs))
            raise AssertionError("ProcessTask must not be constructed")

        monkeypatch.setattr("kimi_cli.tools.py.ProcessTask", boom)
        result = await tool(PythonParams(code=str(py_file)))
        assert isinstance(result, ToolError)
        assert result.brief == "Syntax error"
        assert constructed == []

    @pytest.mark.asyncio
    async def test_valid_code_unaffected(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_cls = _fake_process_task(monkeypatch, output="hello_ok")
        result = await tool(PythonParams(code="print('hello_ok')"))
        assert isinstance(result, ToolOk)
        assert "hello_ok" in str(result.output)
        mock_cls.assert_called_once()

    @pytest.mark.asyncio
    async def test_check_syntax_false_skips_precheck(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tool._session.custom_config = {
            "config_json": {"python": {"check_syntax": False}}
        }
        mock_cls = _fake_process_task(monkeypatch)
        result = await tool(PythonParams(code="def broken(:"))
        # Pre-check skipped: ProcessTask is constructed (the fake "runs" it
        # successfully instead of the subprocess failing at runtime).
        assert isinstance(result, ToolOk)
        mock_cls.assert_called_once()

    @pytest.mark.asyncio
    async def test_interactive_with_broken_code_fails_without_spawn(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        constructed: list[tuple] = []

        def boom(*args: object, **kwargs: object) -> None:
            constructed.append((args, kwargs))
            raise AssertionError("ProcessTask must not be constructed")

        monkeypatch.setattr("kimi_cli.tools.py.ProcessTask", boom)
        result = await tool(PythonParams(code="def broken(:", mode="interactive"))
        assert isinstance(result, ToolError)
        assert result.brief == "Syntax error"
        assert constructed == []

    @pytest.mark.asyncio
    async def test_pure_repl_no_initial_code_not_checked(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_cls = _fake_process_task(monkeypatch)
        result = await tool(PythonParams(code="", mode="interactive"))
        # Pure REPL: no source to compile, ProcessTask is constructed.
        assert isinstance(result, ToolOk)
        assert "Interactive Python started" in result.message
        mock_cls.assert_called_once()


# ---------------------------------------------------------------------------
# WP2: config gate `python.summarize_long_output` (default True)
# ---------------------------------------------------------------------------
class TestSummarizeGate:
    @pytest.mark.asyncio
    async def test_summarize_disabled_skips_summarizer(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple] = []

        async def fake_summarize(session, context: str, output: str) -> str:
            calls.append((session, context, output))
            return "SUMMARY"

        monkeypatch.setattr("kimi_cli.tools.py._summarize_long_output_async", fake_summarize)
        tool._session.custom_config = {
            "config_json": {"python": {"summarize_long_output": False}}
        }
        # ~176 KB of distinct lines: above the 64 KB summarization threshold and
        # not compressible by the dedup/micro-compress pipeline.
        long_output = _long_output()
        assert len(long_output) > 65536
        _fake_process_task(monkeypatch, output=long_output)
        result = await tool(PythonParams(code="print('x')"))
        assert isinstance(result, ToolOk)
        assert calls == []
        assert "output_truncated:" in str(result.output)

    @pytest.mark.asyncio
    async def test_summarize_disabled_by_default_skips_summarizer(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple] = []

        async def fake_summarize(session, context: str, output: str) -> str:
            calls.append((session, context, output))
            return "SUMMARY"

        monkeypatch.setattr("kimi_cli.tools.py._summarize_long_output_async", fake_summarize)
        long_output = _long_output()
        _fake_process_task(monkeypatch, output=long_output)
        result = await tool(PythonParams(code="print('x')"))
        assert isinstance(result, ToolOk)
        assert calls == []

    @pytest.mark.asyncio
    async def test_summarize_explicit_opt_in_calls_summarizer(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple] = []

        async def fake_summarize(session, context: str, output: str) -> str:
            calls.append((session, context, output))
            return "SUMMARY"

        monkeypatch.setattr("kimi_cli.tools.py._summarize_long_output_async", fake_summarize)
        tool._session.custom_config = {
            "config_json": {"python": {"summarize_long_output": True}}
        }
        long_output = _long_output()
        _fake_process_task(monkeypatch, output=long_output)
        result = await tool(PythonParams(code="print('x')"))
        assert isinstance(result, ToolOk)
        assert len(calls) == 1
        assert calls[0][1] == "print('x')"


class TestEnvScrubbing:
    """Env scrubbing must survive the full pipeline (regression for the
    full-snapshot merge bug: _build_env returned a complete os.environ copy
    which re-introduced every scrubbed variable after ProcessTask's base scrub)."""

    def test_build_env_scrub_drops_secret_keeps_safe(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        share = tmp_path / "share"
        (share / "bin").mkdir(parents=True)
        monkeypatch.setattr("kimi_cli.tools.py.get_share_dir", lambda: share)
        monkeypatch.setenv("PATH", "/usr/bin")
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIA1234567890ABCD")
        monkeypatch.setenv("VERIFY_SCRUB_TOKEN", "s3cr3t")
        monkeypatch.setenv("SAFE_HOME", "/home/u")
        env = python._build_env(sys.executable, scrub_env=True)
        assert env is not None
        assert "AWS_ACCESS_KEY_ID" not in env
        assert "VERIFY_SCRUB_TOKEN" not in env
        assert env["SAFE_HOME"] == "/home/u"
        assert "PATH" in env
        assert env["PATH"].split(os.pathsep)[0] == str(share / "bin")

    def test_build_env_no_scrub_keeps_secrets(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        share = tmp_path / "share"
        (share / "bin").mkdir(parents=True)
        monkeypatch.setattr("kimi_cli.tools.py.get_share_dir", lambda: share)
        monkeypatch.setenv("PATH", "/usr/bin")
        monkeypatch.setenv("VERIFY_SCRUB_TOKEN", "s3cr3t")
        env = python._build_env(sys.executable, scrub_env=False)
        assert env is not None
        assert env.get("VERIFY_SCRUB_TOKEN") == "s3cr3t"

    @pytest.mark.asyncio
    async def test_scrub_end_to_end_child_does_not_see_secret(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("VERIFY_SCRUB_TOKEN", "s3cr3t-value")
        result = await tool(
            PythonParams(
                code="import os; print(os.environ.get('VERIFY_SCRUB_TOKEN', '<scrubbed>'))",
                timeout=30,
            )
        )
        assert not isinstance(result, ToolError)
        assert "<scrubbed>" in str(result.output), f"secret leaked: {result.output!r}"
        assert "s3cr3t-value" not in str(result.output)


# ---------------------------------------------------------------------------
# Scripts are saved to the shared temp folder (not the session folder) and
# return messages show the short relative path.
# ---------------------------------------------------------------------------
class TestScriptTempFolder:
    def test_inline_code_written_to_temp_folder_not_session_dir(
        self, tool: python
    ) -> None:
        from kimi_cli.tools import common as common_mod

        script_path, is_file_mode = tool._resolve_script_source(
            PythonParams(code="x = 42")
        )
        p = Path(script_path)
        assert is_file_mode is False
        assert p.is_absolute()
        assert p.is_file()
        assert p.read_text(encoding="utf-8") == "x = 42"
        # Inside the shared temp folder, not the session dir.
        temp_root = common_mod._temp_folder.resolve()
        assert temp_root in p.resolve().parents
        assert not list(Path(tool._session.dir).glob("*.py"))

    def test_display_path_is_short_relative(self, tool: python) -> None:
        from kimi_cli.tools import common as common_mod

        script_path, _ = tool._resolve_script_source(PythonParams(code="x = 42"))
        display = common_mod._display_temp_path(script_path)
        temp_prefix = str(common_mod._temp_folder).replace("\\", "/")
        assert display.startswith(temp_prefix + "/")
        assert "sessions" not in display

    @pytest.mark.asyncio
    async def test_execute_message_uses_relative_temp_path(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _fake_process_task(monkeypatch, output="ok")
        result = await tool(PythonParams(code="print('ok')"))
        assert isinstance(result, ToolOk)
        assert str(result.message) == ""
        assert "sessions" not in str(result.output)
        assert not list(Path(tool._session.dir).glob("*.py"))


# ---------------------------------------------------------------------------
# Background (send) mode inherits the formatter so job_output gets the same
# original-saved / script-saved messages as the foreground completion path.
# ---------------------------------------------------------------------------
class TestBackgroundFormatter:
    @pytest.mark.asyncio
    async def test_formatter_attached_in_send_mode(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import functools

        mock_cls = _fake_process_task(monkeypatch)
        result = await tool(PythonParams(code="print('hello')", mode="send"))
        assert isinstance(result, ToolOk)
        inst = mock_cls.return_value
        assert inst.stream.format_output is not None
        assert isinstance(inst.stream.format_output, functools.partial)

    @pytest.mark.asyncio
    async def test_format_background_output_includes_original_saved(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import unittest.mock as um

        long_output = _long_output()
        tool._session.custom_config = {
            "config_json": {"python": {"summarize_long_output": True}}
        }
        monkeypatch.setattr(
            "kimi_cli.tools.py._summarize_long_output_async",
            um.AsyncMock(return_value="[summary]"),
        )
        params = PythonParams(code="print('x')")
        processed, message, original_path, _, _ = await tool._format_background_output(
            params, "Script", "script.py", sys.executable, long_output, True, 0, 1.0, None
        )
        assert original_path is not None
        assert processed == "[summary]"
        assert "[original saved to .kimix_cache/tmp_" in message
        assert "Script: `script.py`" in message


# ---------------------------------------------------------------------------
# output_truncated must be reported honestly when the token filter drops
# content (max_lines folding / dedup), not only on the 64KB summarize path.
# ---------------------------------------------------------------------------
class TestOutputTruncatedFlag:
    @pytest.mark.asyncio
    async def test_max_lines_folding_sets_output_truncated(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        long_output = "\n".join(f"line_{i}" for i in range(500))
        _fake_process_task(monkeypatch, output=long_output)
        result = await tool(PythonParams(code="print('x')", max_lines=10))
        assert isinstance(result, ToolOk)
        assert "output_truncated: true" in result.output
        assert "lines omitted" in result.output

    @pytest.mark.asyncio
    async def test_dedup_sets_output_truncated(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repeated = "ERROR: timeout\n" * 10
        _fake_process_task(monkeypatch, output=repeated)
        tool._session.custom_config = {"config_json": {"python": {"dedup_output": True}}}
        result = await tool(PythonParams(code="print('x')"))
        assert isinstance(result, ToolOk)
        assert "output_truncated: true" in result.output

    @pytest.mark.asyncio
    async def test_output_not_truncated_when_filter_unchanged(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _fake_process_task(monkeypatch, output="plain output")
        result = await tool(PythonParams(code="print('x')"))
        assert isinstance(result, ToolOk)
        assert "output_truncated" not in result.output


# ---------------------------------------------------------------------------
# Background mode (`mode="send"`) must return immediately with a task_id, not
# block until the script finishes.  The legacy `run_in_background=True` boolean
# is only an accepted input shape (normalized to mode="send"); it is no longer
# part of the advertised schema.
# ---------------------------------------------------------------------------
class TestBackgroundMode:
    def test_params_no_longer_expose_run_in_background(self) -> None:
        props = PythonParams.model_json_schema()["properties"]
        assert "run_in_background" not in props
        assert "run_in_background" not in PythonParams.model_fields
        # Legacy input still normalizes to the canonical `mode`.
        legacy = PythonParams.model_validate({"code": "print(1)", "run_in_background": True})
        assert legacy.mode == "send"
        assert not hasattr(legacy, "run_in_background")

    @pytest.mark.asyncio
    async def test_send_mode_returns_task_id_without_waiting(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_cls = _fake_process_task(monkeypatch)
        result = await tool(PythonParams(code="print('hello')", mode="send"))
        assert isinstance(result, ToolOk)
        assert "fake-task-id" in result.output
        assert "Running in background" in result.output
        # Non-blocking: the foreground wait must never run.
        inst = mock_cls.return_value
        inst.wait_with_monitor.assert_not_awaited()
        inst.thread_is_alive.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_legacy_run_in_background_wins_over_explicit_execute_mode(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_cls = _fake_process_task(monkeypatch)
        params = PythonParams.model_validate(
            {"code": "print('hello')", "mode": "execute", "run_in_background": True}
        )
        assert params.mode == "send"
        result = await tool(params)
        assert isinstance(result, ToolOk)
        assert "fake-task-id" in result.output
        mock_cls.return_value.wait_with_monitor.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_send_mode_real_process_returns_promptly_and_pollable(
        self, tool: python
    ) -> None:
        """End-to-end: a script that sleeps longer than the call itself must
        not block the tool call; the result is retrievable via job_output."""
        import re
        import time

        from kimi_cli.tools.background import TaskOutput, TaskOutputParams

        started_at = time.monotonic()
        result = await tool(
            PythonParams(
                code="import time; time.sleep(2.0); print('bg-marker-123')",
                mode="send",
            )
        )
        elapsed = time.monotonic() - started_at
        assert isinstance(result, ToolOk)
        # The call returns immediately — far less than the 2s script runtime.
        assert elapsed < 1.5, f"mode='send' blocked for {elapsed:.2f}s"
        match = re.search(r"task_id: `([^`]+)`", result.output)
        assert match is not None, f"no task_id in: {result.output}"
        task_id = match.group(1)

        to = TaskOutput(session=tool._session)
        done = await to(TaskOutputParams(job_id=task_id, wait=True, timeout=30))
        assert not done.is_error
        assert "bg-marker-123" in done.output


# ---------------------------------------------------------------------------
class TestSendWaitForPattern:
    @pytest.mark.asyncio
    async def test_send_with_pattern_blocks_until_match(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import unittest.mock as um

        mock_cls = _fake_process_task(monkeypatch)
        inst = mock_cls.return_value
        inst.thread_is_alive.return_value = True  # still running after match
        inst.stream.wait_for_output = um.AsyncMock(
            return_value=("ready output\n", True, 0.25)
        )

        result = await tool(
            PythonParams(
                code="print('ready')",
                mode="send",
                wait_for_pattern="ready",
                timeout=30,
            )
        )

        assert isinstance(result, ToolOk)
        inst.stream.wait_for_output.assert_awaited_once()
        _, kwargs = inst.stream.wait_for_output.call_args
        assert kwargs["timeout"] == 30
        # inactivity timeout is capped by params.timeout
        assert kwargs["inactivity_timeout"] <= 30
        assert "ready output" in result.output
        assert "wait_matched: true" in result.output
        assert "status: running" in result.output
        assert "fake-task-id" in result.output

    @pytest.mark.asyncio
    async def test_send_with_pattern_and_completed_task(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import unittest.mock as um

        mock_cls = _fake_process_task(monkeypatch)
        inst = mock_cls.return_value
        inst.thread_is_alive.return_value = False  # task settled
        inst.stream.process_elapsed = 0.5
        inst.stream.wait_for_output = um.AsyncMock(
            return_value=("done output\n", False, 0.4)
        )

        result = await tool(
            PythonParams(
                code="print('x')",
                mode="send",
                wait_for_pattern="never-appears",
                timeout=30,
            )
        )

        assert isinstance(result, ToolOk)
        inst.stream.wait_for_output.assert_awaited_once()
        assert "done output" in result.output
        assert "wait_matched: false" in result.output
        assert "status: completed" in result.output

    @pytest.mark.asyncio
    async def test_send_without_pattern_returns_immediately(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_cls = _fake_process_task(monkeypatch)
        result = await tool(PythonParams(code="print('hello')", mode="send"))
        assert isinstance(result, ToolOk)
        assert "fake-task-id" in result.output
        assert "Running in background" in result.output
        mock_cls.return_value.stream.wait_for_output.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_send_invalid_pattern_errors_before_spawn(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_cls = _fake_process_task(monkeypatch)
        result = await tool(
            PythonParams(code="print('x')", mode="send", wait_for_pattern="[")
        )
        assert isinstance(result, ToolError)
        assert "Invalid wait_for_pattern" in result.message
        # The process was never started.
        mock_cls.assert_not_called()

    @pytest.mark.asyncio
    async def test_execute_invalid_pattern_errors_before_spawn(
        self, tool: python, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_cls = _fake_process_task(monkeypatch)
        result = await tool(
            PythonParams(code="print('x')", wait_for_pattern="[")
        )
        assert isinstance(result, ToolError)
        assert "Invalid wait_for_pattern" in result.message
        mock_cls.assert_not_called()
