"""Regression tests for the PEP 810 lazy-export / submodule shadowing bug.

Background: ``kimix/utils/__init__.py`` used to re-export the ``prompt``
*function* lazily from a submodule that was itself named ``prompt``
(``kimix/utils/prompt.py``).  Under PEP 810 the package attribute starts as a
lazy binding; importing the submodule directly (``import kimix.utils.prompt``,
or ``from .prompt import ...`` inside a sibling such as ``fix_error.py``)
makes the import system run ``setattr(kimix.utils, "prompt", <module>)``,
silently replacing the lazy binding.  Every later ``from kimix.utils import
prompt`` then returned the *module*, and the CLI crashed with
``TypeError: 'module' object is not callable`` on the first prompt.

The fix renamed the colliding submodules (``prompt.py`` -> ``prompting.py``,
``fix_error.py`` -> ``auto_fix.py``) so no lazy package-level export shares a
name with a submodule.  These tests pin both the runtime behavior and the
static invariant that prevents the whole bug class from coming back.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOTS = (REPO_ROOT / "src", REPO_ROOT / "kimi-cli" / "src")
_SKIP_PARTS = {".venv", ".kimix_cache", "node_modules", "__pycache__", "build", "dist"}


def _run_snippet(code: str) -> subprocess.CompletedProcess[str]:
    """Run *code* in a fresh interpreter; return the completed process."""
    env = os.environ.copy()
    env["KIMIX_NATIVE"] = "0"  # deterministic output, no native probe line
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


def _assert_ok(result: subprocess.CompletedProcess[str]) -> None:
    assert result.returncode == 0, (
        f"snippet failed with {result.returncode}\n"
        f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    )


def _iter_package_inits():
    for root in SOURCE_ROOTS:
        if not root.exists():
            continue
        for init in root.rglob("__init__.py"):
            if _SKIP_PARTS & set(init.parts):
                continue
            yield init


def test_no_lazy_package_export_shadows_a_submodule() -> None:
    """Static invariant: no ``lazy from ... import X`` in any ``__init__.py``
    may bind a name that is also a submodule of the same package.

    Such a binding is a landmine: the first direct import of the submodule
    replaces the package attribute with the module object, and every
    ``from package import X`` afterwards returns the module instead of the
    re-exported object.
    """
    collisions: list[str] = []
    scanned = 0
    for init in _iter_package_inits():
        pkg_dir = init.parent
        submodules = {
            p.stem for p in pkg_dir.glob("*.py") if p.stem != "__init__"
        } | {
            p.name
            for p in pkg_dir.iterdir()
            if p.is_dir() and (p / "__init__.py").exists()
        }
        if not submodules:
            continue
        scanned += 1
        tree = ast.parse(init.read_text(encoding="utf-8"), filename=str(init))
        for node in ast.walk(tree):
            if not getattr(node, "is_lazy", 0):
                continue
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    bound = alias.asname or alias.name
                    if bound != "*" and bound in submodules:
                        collisions.append(
                            f"{init.relative_to(REPO_ROOT)}:{node.lineno}: "
                            f"lazy from-import binds '{bound}' which is also a submodule"
                        )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    bound = alias.asname or alias.name.split(".")[0]
                    if bound in submodules:
                        collisions.append(
                            f"{init.relative_to(REPO_ROOT)}:{node.lineno}: "
                            f"lazy import binds '{bound}' which is also a submodule"
                        )
    assert scanned > 0, "audit did not scan any package; path setup is broken"
    assert not collisions, (
        "lazy package exports shadowing submodules (import-order time bombs):\n"
        + "\n".join(collisions)
    )


def test_direct_submodule_import_keeps_reexports_callable() -> None:
    """The original crash chain must stay fixed.

    Importing the prompt/auto-fix submodules directly (what ``fix_error.py``
    and the server managers do) must not turn ``from kimix.utils import
    prompt`` / ``fix_error`` into module objects.
    """
    code = (
        "import kimix.utils\n"
        # Direct submodule imports: before the rename these clobbered the
        # lazy 'prompt' / 'fix_error' bindings on the package.
        "import kimix.utils.prompting\n"
        "import kimix.utils.auto_fix\n"
        "from kimix.utils import (\n"
        "    prompt, prompt_async, prompt_plan, fix_error,\n"
        "    async_prompt, async_fix_error,\n"
        ")\n"
        "for fn in (prompt, prompt_async, prompt_plan, fix_error, async_prompt, async_fix_error):\n"
        "    assert callable(fn), 'not callable: %r' % (fn,)\n"
        # The CLI path from the original traceback: core.py's lazy binding.
        "from kimix.cli_impl import core\n"
        "assert callable(core.prompt), type(core.prompt)\n"
        "assert core.prompt is prompt\n"
        "import kimix\n"
        "assert kimix.prompt is prompt\n"
        "print('SHADOW_OK')\n"
    )
    result = _run_snippet(code)
    _assert_ok(result)
    assert "SHADOW_OK" in result.stdout


def test_colliding_submodules_stay_renamed() -> None:
    """Pin the rename: the old colliding module paths must not reappear."""
    code = (
        "import importlib.util\n"
        "assert importlib.util.find_spec('kimix.utils.prompting') is not None\n"
        "assert importlib.util.find_spec('kimix.utils.auto_fix') is not None\n"
        "assert importlib.util.find_spec('kimix.utils.prompt') is None, (\n"
        "    'kimix.utils.prompt submodule is back; it shadows the prompt function'\n"
        ")\n"
        "assert importlib.util.find_spec('kimix.utils.fix_error') is None, (\n"
        "    'kimix.utils.fix_error submodule is back; it shadows the fix_error function'\n"
        ")\n"
        "print('RENAME_OK')\n"
    )
    result = _run_snippet(code)
    _assert_ok(result)
    assert "RENAME_OK" in result.stdout
