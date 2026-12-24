"""Single dispatch bridge between src.kimix.memory and kimix_native.memory.

Callers in src.kimix.memory never import runtime_py directly. This module locates
the repository's bundled ``bin/kimix_native`` shim (or the installed shim) and
exposes its kernel/service entry points plus the canonical error classes.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any


def _candidate_bin_dirs() -> list[Path]:
    dirs: list[Path] = []
    env = os.environ.get("KIMIX_NATIVE_PATH")
    if env:
        dirs.append(Path(env))
    # src/kimix/memory/native_bridge.py -> parents[3] is repo root in a checkout.
    here = Path(__file__).resolve()
    if len(here.parents) > 3:
        dirs.append(here.parents[3] / "bin")
    dirs.append(Path.cwd() / "bin")
    return dirs


_shim_cache: Any | None = None
_compat_cache: Any | None = None


def memory_shim() -> Any:
    """Return the kimix_native.memory shim module (cached after first resolution)."""
    global _shim_cache
    if _shim_cache is not None:
        return _shim_cache
    import importlib

    for bin_dir in _candidate_bin_dirs():
        if (bin_dir / "kimix_native" / "memory.py").is_file():
            bin_str = str(bin_dir)
            if bin_str in sys.path:
                sys.path.remove(bin_str)
            sys.path.insert(0, bin_str)
            existing = sys.modules.get("kimix_native")
            existing_file = str(getattr(existing, "__file__", "") or "") if existing else ""
            if existing is not None and not existing_file.startswith(bin_str + os.sep):
                for name in list(sys.modules):
                    if name == "kimix_native" or name.startswith("kimix_native."):
                        del sys.modules[name]
            mod = importlib.import_module("kimix_native.memory")
            _shim_cache = mod
            return mod
    # Fallback: use kimi_cli.native_loader's search logic or ambient kimix_native.
    try:
        from kimi_cli.native_loader import get_compat

        mod = get_compat("memory")
        if mod is not None:
            _shim_cache = mod
            return mod
    except Exception:
        pass
    mod = importlib.import_module("kimix_native.memory")
    _shim_cache = mod
    return mod


def memory_compat() -> Any:
    """Return the pure-Python kernel reference module (_memory_compat)."""
    global _compat_cache
    if _compat_cache is not None:
        return _compat_cache
    shim = memory_shim()
    compat = getattr(shim, "_py", None)
    if compat is not None:
        _compat_cache = compat
        return compat
    import importlib

    compat = importlib.import_module("kimix_native._memory_compat")
    _compat_cache = compat
    return compat


def reset_shim_cache_for_tests() -> None:
    global _shim_cache, _compat_cache
    _shim_cache = None
    _compat_cache = None
