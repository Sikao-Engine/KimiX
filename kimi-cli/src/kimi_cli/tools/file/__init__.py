from enum import StrEnum


class FileOpsWindow:
    """File operations window."""

    pass


class FileActions(StrEnum):
    READ = "read file"
    EDIT = "edit file"
    EDIT_OUTSIDE = "edit file outside working directory"


lazy from .apply_patch import ApplyPatch  # noqa: E402
lazy from .edit import EditFile  # noqa: E402
lazy from .glob import Glob  # noqa: E402
lazy from .grep_local import Grep  # noqa: E402
lazy from .hash_line import HashEdit, HashLine, HashRead  # noqa: E402
lazy from .read import ReadFile  # noqa: E402
lazy from .read_media import ReadMediaFile  # noqa: E402
lazy from .write import WriteFile  # noqa: E402

_TOOL_CLASS_BY_NAME: dict[str, str] = {
    "read": "ReadFile",
    "read_image": "ReadMediaFile",
    "glob": "Glob",
    "grep": "Grep",
    "write": "WriteFile",
    "edit": "EditFile",
    "apply_patch": "ApplyPatch",
    "hash_line": "HashLine",
    "hash_read": "HashRead",
    "hash_edit": "HashEdit",
}

__all__ = (
    "ReadFile",
    "ReadMediaFile",
    "Glob",
    "Grep",
    "WriteFile",
    "EditFile",
    "ApplyPatch",
    "HashLine",
    "HashRead",
    "HashEdit",
)

# Migrated from the former ``kimi-cli/src/kimi_cli/tools/file`` package (now merged here):
#
# The unused `Mkdir` / `Rm` demo classes that used to live in that package were
# removed in the built-in tools review (FP-03): they were reachable from no
# agent manifest, had no tests, no native-shim mirror and no documentation, so
# registering them would have granted the model a file-deletion capability for
# no demonstrated need. See reviews/tools/93-orphans-and-removal.md.
#
# This package now also hosts the shell/exec tools migrated from ``kimix``:
# ``bash/`` (Bash, Powershell), ``run.py`` (Run) and ``find_str.py`` (FindStr).
