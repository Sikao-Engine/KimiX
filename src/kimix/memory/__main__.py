"""Module entry point delegating to cli.main()."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
