#!/usr/bin/env python3
"""Export CI fixture — delegates to build_ci_fixture.main()."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def main() -> int:
    path = Path(__file__).resolve().parent / "build_ci_fixture.py"
    spec = importlib.util.spec_from_file_location("build_ci_fixture", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return int(module.main())


if __name__ == "__main__":
    raise SystemExit(main())
