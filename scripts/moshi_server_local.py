#!/usr/bin/env python3
"""Thin wrapper around the official moshi.server CLI."""

from __future__ import annotations

import runpy
import sys


def main() -> None:
    try:
        import moshi.server  # noqa: F401
    except ImportError as exc:
        print("ERROR: pip install moshi sphn", file=sys.stderr)
        raise SystemExit(1) from exc
    sys.argv[0] = "moshi.server"
    runpy.run_module("moshi.server", run_name="__main__")


if __name__ == "__main__":
    main()
