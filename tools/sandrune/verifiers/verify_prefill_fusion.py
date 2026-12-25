#!/usr/bin/env python3
"""Compatibility wrapper delegating prefill-fusion contract verification to verify_invariants.py."""

from __future__ import annotations

import sys
from pathlib import Path

_DIR = Path(__file__).resolve().parent
if str(_DIR) not in sys.path:
    sys.path.insert(0, str(_DIR))

import verify_invariants  # noqa: E402


def main() -> int:
    return verify_invariants.main(["--group", "prefill_fusion"])


if __name__ == "__main__":
    raise SystemExit(main())
