#!/usr/bin/env python3
"""Verify SHA-256 checksums of locally staged upstream datasets without redistributing raw data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets import verify_upstream_sha256_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify SHA-256 checksums of upstream datasets.")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "raw")
    args = parser.parse_args()

    report = verify_upstream_sha256_manifest(args.data_root)
    print(json.dumps(report, indent=2))
    if report["mismatched"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
