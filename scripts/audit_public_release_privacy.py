#!/usr/bin/env python3
"""Privacy, participant-identifier, local-path, and credential scanner for public release.

Verifies that the repository contains:
  1. Zero restricted participant or posterior files (.nc, .parquet, .dta, .xlsx, .omv, .gz, .pkl).
  2. Zero local user filesystem paths or usernames.
  3. Zero API keys, personal access tokens, or secret credentials.
  4. Zero non-anonymized school section classroom codes in shareable outputs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_EXTENSIONS: frozenset[str] = frozenset(
    {".nc", ".parquet", ".dta", ".xlsx", ".omv", ".gz", ".pkl", ".secret", ".key", ".env"}
)

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("API Secret Key", re.compile(r"sk-[A-Za-z0-9]{20,}")),
    ("GitHub Personal Access Token", re.compile(r"ghp_[A-Za-z0-9]{20,}")),
    ("Google Cloud API Key", re.compile(r"AIza[0-9A-Za-z\-_]{30,}")),
    ("Local Workstation Path (backslash)", re.compile(r"[Cc]:\\[Uu]sers\\[A-Za-z0-9_]+")),
    ("Local Workstation Path (slash)", re.compile(r"[Cc]:/[Uu]sers/[A-Za-z0-9_]+")),
    ("POSIX Home Path Leak", re.compile(r"/(?:Users|home)/[A-Za-z0-9_]+/OneDrive")),
)

RAW_SECTION_CODES_RE: re.Pattern[str] = re.compile(
    r"\b(?:11Ü|10İ|9İ|10V|11G|9F|9L|9M|10D|10S|11I)\b"
)


def scan_repository(repo_root: Path = ROOT) -> tuple[list[str], int]:
    """Scan all tracked files under ``repo_root`` and return ``(violations, scanned_count)``."""
    violations: list[str] = []
    scanned_count = 0

    for path in sorted(repo_root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(repo_root).as_posix()
        if any(
            part in {".git", ".pytest_cache", "__pycache__", ".venv", "venv"}
            or part.endswith(".egg-info")
            for part in path.parts
        ):
            continue

        scanned_count += 1
        if path.suffix.lower() in FORBIDDEN_EXTENSIONS:
            violations.append(f"Forbidden file extension `{path.suffix}` at `{rel}`")
            continue

        if path.suffix.lower() in {".pdf", ".png"}:
            continue

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        for label, pat in SECRET_PATTERNS:
            if pat.search(text):
                violations.append(f"{label} matched in `{rel}`")

        if rel != "scripts/audit_public_release_privacy.py":
            if RAW_SECTION_CODES_RE.search(text):
                violations.append(f"Non-anonymized classroom section code matched in `{rel}`")

    return violations, scanned_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Run repository privacy and secrets audit.")
    parser.add_argument("--repo-root", type=Path, default=ROOT, help="Repository root to scan.")
    args = parser.parse_args()

    violations, n_files = scan_repository(args.repo_root)
    status = "PASS" if not violations else "FAIL"
    print(f"Privacy & Licensing Guard [{status}]: scanned {n_files} files, {len(violations)} violations.")
    if violations:
        for item in violations:
            print(f"  VIOLATION: {item}")
        sys.exit(1)


if __name__ == "__main__":
    main()
