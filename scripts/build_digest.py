"""Build LLM-ready codebase digests using GitIngest's Python API.

Produces curated artifacts under docs/digest/:
  - summary.txt     : file count, estimated token count, repository metadata
  - tree.txt        : clean directory tree (respecting .gitignore)
  - core_digest.txt : focused digest of src/, configs/, and tests/
  - full_digest.txt : complete repository digest (gitignored to stay lean)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from gitingest import ingest

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "digest"

EXCLUDE_PATTERNS = {
    ".venv/*",
    "venv/*",
    ".git/*",
    "__pycache__/*",
    "*.pyc",
    "*.png",
    "*.egg-info/*",
    "docs/digest/*",
    "reports/figures/*",
    "reports/biomarkers/*_univariate_fdr.csv",
    "data/raw/*",
    "data/processed/*",
    ".pytest_cache/*",
    ".ruff_cache/*",
}


def run_digest(source: str, include_full: bool = True) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    summary, tree, content = ingest(
        source=source,
        exclude_patterns=EXCLUDE_PATTERNS,
    )
    (OUT_DIR / "summary.txt").write_text(summary.strip() + "\n", encoding="utf-8")
    (OUT_DIR / "tree.txt").write_text(tree.strip() + "\n", encoding="utf-8")

    if include_full:
        full_text = f"{summary}\n\n{tree}\n\n{content}\n"
        (OUT_DIR / "full_digest.txt").write_text(full_text, encoding="utf-8")

    # Focused core digest: source code + configs + tests only (ideal for LLM review).
    core_summary, core_tree, core_content = ingest(
        source=source,
        include_patterns={"src/*", "configs/*", "tests/*", "pyproject.toml", "Makefile"},
        exclude_patterns={"__pycache__/*", "*.pyc", "*.egg-info/*"},
    )
    core_text = f"{core_summary}\n\n{core_tree}\n\n{core_content}\n"
    (OUT_DIR / "core_digest.txt").write_text(core_text, encoding="utf-8")

    print("=== GitIngest Summary ===")
    print(summary.strip())
    print("\n=== Core Digest Summary ===")
    print(core_summary.strip())
    print(f"\nSaved digests to {OUT_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate GitIngest digests for gliomabench.")
    parser.add_argument(
        "--source",
        default=str(ROOT),
        help="Local repository path or GitHub URL to ingest.",
    )
    parser.add_argument("--no-full", action="store_true", help="Skip full_digest.txt")
    args = parser.parse_args()
    run_digest(source=args.source, include_full=not args.no_full)


if __name__ == "__main__":
    main()
