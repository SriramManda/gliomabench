"""Verify GitDiagram Mermaid click links always resolve to real repo files."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_gitdiagram_links_are_valid():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_diagram.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Diagram check failed: {proc.stderr or proc.stdout}"
