"""Shared helpers for validation tests and benchmarks."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPECS_DIR = Path(os.environ.get("L2D_SPECS_DIR", str(ROOT / "data" / "specs")))


def load_spec(tid_or_path: str) -> dict:
    """Load a problem spec JSON by topology ID (from data/specs/<tid>.json) or explicit file path."""
    p = Path(tid_or_path)
    if not p.is_file():
        p = SPECS_DIR / f"{tid_or_path}.json"
    with p.open() as f:
        return json.load(f)
