"""Dodaje ``src/`` do ścieżki, żeby skrypty działały także bez ``pip install -e .`` (np. na Jetsonie)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_src = str(REPO_ROOT / "src")
if _src not in sys.path:
    sys.path.insert(0, _src)
