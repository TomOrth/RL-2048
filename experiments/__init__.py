"""Reproducible 2048 training and evaluation tools."""

import sys
from pathlib import Path

# Standalone experiment environments run from the repository root. Import
# the same app package that Uvicorn loads with --app-dir backend.
ROOT = Path(__file__).resolve().parents[1]
_backend = str(ROOT / "backend")
if _backend not in sys.path:
    sys.path.insert(0, _backend)
