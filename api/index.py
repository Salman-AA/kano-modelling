"""Vercel Python serverless entrypoint for Kano Global Modelling (FastAPI)."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure `backend/` is importable so `app.main` resolves all relative imports cleanly.
_BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.main import app  # noqa: E402, F401
