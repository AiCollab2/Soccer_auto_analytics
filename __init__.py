"""Automated Soccer Player Tracking and Event Detection System."""

from __future__ import annotations

import os
from pathlib import Path

_PACKAGE_ROOT = Path(__file__).resolve().parent
_DEFAULT_ULTRALYTICS_ROOT = _PACKAGE_ROOT / ".ultralytics"
(_DEFAULT_ULTRALYTICS_ROOT / "Ultralytics").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_DEFAULT_ULTRALYTICS_ROOT))
