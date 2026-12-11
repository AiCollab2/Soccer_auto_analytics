"""JSON exporter for detected soccer event candidates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from soccer_analytics.events.base import SoccerEvent
from soccer_analytics.preprocessing.video_loader import VideoMetadata


def export_events_json(
    output_path: str | Path,
    match_id: str,
    events: List[SoccerEvent],
    video_meta: Optional[VideoMetadata] = None,
    notes: Optional[List[str]] = None,
) -> Path:
    """Write structured soccer events to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "match_id": match_id,
        "events": [e.to_dict() for e in events],
    }
    if video_meta is not None:
        payload["video_metadata"] = {
            "source_file": video_meta.path.name,
            "resolution": [video_meta.width, video_meta.height],
            "native_fps": round(video_meta.native_fps, 3),
            "sample_fps": round(video_meta.sample_fps, 3),
            "duration_sec": round(video_meta.duration_sec, 3),
        }
    if notes:
        payload["notes"] = notes

    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return path
