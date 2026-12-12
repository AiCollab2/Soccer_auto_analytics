"""Streaming CSV writer for per-frame player, ball, and possession tracking."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import IO, List, Optional

from soccer_analytics.game_state.possession import PossessionFrame
from soccer_analytics.tracking.ball_tracker import TrackedBallState
from soccer_analytics.tracking.player_tracker import TrackedPlayer

CSV_COLUMNS = [
    "frame_id",
    "timestamp",
    "track_id",
    "jersey_number",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "center_x",
    "center_y",
    "footpoint_x",
    "footpoint_y",
    "team_id",
    "confidence",
    "speed_kmh",
    "ball_x",
    "ball_y",
    "ball_status",
    "possession_state",
    "possessor_id",
]


class StreamingTrackingCSVWriter:
    """Incrementally writes tracking records to disk without holding rows in RAM."""

    def __init__(self, output_path: str | Path) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh: Optional[IO[str]] = self.output_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._fh)
        self._writer.writerow(CSV_COLUMNS)
        self.rows_written: int = 0

    def __enter__(self) -> StreamingTrackingCSVWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.flush()
            self._fh.close()
            self._fh = None

    def write_frame(
        self,
        frame_id: int,
        timestamp: float,
        players: List[TrackedPlayer],
        ball: TrackedBallState,
        possession: PossessionFrame,
    ) -> None:
        if self._fh is None:
            raise RuntimeError("CSV writer is already closed")

        bx = f"{ball.center[0]:.2f}" if ball.center is not None else ""
        by = f"{ball.center[1]:.2f}" if ball.center is not None else ""
        poss_id = "" if possession.possessor_id is None else str(possession.possessor_id)
        ts_str = f"{timestamp:.3f}"

        if not players:
            self._writer.writerow(
                [
                    frame_id,
                    ts_str,
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    bx,
                    by,
                    ball.status,
                    possession.state.value,
                    poss_id,
                ]
            )
            self.rows_written += 1
            return

        for p in players:
            self._writer.writerow(
                [
                    frame_id,
                    ts_str,
                    p.track_id,
                    p.jersey_number or "",
                    f"{p.bbox_xyxy[0]:.2f}",
                    f"{p.bbox_xyxy[1]:.2f}",
                    f"{p.bbox_xyxy[2]:.2f}",
                    f"{p.bbox_xyxy[3]:.2f}",
                    f"{p.center[0]:.2f}",
                    f"{p.center[1]:.2f}",
                    f"{p.footpoint[0]:.2f}",
                    f"{p.footpoint[1]:.2f}",
                    p.team_id,
                    f"{p.confidence:.3f}",
                    f"{p.speed_kmh:.1f}",
                    bx,
                    by,
                    ball.status,
                    possession.state.value,
                    poss_id,
                ]
            )
            self.rows_written += 1
