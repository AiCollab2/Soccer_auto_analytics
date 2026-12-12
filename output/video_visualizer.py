"""Incremental annotated MP4 video writer without full-video RAM buffering."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

from soccer_analytics.events.base import SoccerEvent
from soccer_analytics.game_state.ball_state import GameBallState
from soccer_analytics.game_state.possession import PossessionFrame, PossessionState
from soccer_analytics.tracking.ball_tracker import TrackedBallState
from soccer_analytics.tracking.player_tracker import TrackedPlayer

_TEAM_COLORS = {
    "TEAM_A": (235, 165, 45),   # Blue-amber accent in BGR
    "TEAM_B": (60, 220, 250),   # Gold-yellow in BGR
    "UNKNOWN": (180, 180, 180),
}


class AnnotatedVideoWriter:
    """Renders tracking, possession, and event overlays incrementally to MP4."""

    def __init__(
        self,
        output_path: Optional[str | Path]  = None,
        fps: float = 10.0,
        frame_size: Tuple[int, int] = (1280, 720),
        event_banner_sec: float = 2.5,
    ) -> None:
        self.output_path = Path(output_path) if output_path is not None else None
        self.fps = max(1.0, float(fps))
        self.frame_size = frame_size
        self.event_banner_sec = event_banner_sec
        self._recent_events: Deque[SoccerEvent] = deque(maxlen=6)
        
        self._writer: Optional[cv2.VideoWriter] = None
        if self.output_path is not None:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(
                str(self.output_path), fourcc, self.fps, self.frame_size
            )
            if not self._writer.isOpened():
                raise RuntimeError(f"Failed to open VideoWriter at {self.output_path}")

    def __enter__(self) -> AnnotatedVideoWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def write_frame(
        self,
        frame_bgr: np.ndarray,
        players: List[TrackedPlayer],
        tracked_ball: TrackedBallState,
        ball_state: GameBallState,
        possession: PossessionFrame,
        new_events: List[SoccerEvent],
        team_possession_pct: Tuple[float, float] = (50.0, 50.0),
    ) -> np.ndarray:
        for evt in new_events:
            self._recent_events.append(evt)

        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]

        # 1. Draw player boxes, IDs, footpoints, and possessor highlight
        for p in players:
            x1, y1, x2, y2 = [int(round(v)) for v in p.bbox_xyxy]
            color = _TEAM_COLORS.get(p.team_id, _TEAM_COLORS["UNKNOWN"])
            is_possessor = (
                possession.state == PossessionState.PLAYER_CONTROLLED
                and possession.possessor_id == p.track_id
            )
            thickness = 3 if is_possessor else 2
            if is_possessor:
                color = (40, 255, 110)

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
            fx, fy = int(round(p.footpoint[0])), int(round(p.footpoint[1]))
            if is_possessor:
                cv2.ellipse(canvas, (fx, fy), (18, 7), 0, 0, 360, (40, 255, 110), 2)

            label = f"ID {p.track_id}"
            if p.jersey_number:
                label += f" #{p.jersey_number}"
            if p.team_id != "UNKNOWN":
                label += f" [{p.team_id[-1]}]"
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1
            )
            lx = max(0, min(w - tw - 6, x1))
            ly = max(th + 6, y1 - 4)
            cv2.rectangle(
                canvas,
                (lx - 2, ly - th - 4),
                (lx + tw + 4, ly + baseline),
                (20, 24, 28),
                -1,
            )
            cv2.putText(
                canvas,
                label,
                (lx, ly - 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                color,
                1,
                cv2.LINE_AA,
            )
            if p.speed_kmh >= 2.0:
                sp_txt = f"{p.speed_kmh:.1f} km/h"
                cv2.putText(
                    canvas,
                    sp_txt,
                    (max(0, x1), min(h - 6, y2 + 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (235, 245, 255),
                    1,
                    cv2.LINE_AA,
                )

        # 2. Draw reliable ball trajectory polyline
        if len(tracked_ball.trajectory) >= 2:
            pts = [
                (int(round(px)), int(round(py)))
                for (_, px, py) in tracked_ball.trajectory[-15:]
            ]
            for idx in range(1, len(pts)):
                cv2.line(canvas, pts[idx - 1], pts[idx], (0, 200, 255), 2, cv2.LINE_AA)

        # 3. Draw ball bounding box when visible
        if tracked_ball.status == "VISIBLE" and tracked_ball.bbox_xyxy is not None:
            bx1, by1, bx2, by2 = [int(round(v)) for v in tracked_ball.bbox_xyxy]
            cv2.rectangle(canvas, (bx1 - 4, by1 - 4), (bx2 + 4, by2 + 4), (0, 140, 255), 2)
            if tracked_ball.center is not None:
                bc = (int(round(tracked_ball.center[0])), int(round(tracked_ball.center[1])))
                cv2.circle(canvas, bc, 5, (0, 255, 255), -1)
            cv2.putText(
                canvas,
                f"BALL {tracked_ball.confidence:.2f}",
                (bx1, max(16, by1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 230, 255),
                1,
                cv2.LINE_AA,
            )

        # 4. Top status HUD (timestamp, ball status, possession state)
        cv2.rectangle(canvas, (10, 10), (min(w - 10, 620), 78), (20, 24, 28), -1)
        poss_text = possession.state.value
        if possession.possessor_id is not None:
            poss_text += f" | Player ID {possession.possessor_id} ({possession.team_id})"
        hud_1 = f"t={ball_state.timestamp:6.2f}s | Frame {ball_state.frame_id} | Ball: {tracked_ball.status}"
        hud_2 = f"Possession: {poss_text}"
        cv2.putText(canvas, hud_1, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, hud_2, (20, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (90, 255, 140), 1, cv2.LINE_AA)

        # 5. Active event labels & timestamps
        active_events = [
            e
            for e in self._recent_events
            if (ball_state.timestamp - e.timestamp) <= self.event_banner_sec
        ]
        if active_events:
            y_cursor = 98
            for evt in active_events[-4:]:
                actor_str = f"P{evt.actor_id}" if evt.actor_id is not None else "?"
                recv_str = f"->P{evt.receiver_id}" if evt.receiver_id is not None else ""
                txt = (
                    f"{evt.event_id} {evt.event_type} [{evt.outcome}] "
                    f"{actor_str}{recv_str} @ {evt.timestamp:.2f}s ({evt.confidence:.2f})"
                )
                cv2.rectangle(canvas, (10, y_cursor - 18), (min(w - 10, 680), y_cursor + 8), (30, 45, 70), -1)
                cv2.putText(
                    canvas,
                    txt,
                    (18, y_cursor),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (255, 225, 110),
                    1,
                    cv2.LINE_AA,
                )
                y_cursor += 30

        # 6. Live Team Possession % Bar at bottom-center (broadcast overlay)
        pct_a, pct_b = team_possession_pct
        bar_w = min(440, w - 80)
        bar_h = 22
        bx0 = (w - bar_w) // 2
        by0 = h - bar_h - 14
        split_x = bx0 + int(round(bar_w * (pct_a / 100.0)))
        cv2.rectangle(canvas, (bx0 - 2, by0 - 2), (bx0 + bar_w + 2, by0 + bar_h + 2), (18, 22, 26), -1)
        cv2.rectangle(canvas, (bx0, by0), (split_x, by0 + bar_h), _TEAM_COLORS["TEAM_A"], -1)
        cv2.rectangle(canvas, (split_x, by0), (bx0 + bar_w, by0 + bar_h), _TEAM_COLORS["TEAM_B"], -1)
        cv2.putText(
            canvas,
            f"TEAM A {pct_a:.0f}%",
            (bx0 + 8, by0 + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (15, 18, 22),
            1,
            cv2.LINE_AA,
        )
        b_label = f"TEAM B {pct_b:.0f}%"
        (btw, _), _ = cv2.getTextSize(b_label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.putText(
            canvas,
            b_label,
            (bx0 + bar_w - btw - 8, by0 + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (15, 18, 22),
            1,
            cv2.LINE_AA,
        )

        if self._writer is not None:
            self._writer.write(canvas)
        return canvas
