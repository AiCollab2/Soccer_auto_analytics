"""ByteTrack-based multi-object player tracker with bounded trajectory memory."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Deque, Dict, List, Optional, Set, Tuple

import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker
try:
   from ultralytics.trackers.bot_sort import BOTSORT
except ImportError:  # pragma: no cover - fallback for older ultralytics
   BOTSORT = None
from ultralytics.trackers.utils.gmc import GMC

from soccer_analytics.config import TrackingConfig
from soccer_analytics.detection.player_detection import (
    PlayerDetection,
    bbox_iou,
    is_duplicate_bbox,
)


@dataclass
class TrackedPlayer:
    """Tracked player observation at a single timestamp.

    Note: `track_id` is a short-term visual tracking ID within a continuous
    camera shot and is explicitly distinct from persistent real-world
    `player_identity`.
    """

    frame_id: int
    timestamp: float
    track_id: int
    bbox_xyxy: Tuple[float, float, float, float]
    confidence: float
    center: Tuple[float, float]
    footpoint: Tuple[float, float]
    team_id: str = "UNKNOWN"
    velocity_px_s: Tuple[float, float] = (0.0, 0.0)
    player_identity: Optional[str] = None
    jersey_number: Optional[str] = None


class _ByteTrackDetections:
    """Minimal adapter matching the interface expected by Ultralytics BYTETracker."""

    def __init__(
        self,
        xyxy: np.ndarray,
        conf: np.ndarray,
        cls: np.ndarray,
    ) -> None:
        self.xyxy = xyxy.astype(np.float32, copy=False)
        self.conf = conf.astype(np.float32, copy=False)
        self.cls = cls.astype(np.float32, copy=False)
        if len(self.xyxy) == 0:
            self.xywh = np.zeros((0, 4), dtype=np.float32)
        else:
            cx = 0.5 * (self.xyxy[:, 0] + self.xyxy[:, 2])
            cy = 0.5 * (self.xyxy[:, 1] + self.xyxy[:, 3])
            w = self.xyxy[:, 2] - self.xyxy[:, 0]
            h = self.xyxy[:, 3] - self.xyxy[:, 1]
            self.xywh = np.stack([cx, cy, w, h], axis=-1).astype(np.float32)

    def __len__(self) -> int:
        return len(self.xyxy)

    def __getitem__(self, mask) -> _ByteTrackDetections:
        return _ByteTrackDetections(
            xyxy=self.xyxy[mask],
            conf=self.conf[mask],
            cls=self.cls[mask],
        )


class PlayerTracker:
    """Maintains consistent within-shot player tracking IDs using ByteTrack."""

    def __init__(
        self,
        config: Optional[TrackingConfig] = None,
        sample_fps: float = 5.0,
    ) -> None:
        self.config = config or TrackingConfig()
        self.sample_fps = max(sample_fps, 0.5)
        self._tracker = self._create_tracker()
        self._trajectories: Dict[int, Deque[Tuple[float, float, float]]] = {}
        self._team_votes: Dict[int, Deque[str]] = {}
        self._jersey_votes: Dict[int, Deque[Tuple[str, float]]] = {}
        self._locked_jerseys: Dict[int, str] = {}
        self._track_teams: Dict[int, str] = {}
        self._known_team_jerseys: Set[Tuple[str, str]] = set()
        self._confirmed_jerseys: Dict[int, str] = {}

    def _create_tracker(self):
        track_buffer = max(3, int(round(self.config.track_buffer_sec * self.sample_fps)))
        gmc_method = (
            self.config.gmc_method if self.sample_fps >= 8.0 else "none"
        )
        args = SimpleNamespace(
            track_high_thresh=self.config.track_high_thresh,
            track_low_thresh=self.config.track_low_thresh,
            new_track_thresh=self.config.new_track_thresh,
            track_buffer=track_buffer,
            match_thresh=self.config.match_thresh,
            gmc_method=gmc_method,
            cmc_method=gmc_method,
            fuse_score=self.config.fuse_score,
            proximity_thresh=self.config.proximity_thresh,
            appearance_thresh=self.config.appearance_thresh,
            with_reid=self.config.with_reid,
            model=None,
        )
        frame_rate = max(1, int(round(self.sample_fps)))
        if self.config.tracker_type.lower() == "botsort" and BOTSORT is not None:
            try:
                 return BOTSORT(args, frame_rate=frame_rate)
                except TypeError:
                    return BOTSORT(args)
                   tracker = BYTETracker(args, frame_rate=frame_rate)
        # Sparse optical-flow GMC helps at >=8 FPS but degrades on large 5-FPS pan jumps.
        if self.sample_fps >= 8.0:
            tracker.gmc = GMC(method="sparseOptFlow", downscale=4)
        return tracker

    def reset_for_camera_cut(self) -> None:
        """Reset tracker state on shot boundaries so IDs are not merged across cuts."""
        self._tracker = self._create_tracker()
        self._trajectories.clear()
        self._team_votes.clear()
        self._jersey_votes.clear()
        self._locked_jerseys.clear()
        self._confirmed_jerseys.clear()
        self._track_teams.clear()

    def has_confirmed_jersey(self, track_id: int) -> bool:
        """Return True once a track has a confirmed jersey number."""
        return track_id in self._locked_jerseys

    def update_jersey_number(
        self,
        track_id: int,
        jersey_number: Optional[str],
        confidence: float = 0.0,
        team_id: str = "UNKNOWN",
    ) -> Optional[str]:
        """Record a jersey OCR observation and return the confirmed number if ready."""
        if team_id != "UNKNOWN":
            self._track_teams[track_id] = team_id
        if jersey_number is not None:
            votes = self._jersey_votes.setdefault(
                track_id, deque(maxlen=self.config.jersey_vote_window)
            )
            votes.append((jersey_number, float(confidence)))

            score_by_num: Dict[str, float] = {}
            count_by_num: Dict[str, int] = {}
            for num, conf in votes:
                weight = conf * (1.15 if len(num) == 2 and conf >= 0.60 else 1.0)
                score_by_num[num] = score_by_num.get(num, 0.0) + weight
                count_by_num[num] = count_by_num.get(num, 0) + 1

            best_num = max(score_by_num, key=lambda k: (score_by_num[k], count_by_num[k]))
            if len(best_num) == 1:
                cands = [c for c in score_by_num if len(c) == 2 and best_num in c and (count_by_num[c] >= 2 or score_by_num[c] >= 0.72)]
                if cands:
                    best_num = max(cands, key=lambda c: (score_by_num[c], count_by_num[c]))
            eff_team = self._track_teams.get(track_id, team_id)
            if eff_team != "UNKNOWN":
                has_conflict = any(sum(c * (1.15 if len(n) == 2 and c >= 0.60 else 1.0) for n, c in self._jersey_votes.get(otid, ()) if n == onum) > score_by_num[best_num] * 1.25 for otid, onum in self._confirmed_jerseys.items() if otid != track_id and onum == best_num and self._track_teams.get(otid) == eff_team)
                if has_conflict:
                    ranked = [c for c in sorted(score_by_num, key=lambda k: (score_by_num[k], count_by_num[k]), reverse=True) if c != best_num]
                    chosen = next((cand for cand in ranked if count_by_num[cand] >= self.config.jersey_min_votes and not any(sum(c * (1.15 if len(n) == 2 and c >= 0.60 else 1.0) for n, c in self._jersey_votes.get(otid, ()) if n == onum) > score_by_num[cand] * 1.25 for otid, onum in self._confirmed_jerseys.items() if otid != track_id and onum == cand and self._track_teams.get(otid) == eff_team)), None)
                    if chosen is None:
                        return None
                    best_num = chosen    

            fast_reid = (
                eff_team != "UNKNOWN"
                and (eff_team, best_num) in self._known_team_jerseys
                and score_by_num[best_num] >= 0.65
            )
            if count_by_num[best_num] >= self.config.jersey_min_votes or fast_reid:
                self._confirmed_jerseys[track_id] = best_num
                self._locked_jerseys[track_id] = best_num
                if eff_team != "UNKNOWN":
                    self._known_team_jerseys.add((eff_team, best_num))
            elif jersey_number == best_num and confidence >= 0.78:
                self._confirmed_jerseys[track_id] = best_num

        return self._confirmed_jerseys.get(track_id)

    def get_trajectory(self, track_id: int) -> List[Tuple[float, float, float]]:
        """Return bounded `(timestamp, foot_x, foot_y)` history for a track ID."""
        return list(self._trajectories.get(track_id, ()))

    def update(
        self,
        detections: List[PlayerDetection],
        frame_id: int,
        timestamp: float,
        is_camera_cut: bool = False,
        frame_bgr: Optional[np.ndarray] = None,
    ) -> List[TrackedPlayer]:
        if is_camera_cut:
            self.reset_for_camera_cut()

        if detections:
            xyxy = np.array([d.bbox_xyxy for d in detections], dtype=np.float32)
            conf = np.array([d.confidence for d in detections], dtype=np.float32)
            cls = np.array([d.class_id for d in detections], dtype=np.float32)
        else:
            xyxy = np.zeros((0, 4), dtype=np.float32)
            conf = np.zeros((0,), dtype=np.float32)
            cls = np.zeros((0,), dtype=np.float32)

        bt_input = _ByteTrackDetections(xyxy=xyxy, conf=conf, cls=cls)
        tracks_arr = self._tracker.update(bt_input, img=frame_bgr)

        tracked_players: List[TrackedPlayer] = []
        if tracks_arr is None or len(tracks_arr) == 0:
            return tracked_players

        for row in tracks_arr:
            x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            track_id = int(row[4])
            score = float(row[5])
            bbox = (x1, y1, x2, y2)
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            fx = cx
            fy = y2

            team_id = self._resolve_team_id(track_id, bbox, detections)
            vx, vy = self._update_trajectory_and_velocity(track_id, timestamp, fx, fy)
            if team_id != "UNKNOWN":
                self._track_teams[track_id] = team_id
            jersey = self._confirmed_jerseys.get(track_id)
            identity = f"{team_id}_#{jersey}" if (team_id != "UNKNOWN" and jersey is not None) else None


            tracked_players.append(
                TrackedPlayer(
                    frame_id=frame_id,
                    timestamp=timestamp,
                    track_id=track_id,
                    bbox_xyxy=bbox,
                    confidence=score,
                    center=(cx, cy),
                    footpoint=(fx, fy),
                    team_id=team_id,
                    velocity_px_s=(vx, vy),
                    player_identity=identity,
                    jersey_number=jersey,
                )
            )

        return self._deduplicate_tracks(tracked_players)

    def _deduplicate_tracks(
        self, tracks: List[TrackedPlayer]
    ) -> List[TrackedPlayer]:
        """Ensure at most one active bounding box per player in each frame."""
        if len(tracks) <= 1:
            return tracks
        ordered = sorted(
            tracks,
            key=lambda t: (
                min(len(self._trajectories.get(t.track_id, ())), 8),
                t.confidence,
            ),
            reverse=True,
        )
        kept: List[TrackedPlayer] = []
        for trk in ordered:
            if any(
                is_duplicate_bbox(
                    trk.bbox_xyxy,
                    other.bbox_xyxy,
                    iou_thresh=self.config.dedup_iou_thresh,
                    contain_thresh=self.config.dedup_contain_thresh,
                )
                for other in kept
            ):
                continue
            kept.append(trk)
        return kept

    def _resolve_team_id(
        self,
        track_id: int,
        bbox: Tuple[float, float, float, float],
        detections: List[PlayerDetection],
    ) -> str:
        best_team = "UNKNOWN"
        best_iou = 0.25
        for det in detections:
            iou = bbox_iou(bbox, det.bbox_xyxy)
            if iou > best_iou:
                best_iou = iou
                best_team = det.team_id

        votes = self._team_votes.setdefault(
            track_id, deque(maxlen=self.config.team_vote_window)
        )
        if best_team != "UNKNOWN":
            votes.append(best_team)

        if not votes:
            return "UNKNOWN"
        counts = Counter(votes)
        return counts.most_common(1)[0][0]

    def _update_trajectory_and_velocity(
        self,
        track_id: int,
        timestamp: float,
        fx: float,
        fy: float,
    ) -> Tuple[float, float]:
        hist = self._trajectories.setdefault(
            track_id, deque(maxlen=self.config.max_history_frames)
        )
        vx, vy = 0.0, 0.0
        if hist:
            prev_t, prev_x, prev_y = hist[-1]
            dt = timestamp - prev_t
            if dt > 1e-3:
                vx = (fx - prev_x) / dt
                vy = (fy - prev_y) / dt
        hist.append((timestamp, fx, fy))
        return vx, vy
