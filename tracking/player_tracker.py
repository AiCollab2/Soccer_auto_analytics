"""Standalone commercial-safe (MIT/BSD/Apache-2.0) player tracker.

Implements:
- OpenCV sparse optical-flow camera motion compensation ("Virtual Tripod")
- Camera-compensated player speed estimation (km/h)
- Two-stage Deep-EIoU (Expansion-IoU + appearance) Hungarian association
- Persistent appearance & jersey-number Re-ID gallery
- 60-frame team voting hysteresis
- Self-correcting multi-evidence jersey number consensus & conflict resolution

Zero AGPL / Ultralytics dependencies.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from soccer_analytics.config import TrackingConfig
from soccer_analytics.detection.player_detection import (
    PlayerDetection,
    bbox_iou,
    is_duplicate_bbox,
)


@dataclass
class TrackedPlayer:
    """Tracked player observation at a single timestamp."""

    frame_id: int
    timestamp: float
    track_id: int
    bbox_xyxy: Tuple[float, float, float, float]
    confidence: float
    center: Tuple[float, float]
    footpoint: Tuple[float, float]
    team_id: str = "UNKNOWN"
    velocity_px_s: Tuple[float, float] = (0.0, 0.0)
    speed_kmh: float = 0.0
    player_identity: Optional[str] = None
    jersey_number: Optional[str] = None


def expansion_iou(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
    expand_ratio: float = 0.25,
) -> float:
    """Compute Expansion-IoU (Deep-EIoU, WACV 2024) for erratic sports motion."""
    aw, ah = max(a[2] - a[0], 1.0), max(a[3] - a[1], 1.0)
    bw, bh = max(b[2] - b[0], 1.0), max(b[3] - b[1], 1.0)
    ea = (
        a[0] - expand_ratio * aw,
        a[1] - expand_ratio * ah,
        a[2] + expand_ratio * aw,
        a[3] + expand_ratio * ah,
    )
    eb = (
        b[0] - expand_ratio * bw,
        b[1] - expand_ratio * bh,
        b[2] + expand_ratio * bw,
        b[3] + expand_ratio * bh,
    )
    return bbox_iou(ea, eb)


def extract_appearance_descriptor(
    frame_bgr: Optional[np.ndarray],
    bbox_xyxy: Tuple[float, float, float, float],
) -> Optional[np.ndarray]:
    """Compute a fast normalized Lab color histogram of a player's torso + shorts."""
    if frame_bgr is None:
        return None
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw = x2 - x1
    bh = y2 - y1
    if bw < 8.0 or bh < 18.0:
        return None

    parts = []
    for y_start, y_end in ((0.16, 0.50), (0.50, 0.74)):
        cx1 = max(0, int(round(x1 + 0.18 * bw)))
        cx2 = min(w, int(round(x2 - 0.18 * bw)))
        cy1 = max(0, int(round(y1 + y_start * bh)))
        cy2 = min(h, int(round(y1 + y_end * bh)))
        if cx2 <= cx1 or cy2 <= cy1:
            parts.append(np.zeros(24, dtype=np.float32))
            continue
        crop = frame_bgr[cy1:cy2, cx1:cx2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        non_green = ~((hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 88) & (hsv[:, :, 1] >= 28))
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        pixels = lab[non_green]
        if len(pixels) < 6:
            pixels = lab.reshape(-1, 3)
        h_l = np.histogram(pixels[:, 0], bins=8, range=(0, 256))[0]
        h_a = np.histogram(pixels[:, 1], bins=8, range=(0, 256))[0]
        h_b = np.histogram(pixels[:, 2], bins=8, range=(0, 256))[0]
        vec = np.concatenate([h_l, h_a, h_b]).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            vec /= norm
        parts.append(vec)

    desc = np.concatenate(parts).astype(np.float32)
    norm = float(np.linalg.norm(desc))
    if norm <= 1e-6:
        return None
    return desc / norm


class CameraMotionCompensator:
    """OpenCV sparse optical-flow camera motion estimator ('Virtual Tripod')."""

    def __init__(self, downscale_w: int = 640) -> None:
        self.downscale_w = downscale_w
        self._prev_gray: Optional[np.ndarray] = None
        self._scale: float = 1.0

    def reset(self) -> None:
        self._prev_gray = None

    def estimate_step(
        self,
        frame_bgr: Optional[np.ndarray],
        player_bboxes: List[Tuple[float, float, float, float]],
    ) -> np.ndarray:
        """Estimate 2x3 affine matrix mapping prev-frame coordinates -> curr-frame coordinates."""
        identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        if frame_bgr is None:
            return identity

        h, w = frame_bgr.shape[:2]
        if w <= 0 or h <= 0:
            return identity

        scale = min(1.0, self.downscale_w / float(w))
        sw = max(32, int(round(w * scale)))
        sh = max(32, int(round(h * scale)))
        small = (
            cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
            if scale < 0.99
            else frame_bgr
        )
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            self._scale = scale
            return identity

        # Mask out moving players so optical flow tracks static turf, lines, and stadium background.
        mask = np.full((sh, sw), 255, dtype=np.uint8)
        pad = max(4, int(round(14 * scale)))
        for x1, y1, x2, y2 in player_bboxes:
            mx1 = max(0, int(round(x1 * scale)) - pad)
            my1 = max(0, int(round(y1 * scale)) - pad)
            mx2 = min(sw, int(round(x2 * scale)) + pad)
            my2 = min(sh, int(round(y2 * scale)) + pad)
            mask[my1:my2, mx1:mx2] = 0

        pts_prev = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=260,
            qualityLevel=0.01,
            minDistance=10,
            mask=mask,
            blockSize=7,
        )
        if pts_prev is None or len(pts_prev) < 8:
            self._prev_gray = gray
            return identity

        pts_curr, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, gray, pts_prev, None
        )
        self._prev_gray = gray
        if pts_curr is None or status is None:
            return identity

        valid = status.reshape(-1) == 1
        p0 = pts_prev[valid].reshape(-1, 2)
        p1 = pts_curr[valid].reshape(-1, 2)
        if len(p0) < 6:
            return identity

        M_small, _ = cv2.estimateAffinePartial2D(
            p0, p1, method=cv2.RANSAC, ransacReprojThreshold=3.0
        )
        if M_small is None or not np.all(np.isfinite(M_small)):
            return identity

        # Convert translation back to full-resolution pixel space.
        M = M_small.astype(np.float32)
        inv_scale = 1.0 / max(scale, 1e-6)
        M[0, 2] *= inv_scale
        M[1, 2] *= inv_scale

        # Guard against wildly unstable homographies on synthetic/low-texture frames.
        if abs(M[0, 2]) > 0.25 * w or abs(M[1, 2]) > 0.25 * h:
            return identity
        return M

    @staticmethod
    def warp_point(M: np.ndarray, x: float, y: float) -> Tuple[float, float]:
        nx = float(M[0, 0] * x + M[0, 1] * y + M[0, 2])
        ny = float(M[1, 0] * x + M[1, 1] * y + M[1, 2])
        return nx, ny

    @staticmethod
    def warp_bbox(
        M: np.ndarray, bbox: Tuple[float, float, float, float]
    ) -> Tuple[float, float, float, float]:
        x1, y1, x2, y2 = bbox
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        bw = x2 - x1
        bh = y2 - y1
        ncx, ncy = CameraMotionCompensator.warp_point(M, cx, cy)
        scale = float(np.hypot(M[0, 0], M[1, 0]))
        scale = float(np.clip(scale, 0.88, 1.12))
        nbw = bw * scale
        nbh = bh * scale
        return (ncx - 0.5 * nbw, ncy - 0.5 * nbh, ncx + 0.5 * nbw, ncy + 0.5 * nbh)


@dataclass
class _TrackletState:
    """Internal state for an active or lost tracklet in standalone Deep-EIoU."""

    raw_id: int
    bbox: Tuple[float, float, float, float]
    confidence: float
    last_timestamp: float
    vx: float = 0.0
    vy: float = 0.0
    hits: int = 1
    missed_frames: int = 0
    is_activated: bool = False
    team_hint: str = "UNKNOWN"
    appearance: Optional[np.ndarray] = None


class PlayerTracker:
    """Standalone commercial player tracker with Deep-EIoU, Re-ID, speed, and self-correcting jerseys."""

    def __init__(
        self,
        config: Optional[TrackingConfig] = None,
        sample_fps: float = 10.0,
    ) -> None:
        self.config = config or TrackingConfig()
        self.sample_fps = max(sample_fps, 0.5)
        self._cam = CameraMotionCompensator()
        self._next_raw_id: int = 1
        self._frame_count: int = 0
        self._active_raw: Dict[int, _TrackletState] = {}
        self._lost_raw: Dict[int, _TrackletState] = {}

        # Per-canonical-track history & voting state
        self._trajectories: Dict[int, Deque[Tuple[float, float, float]]] = {}
        self._speed_samples: Dict[int, Deque[float]] = {}
        self._smoothed_speed: Dict[int, float] = {}
        self._team_votes: Dict[int, Deque[str]] = {}
        self._locked_teams: Dict[int, str] = {}
        self._track_teams: Dict[int, str] = {}
        # (num_str, confidence, bbox_height, clarity)
        self._jersey_votes: Dict[int, Deque[Tuple[str, float, float, float]]] = {}
        self._locked_jerseys: Dict[int, str] = {}
        self._confirmed_jerseys: Dict[int, str] = {}
        self._best_jersey_clarity: Dict[int, float] = {}
        self._known_team_jerseys: Set[Tuple[str, str]] = set()
        # Persistent canonical ID & Re-ID gallery
        self._raw_to_canonical: Dict[int, int] = {}
        self._last_seen: Dict[int, Tuple[float, float, float, float, float, float]] = {}
        self._appearance: Dict[int, np.ndarray] = {}
        self._active_track_ids: Set[int] = set()
        # Audit / consistency counters
        self.reid_merges: int = 0
        self.jersey_reid_merges: int = 0
        self.jersey_corrections: List[Tuple[int, Optional[str], Optional[str]]] = []
        self.team_flips: int = 0

    def reset_for_camera_cut(self) -> None:
        """Reset tracker state on shot boundaries so IDs are not merged across cuts."""
        self._cam.reset()
        self._frame_count = 0
        self._active_raw.clear()
        self._lost_raw.clear()
        self._trajectories.clear()
        self._speed_samples.clear()
        self._smoothed_speed.clear()
        self._team_votes.clear()
        self._locked_teams.clear()
        self._track_teams.clear()
        self._jersey_votes.clear()
        self._locked_jerseys.clear()
        self._confirmed_jerseys.clear()
        self._best_jersey_clarity.clear()
        self._raw_to_canonical.clear()
        self._last_seen.clear()
        self._appearance.clear()
        self._active_track_ids.clear()

    def has_confirmed_jersey(self, track_id: int) -> bool:
        """Return True once a track has a multi-vote confirmed jersey number."""
        return track_id in self._locked_jerseys

    def get_confirmed_jersey(self, track_id: int) -> Optional[str]:
        """Return the current jersey number assigned to a canonical track ID."""
        return self._confirmed_jerseys.get(track_id)

    def get_best_jersey_clarity(self, track_id: int) -> float:
        """Return the highest visual clarity observed for this track's confirmed jersey."""
        return self._best_jersey_clarity.get(track_id, 0.0)

    def _compute_jersey_scores(
        self, track_id: int
    ) -> Tuple[Dict[str, float], Dict[str, int], Dict[str, float]]:
        votes = self._jersey_votes.get(track_id, ())
        score_by_num: Dict[str, float] = {}
        count_by_num: Dict[str, int] = {}
        max_clarity_by_num: Dict[str, float] = {}
        for num, conf, bh, clarity in votes:
            clarity_boost = 0.35 + 1.85 * (clarity * clarity)
            height_factor = min(1.35, max(0.65, bh / 85.0))
            digit_factor = 1.20 if (len(num) == 2 and conf >= 0.62) else 0.90
            weight = conf * clarity_boost * height_factor * digit_factor
            score_by_num[num] = score_by_num.get(num, 0.0) + weight
            count_by_num[num] = count_by_num.get(num, 0) + 1
            if clarity > max_clarity_by_num.get(num, 0.0):
                max_clarity_by_num[num] = clarity
        return score_by_num, count_by_num, max_clarity_by_num

    def _prune_stale_wrong_votes(
        self, track_id: int, wrong_num: str, min_keep_clarity: float
    ) -> None:
        """Remove weak/blurry votes for an overridden wrong number so it cannot flip back."""
        votes = self._jersey_votes.get(track_id)
        if not votes:
            return
        filtered = deque(
            (v for v in votes if not (v[0] == wrong_num and v[3] < min_keep_clarity)),
            maxlen=self.config.jersey_vote_window,
        )
        self._jersey_votes[track_id] = filtered

    def _pick_best_candidate(
        self,
        score_by_num: Dict[str, float],
        count_by_num: Dict[str, int],
        excluded: Optional[Set[str]] = None,
    ) -> Optional[str]:
        excluded = excluded or set()
        candidates = [n for n in score_by_num if n not in excluded]
        if not candidates:
            return None
        best_num = max(candidates, key=lambda k: (score_by_num[k], count_by_num[k]))
        if len(best_num) == 1:
            supersets = [
                c
                for c in candidates
                if len(c) == 2
                and best_num in c
                and (
                    count_by_num[c] >= self.config.jersey_min_votes
                    or (
                        score_by_num[c] >= 0.72
                        and score_by_num[c] >= 0.60 * score_by_num[best_num]
                    )
                )
            ]
            if supersets:
                best_num = max(supersets, key=lambda c: (score_by_num[c], count_by_num[c]))
        return best_num

    def _demote_conflicting_track(self, other_tid: int, conflicting_num: str) -> None:
        prev = self._confirmed_jerseys.get(other_tid)
        o_scores, o_counts, o_clarity = self._compute_jersey_scores(other_tid)
        fallback = self._pick_best_candidate(o_scores, o_counts, excluded={conflicting_num})
        if fallback is not None and o_counts.get(fallback, 0) >= self.config.jersey_min_votes:
            self._confirmed_jerseys[other_tid] = fallback
            self._locked_jerseys[other_tid] = fallback
            self._best_jersey_clarity[other_tid] = o_clarity.get(fallback, 0.0)
            self.jersey_corrections.append((other_tid, prev, fallback))
        else:
            self._confirmed_jerseys.pop(other_tid, None)
            self._locked_jerseys.pop(other_tid, None)
            self._best_jersey_clarity.pop(other_tid, None)
            if prev is not None:
                self.jersey_corrections.append((other_tid, prev, None))

    def _merge_canonical_id(self, new_cid: int, old_cid: int) -> int:
        if new_cid == old_cid or old_cid in self._active_track_ids:
            return new_cid
        for raw_id, cid in list(self._raw_to_canonical.items()):
            if cid == new_cid:
                self._raw_to_canonical[raw_id] = old_cid
        old_j = self._jersey_votes.setdefault(
            old_cid, deque(maxlen=self.config.jersey_vote_window)
        )
        for item in self._jersey_votes.pop(new_cid, ()):
            old_j.append(item)
        old_t = self._team_votes.setdefault(
            old_cid, deque(maxlen=self.config.team_vote_window)
        )
        for t in self._team_votes.pop(new_cid, ()):
            old_t.append(t)
        if new_cid in self._last_seen:
            self._last_seen[old_cid] = self._last_seen.pop(new_cid)
        if new_cid in self._appearance:
            new_desc = self._appearance.pop(new_cid)
            if old_cid in self._appearance:
                blended = 0.75 * self._appearance[old_cid] + 0.25 * new_desc
                norm = float(np.linalg.norm(blended))
                self._appearance[old_cid] = blended / norm if norm > 1e-6 else new_desc
            else:
                self._appearance[old_cid] = new_desc
        self._confirmed_jerseys.pop(new_cid, None)
        self._locked_jerseys.pop(new_cid, None)
        self._best_jersey_clarity.pop(new_cid, None)
        self._track_teams.pop(new_cid, None)
        self._locked_teams.pop(new_cid, None)
        self._trajectories.pop(new_cid, None)
        self._speed_samples.pop(new_cid, None)
        self._smoothed_speed.pop(new_cid, None)
        self._active_track_ids.discard(new_cid)
        self._active_track_ids.add(old_cid)
        self.jersey_reid_merges += 1
        return old_cid

    def update_jersey_number(
        self,
        track_id: int,
        jersey_number: Optional[str],
        confidence: float = 0.0,
        team_id: str = "UNKNOWN",
        bbox_height: float = 85.0,
        clarity: float = 0.65,
    ) -> Optional[str]:
        """Record a jersey OCR observation, auto-correcting decisively when a clearer view arrives."""
        if team_id != "UNKNOWN":
            self._track_teams[track_id] = team_id
        if jersey_number is None:
            return self._confirmed_jerseys.get(track_id)

        clarity_clamped = float(np.clip(clarity, 0.0, 1.0))
        votes = self._jersey_votes.setdefault(
            track_id, deque(maxlen=self.config.jersey_vote_window)
        )
        votes.append((jersey_number, float(confidence), float(bbox_height), clarity_clamped))

        score_by_num, count_by_num, max_clarity_by_num = self._compute_jersey_scores(track_id)
        best_num = self._pick_best_candidate(score_by_num, count_by_num)
        if best_num is None:
            return self._confirmed_jerseys.get(track_id)

        eff_team = self._track_teams.get(track_id, team_id)
        prev_num = self._confirmed_jerseys.get(track_id)
        prev_clarity = self._best_jersey_clarity.get(track_id, 0.0)

        # If a brand-new read is MUCH clearer than the old blurred read, allow it to challenge directly
        if (
            prev_num is not None
            and jersey_number != prev_num
            and clarity_clamped >= 0.70
            and clarity_clamped >= prev_clarity + 0.22
            and confidence >= 0.88
            and len(jersey_number) >= len(prev_num)
        ):
            best_num = jersey_number

        if eff_team != "UNKNOWN":
            same_team_holders = [
                otid
                for otid, onum in list(self._confirmed_jerseys.items())
                if otid != track_id
                and onum == best_num
                and self._track_teams.get(otid) == eff_team
            ]
            for otid in same_team_holders:
                if otid in self._active_track_ids:
                    o_scores, _, _ = self._compute_jersey_scores(otid)
                    o_score = o_scores.get(best_num, 0.0)
                    my_score = score_by_num[best_num]
                    if (
                        count_by_num[best_num] >= self.config.jersey_min_votes
                        and my_score > o_score * self.config.jersey_autocorrect_margin
                    ):
                        self._demote_conflicting_track(otid, best_num)
                    else:
                        alt = self._pick_best_candidate(
                            score_by_num, count_by_num, excluded={best_num}
                        )
                        if alt is not None and count_by_num.get(alt, 0) >= self.config.jersey_min_votes:
                            best_num = alt
                        else:
                            if prev_num == best_num:
                                self._confirmed_jerseys.pop(track_id, None)
                                self._locked_jerseys.pop(track_id, None)
                                self._best_jersey_clarity.pop(track_id, None)
                                self.jersey_corrections.append((track_id, prev_num, None))
                            return self._confirmed_jerseys.get(track_id)

        best_clarity = max_clarity_by_num.get(best_num, clarity_clamped)
        fast_reid = (
            eff_team != "UNKNOWN"
            and (eff_team, best_num) in self._known_team_jerseys
            and score_by_num[best_num] >= 0.65
        )
        has_consensus = count_by_num[best_num] >= self.config.jersey_min_votes or fast_reid
        is_strong_single = (
            jersey_number == best_num
            and confidence >= 0.78
            and clarity_clamped >= 0.55
        )

        if prev_num is None:
            if has_consensus:
                self._confirmed_jerseys[track_id] = best_num
                self._locked_jerseys[track_id] = best_num
                self._best_jersey_clarity[track_id] = best_clarity
                if eff_team != "UNKNOWN":
                    self._known_team_jerseys.add((eff_team, best_num))
            elif is_strong_single:
                self._confirmed_jerseys[track_id] = best_num
                self._best_jersey_clarity[track_id] = best_clarity
        elif best_num == prev_num:
            self._best_jersey_clarity[track_id] = max(prev_clarity, best_clarity)
            if has_consensus:
                self._locked_jerseys[track_id] = best_num
                if eff_team != "UNKNOWN":
                    self._known_team_jerseys.add((eff_team, best_num))
        else:
            prev_score = score_by_num.get(prev_num, 0.0)
            is_superset_upgrade = (
                len(prev_num) == 1
                and len(best_num) == 2
                and prev_num in best_num
                and (
                    count_by_num[best_num] >= self.config.jersey_min_votes
                    or score_by_num[best_num] >= 0.72
                )
            )
            is_clearer_view_correction = (
                best_clarity >= 0.55
                and best_clarity >= prev_clarity + 0.15
                and (
                    count_by_num[best_num] >= self.config.jersey_min_votes
                    or (jersey_number == best_num and confidence >= 0.88 and clarity_clamped >= 0.70)
                )
            )
            is_tentative_override = (
                track_id not in self._locked_jerseys
                and count_by_num[best_num] >= self.config.jersey_min_votes
            )
            is_consensus_override = (
                count_by_num[best_num] >= self.config.jersey_min_votes
                and score_by_num[best_num] >= prev_score * self.config.jersey_autocorrect_margin
            )
            if (
                is_superset_upgrade
                or is_clearer_view_correction
                or is_tentative_override
                or is_consensus_override
            ):
                self._confirmed_jerseys[track_id] = best_num
                self._best_jersey_clarity[track_id] = best_clarity
                if count_by_num[best_num] >= self.config.jersey_min_votes or is_clearer_view_correction:
                    self._locked_jerseys[track_id] = best_num
                if eff_team != "UNKNOWN":
                    self._known_team_jerseys.add((eff_team, best_num))
                self._prune_stale_wrong_votes(track_id, prev_num, min_keep_clarity=best_clarity - 0.05)
                self.jersey_corrections.append((track_id, prev_num, best_num))

        return self._confirmed_jerseys.get(track_id)

    def try_relink_by_jersey(self, track_id: int) -> int:
        """If `track_id` confirmed a jersey owned by an inactive track on the same team, merge IDs."""
        num = self._confirmed_jerseys.get(track_id)
        team = self._track_teams.get(track_id, "UNKNOWN")
        if num is None or team == "UNKNOWN" or track_id not in self._locked_jerseys:
            return track_id
        for otid, onum in list(self._confirmed_jerseys.items()):
            if (
                otid != track_id
                and onum == num
                and self._track_teams.get(otid) == team
                and otid not in self._active_track_ids
            ):
                return self._merge_canonical_id(track_id, otid)
        return track_id

    def get_trajectory(self, track_id: int) -> List[Tuple[float, float, float]]:
        """Return bounded `(timestamp, foot_x, foot_y)` history for a track ID."""
        return list(self._trajectories.get(track_id, ()))

    def _predict_tracklet_boxes(
        self,
        M_cam: np.ndarray,
        timestamp: float,
    ) -> None:
        """Warp active & lost tracklet boxes using camera affine motion + damped player velocity."""
        for pool in (self._active_raw, self._lost_raw):
            for st in pool.values():
                warped = CameraMotionCompensator.warp_bbox(M_cam, st.bbox)
                dt = float(np.clip(timestamp - st.last_timestamp, 0.0, 0.4))
                dx = st.vx * dt * 0.55
                dy = st.vy * dt * 0.55
                st.bbox = (warped[0] + dx, warped[1] + dy, warped[2] + dx, warped[3] + dy)

    @staticmethod
    def _associate(
        tracklets: List[_TrackletState],
        dets: List[Tuple[PlayerDetection, Optional[np.ndarray]]],
        expand_ratio: float,
        max_cost: float,
        use_appearance: bool,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """Optimal Hungarian matching using Deep-EIoU + optional appearance distance."""
        if not tracklets or not dets:
            return [], list(range(len(tracklets))), list(range(len(dets)))

        cost = np.full((len(tracklets), len(dets)), 1.0, dtype=np.float32)
        for i, trk in enumerate(tracklets):
            for j, (det, desc) in enumerate(dets):
                eiou = expansion_iou(trk.bbox, det.bbox_xyxy, expand_ratio=expand_ratio)
                iou_cost = 1.0 - eiou
                app_cost = 0.0
                if use_appearance and trk.appearance is not None and desc is not None:
                    sim = float(np.clip(np.dot(trk.appearance, desc), 0.0, 1.0))
                    app_cost = 1.0 - sim
                    c = 0.72 * iou_cost + 0.28 * app_cost
                else:
                    c = iou_cost
                if (
                    trk.team_hint != "UNKNOWN"
                    and det.team_id != "UNKNOWN"
                    and trk.team_hint != det.team_id
                ):
                    c += 0.30
                cost[i, j] = c

        row_ind, col_ind = linear_sum_assignment(cost)
        matched: List[Tuple[int, int]] = []
        matched_t: Set[int] = set()
        matched_d: Set[int] = set()
        for r, c_idx in zip(row_ind, col_ind):
            if cost[r, c_idx] <= max_cost:
                matched.append((int(r), int(c_idx)))
                matched_t.add(int(r))
                matched_d.add(int(c_idx))

        unmatched_t = [i for i in range(len(tracklets)) if i not in matched_t]
        unmatched_d = [j for j in range(len(dets)) if j not in matched_d]
        return matched, unmatched_t, unmatched_d

    def _update_tracklet(
        self,
        st: _TrackletState,
        det: PlayerDetection,
        desc: Optional[np.ndarray],
        timestamp: float,
    ) -> None:
        dt = timestamp - st.last_timestamp
        if dt > 1e-3:
            old_cx = 0.5 * (st.bbox[0] + st.bbox[2])
            old_cy = 0.5 * (st.bbox[1] + st.bbox[3])
            new_cx = 0.5 * (det.bbox_xyxy[0] + det.bbox_xyxy[2])
            new_cy = 0.5 * (det.bbox_xyxy[1] + det.bbox_xyxy[3])
            inst_vx = (new_cx - old_cx) / dt
            inst_vy = (new_cy - old_cy) / dt
            st.vx = 0.6 * st.vx + 0.4 * inst_vx
            st.vy = 0.6 * st.vy + 0.4 * inst_vy
        st.bbox = det.bbox_xyxy
        st.confidence = det.confidence
        st.last_timestamp = timestamp
        st.hits += 1
        st.missed_frames = 0
        if st.hits >= 2 or self._frame_count == 1:
            st.is_activated = True
        if det.team_id != "UNKNOWN":
            st.team_hint = det.team_id
        if desc is not None:
            if st.appearance is None:
                st.appearance = desc
            else:
                blended = 0.80 * st.appearance + 0.20 * desc
                norm = float(np.linalg.norm(blended))
                if norm > 1e-6:
                    st.appearance = blended / norm

    def _resolve_canonical_id(
        self,
        raw_id: int,
        timestamp: float,
        bbox: Tuple[float, float, float, float],
        fx: float,
        fy: float,
        det_team: str,
        descriptor: Optional[np.ndarray],
        claimed_this_frame: Set[int],
    ) -> int:
        existing = self._raw_to_canonical.get(raw_id)
        if existing is not None and existing not in claimed_this_frame:
            return existing

        bh = max(bbox[3] - bbox[1], 1.0)
        if self.config.enable_appearance_reid:
            best_cid: Optional[int] = None
            best_combined = -1.0
            for cid, (last_t, lx, ly, lvx, lvy, lbh) in self._last_seen.items():
                if cid in claimed_this_frame or cid in self._active_track_ids:
                    continue
                dt = timestamp - last_t
                if dt <= 0.0 or dt > self.config.reid_max_lost_sec:
                    continue
                cand_team = self._locked_teams.get(cid) or self._track_teams.get(cid, "UNKNOWN")
                if det_team != "UNKNOWN" and cand_team != "UNKNOWN" and det_team != cand_team:
                    continue
                scale_ratio = bh / max(lbh, 1.0)
                if scale_ratio < 0.62 or scale_ratio > 1.60:
                    continue
                pred_x = lx + lvx * min(dt, 1.0) * 0.5
                pred_y = ly + lvy * min(dt, 1.0) * 0.5
                dist = float(np.hypot(fx - pred_x, fy - pred_y))
                max_dist = max(95.0, self.config.reid_max_speed_px_s * max(dt, 0.25))
                if dist > max_dist:
                    continue

                cand_desc = self._appearance.get(cid)
                if descriptor is not None and cand_desc is not None:
                    sim = float(np.dot(descriptor, cand_desc))
                    if sim < self.config.reid_min_similarity:
                        continue
                    combined = 0.65 * sim + 0.35 * (1.0 - dist / max_dist)
                else:
                    if dt > 1.5 or dist > 80.0:
                        continue
                    combined = 1.0 - dist / 80.0

                if combined > best_combined:
                    best_combined = combined
                    best_cid = cid

            if best_cid is not None:
                self._raw_to_canonical[raw_id] = best_cid
                self.reid_merges += 1
                return best_cid

        cid = raw_id
        while cid in claimed_this_frame:
            cid += 10000
        self._raw_to_canonical[raw_id] = cid
        return cid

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

        self._frame_count += 1
        max_lost_frames = max(3, int(round(self.config.track_buffer_sec * self.sample_fps)))

        # 1. Estimate camera motion ("Virtual Tripod") & predict tracklet boxes
        M_cam = (
            self._cam.estimate_step(frame_bgr, [d.bbox_xyxy for d in detections])
            if self.config.enable_camera_compensation
            else np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        )
        self._predict_tracklet_boxes(M_cam, timestamp)

        # 2. Extract lightweight appearance descriptors & split high/low confidence detections
        high_dets: List[Tuple[PlayerDetection, Optional[np.ndarray]]] = []
        low_dets: List[Tuple[PlayerDetection, Optional[np.ndarray]]] = []
        for det in detections:
            desc = (
                extract_appearance_descriptor(frame_bgr, det.bbox_xyxy)
                if self.config.enable_appearance_reid
                else None
            )
            if det.confidence >= self.config.track_high_thresh:
                high_dets.append((det, desc))
            elif det.confidence >= self.config.track_low_thresh:
                low_dets.append((det, desc))

        active_list = list(self._active_raw.values())
        lost_list = list(self._lost_raw.values())

        # Stage 1: High-conf detections vs Active tracklets (Deep-EIoU + Appearance)
        m1, unm_active_idx, unm_high_idx = self._associate(
            active_list,
            high_dets,
            expand_ratio=self.config.eiou_expand_ratio,
            max_cost=self.config.match_thresh,
            use_appearance=self.config.enable_appearance_reid,
        )

        updated_active: Dict[int, _TrackletState] = {}
        for ti, di in m1:
            st = active_list[ti]
            det, desc = high_dets[di]
            self._update_tracklet(st, det, desc, timestamp)
            updated_active[st.raw_id] = st

        # Stage 2: Low-conf detections vs remaining Active tracklets (ByteTrack recovery)
        rem_active = [active_list[i] for i in unm_active_idx]
        m2, still_unm_active_idx, _ = self._associate(
            rem_active,
            low_dets,
            expand_ratio=self.config.eiou_expand_ratio + 0.10,
            max_cost=0.80,
            use_appearance=False,
        )
        for ti, di in m2:
            st = rem_active[ti]
            det, desc = low_dets[di]
            self._update_tracklet(st, det, desc, timestamp)
            updated_active[st.raw_id] = st

        # Stage 3: Remaining High-conf detections vs Lost tracklets (occlusion recovery)
        rem_high = [high_dets[j] for j in unm_high_idx]
        m3, unm_lost_idx, still_unm_high_idx = self._associate(
            lost_list,
            rem_high,
            expand_ratio=self.config.eiou_expand_ratio + 0.25,
            max_cost=0.88,
            use_appearance=self.config.enable_appearance_reid,
        )
        for ti, di in m3:
            st = lost_list[ti]
            det, desc = rem_high[di]
            self._update_tracklet(st, det, desc, timestamp)
            updated_active[st.raw_id] = st

        # Move unmatched active tracklets to lost; age & prune expired lost tracklets
        new_lost: Dict[int, _TrackletState] = {}
        for idx in still_unm_active_idx:
            st = rem_active[idx]
            st.missed_frames += 1
            if st.is_activated and st.missed_frames <= max_lost_frames:
                new_lost[st.raw_id] = st
        for idx in unm_lost_idx:
            st = lost_list[idx]
            st.missed_frames += 1
            if st.missed_frames <= max_lost_frames:
                new_lost[st.raw_id] = st

        # Stage 4: Spawn new tracklets for unmatched high-confidence detections
        for idx in still_unm_high_idx:
            det, desc = rem_high[idx]
            if det.confidence < self.config.new_track_thresh:
                continue
            rid = self._next_raw_id
            self._next_raw_id += 1
            st = _TrackletState(
                raw_id=rid,
                bbox=det.bbox_xyxy,
                confidence=det.confidence,
                last_timestamp=timestamp,
                hits=1,
                missed_frames=0,
                is_activated=(self._frame_count == 1),
                team_hint=det.team_id,
                appearance=desc,
            )
            updated_active[rid] = st

        self._active_raw = updated_active
        self._lost_raw = new_lost

        # Emit activated tracks mapped through canonical Re-ID gallery
        activated = [st for st in self._active_raw.values() if st.is_activated]
        if not activated:
            self._active_track_ids.clear()
            return []

        activated.sort(key=lambda s: 0 if s.raw_id in self._raw_to_canonical else 1)

        tracked_players: List[TrackedPlayer] = []
        claimed_this_frame: Set[int] = set()
        for st in activated:
            x1, y1, x2, y2 = st.bbox
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            fx, fy = cx, y2
            bh = max(y2 - y1, 1.0)

            track_id = self._resolve_canonical_id(
                raw_id=st.raw_id,
                timestamp=timestamp,
                bbox=st.bbox,
                fx=fx,
                fy=fy,
                det_team=st.team_hint,
                descriptor=st.appearance,
                claimed_this_frame=claimed_this_frame,
            )
            claimed_this_frame.add(track_id)

            team_id = self._resolve_team_id(track_id, st.team_hint)
            vx, vy, speed_kmh = self._update_trajectory_and_speed(
                track_id, timestamp, fx, fy, bh, M_cam
            )
            if team_id != "UNKNOWN":
                self._track_teams[track_id] = team_id

            if st.appearance is not None:
                prev_desc = self._appearance.get(track_id)
                if prev_desc is None:
                    self._appearance[track_id] = st.appearance
                else:
                    blended = 0.80 * prev_desc + 0.20 * st.appearance
                    norm = float(np.linalg.norm(blended))
                    if norm > 1e-6:
                        self._appearance[track_id] = blended / norm
            self._last_seen[track_id] = (timestamp, fx, fy, vx, vy, bh)

            jersey = self._confirmed_jerseys.get(track_id)
            identity = (
                f"{team_id}_#{jersey}"
                if (team_id != "UNKNOWN" and jersey is not None)
                else None
            )

            tracked_players.append(
                TrackedPlayer(
                    frame_id=frame_id,
                    timestamp=timestamp,
                    track_id=track_id,
                    bbox_xyxy=st.bbox,
                    confidence=st.confidence,
                    center=(cx, cy),
                    footpoint=(fx, fy),
                    team_id=team_id,
                    velocity_px_s=(vx, vy),
                    speed_kmh=speed_kmh,
                    player_identity=identity,
                    jersey_number=jersey,
                )
            )

        deduped = self._deduplicate_tracks(tracked_players)
        self._active_track_ids = {p.track_id for p in deduped}
        return deduped

    def _deduplicate_tracks(
        self, tracks: List[TrackedPlayer]
    ) -> List[TrackedPlayer]:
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

    def _resolve_team_id(self, track_id: int, det_team: str) -> str:
        votes = self._team_votes.setdefault(
            track_id, deque(maxlen=self.config.team_vote_window)
        )
        if det_team != "UNKNOWN":
            votes.append(det_team)

        if not votes:
            return self._locked_teams.get(track_id, "UNKNOWN")

        counts = Counter(votes)
        top_team, top_count = counts.most_common(1)[0]
        total = len(votes)
        ratio = top_count / total

        locked = self._locked_teams.get(track_id)
        if locked is None:
            if top_count >= 6 and ratio >= 0.75:
                self._locked_teams[track_id] = top_team
            return top_team

        if top_team != locked and top_count >= 10 and ratio >= 0.65:
            self._locked_teams[track_id] = top_team
            self.team_flips += 1
            return top_team
        return locked

    def _update_trajectory_and_speed(
        self,
        track_id: int,
        timestamp: float,
        fx: float,
        fy: float,
        bbox_height: float,
        M_cam: np.ndarray,
    ) -> Tuple[float, float, float]:
        hist = self._trajectories.setdefault(
            track_id, deque(maxlen=self.config.max_history_frames)
        )
        vx, vy = 0.0, 0.0
        speed_kmh = self._smoothed_speed.get(track_id, 0.0)
        if hist:
            prev_t, prev_x, prev_y = hist[-1]
            dt = timestamp - prev_t
            if dt > 1e-3:
                vx = (fx - prev_x) / dt
                vy = (fy - prev_y) / dt
                # Camera-compensated displacement ("Virtual Tripod") for physical speed
                wx, wy = CameraMotionCompensator.warp_point(M_cam, prev_x, prev_y)
                disp_px = float(np.hypot(fx - wx, fy - wy))
                mpp = self.config.assumed_player_height_m / max(bbox_height, 15.0)
                raw_kmh = min((disp_px * mpp / dt) * 3.6, self.config.speed_max_kmh)
                win = self._speed_samples.setdefault(
                    track_id, deque(maxlen=max(2, self.config.speed_window_frames))
                )
                win.append(raw_kmh)
                med_kmh = float(np.median(win))
                alpha = self.config.speed_ema_alpha
                ema = alpha * med_kmh + (1.0 - alpha) * speed_kmh
                speed_kmh = 0.0 if ema < self.config.speed_deadband_kmh else round(ema, 1)
                self._smoothed_speed[track_id] = speed_kmh
        hist.append((timestamp, fx, fy))
        return vx, vy, speed_kmh
