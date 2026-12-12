"""BoT-SORT / ByteTrack multi-object player tracker with Re-ID and self-correcting jersey IDs."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Deque, Dict, List, Optional, Set, Tuple

import cv2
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

    `track_id` is a persistent within-shot canonical ID maintained across short
    occlusions and camera pans via tracker + lightweight appearance/jersey Re-ID.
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
    # Upper torso (jersey) + lower body (shorts)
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


class PlayerTracker:
    """Maintains consistent player tracking IDs with Re-ID and self-correcting jersey numbers."""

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
        self._locked_teams: Dict[int, str] = {}
        self._track_teams: Dict[int, str] = {}
        # Per-canonical-track jersey vote history: (num_str, confidence, bbox_height)
        self._jersey_votes: Dict[int, Deque[Tuple[str, float, float]]] = {}
        self._locked_jerseys: Dict[int, str] = {}
        self._confirmed_jerseys: Dict[int, str] = {}
        self._known_team_jerseys: Set[Tuple[str, str]] = set()
        # Persistent canonical ID & appearance Re-ID gallery
        self._raw_to_canonical: Dict[int, int] = {}
        self._last_seen: Dict[int, Tuple[float, float, float, float, float, float]] = {}
        self._appearance: Dict[int, np.ndarray] = {}
        self._active_track_ids: Set[int] = set()
        # Audit / consistency counters
        self.reid_merges: int = 0
        self.jersey_reid_merges: int = 0
        self.jersey_corrections: List[Tuple[int, Optional[str], Optional[str]]] = []
        self.team_flips: int = 0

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
        self._locked_teams.clear()
        self._track_teams.clear()
        self._jersey_votes.clear()
        self._locked_jerseys.clear()
        self._confirmed_jerseys.clear()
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

    def _compute_jersey_scores(
        self, track_id: int
    ) -> Tuple[Dict[str, float], Dict[str, int]]:
        votes = self._jersey_votes.get(track_id, ())
        score_by_num: Dict[str, float] = {}
        count_by_num: Dict[str, int] = {}
        for num, conf, bh in votes:
            height_factor = min(1.30, max(0.75, bh / 85.0))
            two_digit_bonus = 1.15 if (len(num) == 2 and conf >= 0.58) else 1.0
            weight = conf * height_factor * two_digit_bonus
            score_by_num[num] = score_by_num.get(num, 0.0) + weight
            count_by_num[num] = count_by_num.get(num, 0) + 1
        return score_by_num, count_by_num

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
        # Auto-upgrade partial 1-digit read (e.g. '4') to its 2-digit superset (e.g. '14')
        if len(best_num) == 1:
            supersets = [
                c
                for c in candidates
                if len(c) == 2
                and best_num in c
                and (
                    count_by_num[c] >= self.config.jersey_min_votes
                    or (score_by_num[c] >= 0.72 and score_by_num[c] >= 0.60 * score_by_num[best_num])
                )
            ]
            if supersets:
                best_num = max(supersets, key=lambda c: (score_by_num[c], count_by_num[c]))
        return best_num

    def _demote_conflicting_track(self, other_tid: int, conflicting_num: str) -> None:
        """Auto-correct a weaker conflicting track to its next-best number or None."""
        prev = self._confirmed_jerseys.get(other_tid)
        o_scores, o_counts = self._compute_jersey_scores(other_tid)
        fallback = self._pick_best_candidate(o_scores, o_counts, excluded={conflicting_num})
        if fallback is not None and o_counts.get(fallback, 0) >= self.config.jersey_min_votes:
            self._confirmed_jerseys[other_tid] = fallback
            self._locked_jerseys[other_tid] = fallback
            self.jersey_corrections.append((other_tid, prev, fallback))
        else:
            self._confirmed_jerseys.pop(other_tid, None)
            self._locked_jerseys.pop(other_tid, None)
            if prev is not None:
                self.jersey_corrections.append((other_tid, prev, None))

    def _merge_canonical_id(self, new_cid: int, old_cid: int) -> int:
        """Re-link a fragmented track ID back to an inactive original canonical ID."""
        if new_cid == old_cid or old_cid in self._active_track_ids:
            return new_cid
        # Redirect any raw IDs pointing to new_cid -> old_cid
        for raw_id, cid in list(self._raw_to_canonical.items()):
            if cid == new_cid:
                self._raw_to_canonical[raw_id] = old_cid
        # Merge jersey & team history into old_cid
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
        self._track_teams.pop(new_cid, None)
        self._locked_teams.pop(new_cid, None)
        self._trajectories.pop(new_cid, None)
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
    ) -> Optional[str]:
        """Record a jersey OCR observation, auto-correcting wrong/partial numbers when better evidence arrives."""
        if team_id != "UNKNOWN":
            self._track_teams[track_id] = team_id
        if jersey_number is None:
            return self._confirmed_jerseys.get(track_id)

        votes = self._jersey_votes.setdefault(
            track_id, deque(maxlen=self.config.jersey_vote_window)
        )
        votes.append((jersey_number, float(confidence), float(bbox_height)))

        score_by_num, count_by_num = self._compute_jersey_scores(track_id)
        best_num = self._pick_best_candidate(score_by_num, count_by_num)
        if best_num is None:
            return self._confirmed_jerseys.get(track_id)

        eff_team = self._track_teams.get(track_id, team_id)
        prev_num = self._confirmed_jerseys.get(track_id)

        # Check same-team duplicates: distinguish active collision vs returning inactive player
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
                    o_scores, _ = self._compute_jersey_scores(otid)
                    o_score = o_scores.get(best_num, 0.0)
                    my_score = score_by_num[best_num]
                    if (
                        count_by_num[best_num] >= self.config.jersey_min_votes
                        and my_score > o_score * self.config.jersey_autocorrect_margin
                    ):
                        # Our track has stronger evidence -> auto-correct the other track
                        self._demote_conflicting_track(otid, best_num)
                    else:
                        # Other active track owns this number -> pick our next-best candidate
                        alt = self._pick_best_candidate(
                            score_by_num, count_by_num, excluded={best_num}
                        )
                        if alt is not None and count_by_num.get(alt, 0) >= self.config.jersey_min_votes:
                            best_num = alt
                        else:
                            if prev_num == best_num:
                                self._confirmed_jerseys.pop(track_id, None)
                                self._locked_jerseys.pop(track_id, None)
                                self.jersey_corrections.append((track_id, prev_num, None))
                            return self._confirmed_jerseys.get(track_id)

        fast_reid = (
            eff_team != "UNKNOWN"
            and (eff_team, best_num) in self._known_team_jerseys
            and score_by_num[best_num] >= 0.65
        )
        has_consensus = count_by_num[best_num] >= self.config.jersey_min_votes or fast_reid
        is_strong_single = jersey_number == best_num and confidence >= 0.78

        if prev_num is None:
            if has_consensus:
                self._confirmed_jerseys[track_id] = best_num
                self._locked_jerseys[track_id] = best_num
                if eff_team != "UNKNOWN":
                    self._known_team_jerseys.add((eff_team, best_num))
            elif is_strong_single:
                # Tentative display; stays unlocked so subsequent reads can confirm or auto-correct
                self._confirmed_jerseys[track_id] = best_num
        elif best_num == prev_num:
            if has_consensus:
                self._locked_jerseys[track_id] = best_num
                if eff_team != "UNKNOWN":
                    self._known_team_jerseys.add((eff_team, best_num))
        else:
            # Candidate differs from currently displayed number -> check auto-correction triggers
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
            is_tentative_override = (
                track_id not in self._locked_jerseys
                and count_by_num[best_num] >= self.config.jersey_min_votes
            )
            is_consensus_override = (
                count_by_num[best_num] >= self.config.jersey_min_votes
                and score_by_num[best_num] >= prev_score * self.config.jersey_autocorrect_margin
            )
            if is_superset_upgrade or is_tentative_override or is_consensus_override:
                self._confirmed_jerseys[track_id] = best_num
                if count_by_num[best_num] >= self.config.jersey_min_votes:
                    self._locked_jerseys[track_id] = best_num
                if eff_team != "UNKNOWN":
                    self._known_team_jerseys.add((eff_team, best_num))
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
                # Team compatibility check
                cand_team = self._locked_teams.get(cid) or self._track_teams.get(cid, "UNKNOWN")
                if det_team != "UNKNOWN" and cand_team != "UNKNOWN" and det_team != cand_team:
                    continue
                # Scale compatibility check
                scale_ratio = bh / max(lbh, 1.0)
                if scale_ratio < 0.62 or scale_ratio > 1.60:
                    continue
                # Motion-predicted spatial proximity check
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
                    # Fallback when no frame pixels are supplied (e.g. unit tests)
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

        # Otherwise allocate raw_id (avoiding collision with any already-claimed canonical ID)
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
            self._active_track_ids.clear()
            return tracked_players

        # Resolve existing mapped IDs before matching newly spawned raw IDs to lost gallery entries
        rows = list(tracks_arr)
        rows.sort(key=lambda r: 0 if int(r[4]) in self._raw_to_canonical else 1)

        claimed_this_frame: Set[int] = set()
        for row in rows:
            x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            raw_id = int(row[4])
            score = float(row[5])
            bbox = (x1, y1, x2, y2)
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            fx = cx
            fy = y2

            det_team = self._match_detection_team(bbox, detections)
            desc = (
                extract_appearance_descriptor(frame_bgr, bbox)
                if self.config.enable_appearance_reid
                else None
            )
            track_id = self._resolve_canonical_id(
                raw_id=raw_id,
                timestamp=timestamp,
                bbox=bbox,
                fx=fx,
                fy=fy,
                det_team=det_team,
                descriptor=desc,
                claimed_this_frame=claimed_this_frame,
            )
            claimed_this_frame.add(track_id)

            team_id = self._resolve_team_id(track_id, det_team)
            vx, vy = self._update_trajectory_and_velocity(track_id, timestamp, fx, fy)
            if team_id != "UNKNOWN":
                self._track_teams[track_id] = team_id

            if desc is not None:
                prev_desc = self._appearance.get(track_id)
                if prev_desc is None:
                    self._appearance[track_id] = desc
                else:
                    blended = 0.80 * prev_desc + 0.20 * desc
                    norm = float(np.linalg.norm(blended))
                    if norm > 1e-6:
                        self._appearance[track_id] = blended / norm
            self._last_seen[track_id] = (timestamp, fx, fy, vx, vy, max(y2 - y1, 1.0))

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

        deduped = self._deduplicate_tracks(tracked_players)
        self._active_track_ids = {p.track_id for p in deduped}
        return deduped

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

    @staticmethod
    def _match_detection_team(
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
        return best_team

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
