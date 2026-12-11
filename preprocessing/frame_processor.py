"""Lightweight frame preprocessing for pitch segmentation and goal-zone estimation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class GoalRegion:
    """Approximate image-space goal zone when visible near pitch boundaries."""

    side: str  # "LEFT" or "RIGHT"
    bbox_xyxy: Tuple[float, float, float, float]
    goal_line_x: float
    geometry_reliable: bool = False


@dataclass
class PitchContext:
    """Lightweight per-frame pitch metadata without retaining raw frame copies."""

    frame_width: int
    frame_height: int
    pitch_y_min: int
    pitch_y_max: int
    pitch_mask_small: np.ndarray  # downscaled binary mask (mask_w x mask_h)
    scale_x: float
    scale_y: float
    visible_goals: List[GoalRegion]

    def is_point_on_pitch(self, x: float, y: float, margin_px: int = 0) -> bool:
        """Check whether an image coordinate lies inside or adjacent to the pitch mask."""
        if y < self.pitch_y_min - margin_px or y > self.pitch_y_max + margin_px:
            return False
        mh, mw = self.pitch_mask_small.shape
        mx = int(np.clip(round(x * self.scale_x), 0, mw - 1))
        my = int(np.clip(round(y * self.scale_y), 0, mh - 1))
        if margin_px <= 0:
            return bool(self.pitch_mask_small[my, mx] > 0)
        pad = max(1, int(round(margin_px * self.scale_x)))
        x0, x1 = max(0, mx - pad), min(mw, mx + pad + 1)
        y0, y1 = max(0, my - pad), min(mh, my + pad + 1)
        return bool(np.any(self.pitch_mask_small[y0:y1, x0:x1] > 0))


class FramePreprocessor:
    """Computes downscaled green-pitch mask and approximate goal zones."""

    def __init__(
        self,
        mask_width: int = 320,
        mask_height: int = 180,
        clip_near_touchline: bool = True,
    ) -> None:
        self.mask_width = mask_width
        self.mask_height = mask_height
        self.clip_near_touchline = clip_near_touchline

    def _segment_pitch_hull(self, small_bgr: np.ndarray) -> np.ndarray:
        """Build a clean convex-hull pitch mask without bridging into sideline bushes/banners."""
        hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
        # Include both vibrant turf and drier olive-green pitch stripes.
        mask = cv2.inRange(hsv, np.array([18, 18, 28]), np.array([92, 255, 245]))
        open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 3))
        # Open first so thin bushes/fence boards disappear before closing dry pitch patches.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=1)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        pitch_mask = np.zeros_like(mask)
        if num_labels <= 1:
            return pitch_mask

        areas = stats[1:, cv2.CC_STAT_AREA]
        best_id = 1 + int(np.argmax(areas))
        if stats[best_id, cv2.CC_STAT_AREA] <= 0.08 * self.mask_width * self.mask_height:
            return pitch_mask

        by0 = int(stats[best_id, cv2.CC_STAT_TOP])
        by1 = by0 + int(stats[best_id, cv2.CC_STAT_HEIGHT])
        pts_list: List[np.ndarray] = []
        min_frag_area = 0.008 * self.mask_width * self.mask_height
        for lid in range(1, num_labels):
            area = float(stats[lid, cv2.CC_STAT_AREA])
            y0 = int(stats[lid, cv2.CC_STAT_TOP])
            y1 = y0 + int(stats[lid, cv2.CC_STAT_HEIGHT])
            if lid == best_id or (area > min_frag_area and y1 > by0 and y0 < by1):
                pts_list.append(np.column_stack(np.where(labels == lid))[:, ::-1])

        if pts_list:
            hull = cv2.convexHull(np.vstack(pts_list))
            cv2.fillConvexPoly(pitch_mask, hull, 255)
        return pitch_mask

    def _clip_near_touchline(self, frame_bgr: np.ndarray, pitch_mask: np.ndarray) -> np.ndarray:
        """Trim green sideline apron below the near white touchline on broadcast footage."""
        ys = np.where(pitch_mask > 0)[0]
        if len(ys) == 0:
            return pitch_mask

        py_min, py_max = int(ys.min()), int(ys.max())
        p_span = py_max - py_min
        if p_span < 20:
            return pitch_mask

        lw, lh = 640, 360
        med = cv2.resize(frame_bgr, (lw, lh), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(med, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (9, 9), 0)
        tophat = cv2.subtract(gray, blur)
        white = ((tophat > 7) & (gray > 80)).astype(np.uint8) * 255
        pitch_med = cv2.resize(pitch_mask, (lw, lh), interpolation=cv2.INTER_NEAREST)
        white = cv2.bitwise_and(white, pitch_med)

        # Restrict search to the bottom ~28% of the pitch span to avoid interior chalk lines.
        band_top_small = py_min + int(0.72 * p_span)
        white[: int(round(band_top_small * lh / self.mask_height)), :] = 0

        lines = cv2.HoughLinesP(
            white,
            rho=1,
            theta=np.pi / 180.0,
            threshold=50,
            minLineLength=int(0.25 * lw),
            maxLineGap=25,
        )
        if lines is None or lines.size == 0:
            return pitch_mask

        best_line: Optional[Tuple[int, int, int, int]] = None
        best_mid_y = float("inf")
        for seg in lines.reshape(-1, 4):
            x1, y1, x2, y2 = int(seg[0]), int(seg[1]), int(seg[2]), int(seg[3])
            dx = x2 - x1
            dy = y2 - y1
            length = float(np.hypot(dx, dy))
            angle = abs(float(np.degrees(np.arctan2(dy, dx))))
            if (angle < 22.0 or angle > 158.0) and length >= 0.25 * lw and abs(dx) > 10:
                mid_y = 0.5 * (y1 + y2)
                if mid_y < best_mid_y:
                    best_mid_y = mid_y
                    best_line = (x1, y1, x2, y2)

        if best_line is not None:
            x1, y1, x2, y2 = best_line
            slope = (y2 - y1) / float(x2 - x1)
            intercept = y1 - slope * x1
            xs_grid = np.arange(self.mask_width, dtype=np.float32)
            line_y_small = (
                (slope * (xs_grid * lw / self.mask_width) + intercept)
                * (self.mask_height / float(lh))
            )
            yy = np.arange(self.mask_height, dtype=np.float32)[:, None]
            pitch_mask[yy > line_y_small[None, :]] = 0

        return pitch_mask

    def analyze(self, frame_bgr: np.ndarray) -> PitchContext:
        h, w = frame_bgr.shape[:2]
        small = cv2.resize(
            frame_bgr, (self.mask_width, self.mask_height), interpolation=cv2.INTER_AREA
        )
        pitch_mask = self._segment_pitch_hull(small)
        if self.clip_near_touchline:
            pitch_mask = self._clip_near_touchline(frame_bgr, pitch_mask)

        if np.any(pitch_mask > 0):
            # Shrink inner boundaries slightly so sideline officials right on the edge are excluded.
            pitch_mask = cv2.erode(pitch_mask, np.ones((3, 3), np.uint8), iterations=1)

        scale_x = self.mask_width / max(w, 1)
        scale_y = self.mask_height / max(h, 1)

        ys = np.where(pitch_mask > 0)[0]
        if len(ys) > 0:
            pitch_y_min = int(round(int(ys.min()) / scale_y))
            pitch_y_max = int(round(int(ys.max()) / scale_y))
        else:
            pitch_y_min = h
            pitch_y_max = -1

        visible_goals = self._estimate_visible_goals(pitch_mask, w, h, scale_x, scale_y)
        return PitchContext(
            frame_width=w,
            frame_height=h,
            pitch_y_min=pitch_y_min,
            pitch_y_max=pitch_y_max,
            pitch_mask_small=pitch_mask,
            scale_x=scale_x,
            scale_y=scale_y,
            visible_goals=visible_goals,
        )

    def _estimate_visible_goals(
        self,
        pitch_mask: np.ndarray,
        w: int,
        h: int,
        scale_x: float,
        scale_y: float,
    ) -> List[GoalRegion]:
        """Heuristic check for pitch side-ends in wide panning footage.

        Note: Without homography or a trained goalpost detector, these regions
        represent approximate end-of-pitch zones (`geometry_reliable=False`),
        requiring GoalDetector to emit GOAL_CANDIDATE rather than verified GOAL.
        """
        goals: List[GoalRegion] = []
        mh, mw = pitch_mask.shape
        upper_band = pitch_mask[int(0.15 * mh) : int(0.65 * mh), :]
        if upper_band.size == 0:
            return goals

        # If the left edge of the upper pitch is non-green (touchline/endline visible inside frame)
        left_cols = np.mean(upper_band[:, : int(0.08 * mw)] > 0)
        mid_cols = np.mean(upper_band[:, int(0.30 * mw) : int(0.70 * mw)] > 0)
        right_cols = np.mean(upper_band[:, int(0.92 * mw) :] > 0)

        if mid_cols > 0.45 and left_cols < 0.20:
            goals.append(
                GoalRegion(
                    side="LEFT",
                    bbox_xyxy=(0.02 * w, 0.25 * h, 0.20 * w, 0.56 * h),
                    goal_line_x=0.12 * w,
                    geometry_reliable=False,
                )
            )
        if mid_cols > 0.45 and right_cols < 0.20:
            goals.append(
                GoalRegion(
                    side="RIGHT",
                    bbox_xyxy=(0.80 * w, 0.25 * h, 0.98 * w, 0.56 * h),
                    goal_line_x=0.88 * w,
                    geometry_reliable=False,
                )
            )
        return goals
