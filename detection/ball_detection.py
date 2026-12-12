"""Modular soccer ball detector reusing existing YOLO weights with ROI search."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Mapping, Optional, Tuple

import numpy as np

from soccer_analytics.config import DetectionConfig
from soccer_analytics.preprocessing.frame_processor import PitchContext


@dataclass
class BallDetection:
    """Single-frame ball candidate detection in full-frame image coordinates."""

    bbox_xyxy: Tuple[float, float, float, float]
    confidence: float
    center: Tuple[float, float]
    radius_px: float
    source: str = "yolo"


class BaseBallDetector(ABC):
    """Abstract interface allowing pluggable ball detectors."""

    @abstractmethod
    def detect(
        self,
        frame_bgr: np.ndarray,
        pitch_context: Optional[PitchContext] = None,
        search_hint_center: Optional[Tuple[float, float]] = None,
        search_radius_px: Optional[float] = None,
        sample_index: int = 0,
    ) -> List[BallDetection]:
        """Return candidate ball detections sorted by confidence descending."""


_BALL_CLASS_NAMES_PRIORITY = (
    "football",
    "soccer ball",
    "soccer_ball",
    "soccer-ball",
    "ball",
    "sports ball",
    "sports_ball",
)


def resolve_ball_class_id(
    names: Mapping[int, str],
    configured_id: Optional[int] = None,
) -> int:
    """Resolve the ball class ID from model class names (supports COCO and custom soccer models)."""
    if configured_id is not None:
        cid = int(configured_id)
        if cid not in names:
            raise ValueError(
                f"Configured ball_class_id={cid} not in model classes: {dict(names)}"
            )
        return cid

    normalized = {int(cid): str(label).strip().lower() for cid, label in names.items()}
    for target in _BALL_CLASS_NAMES_PRIORITY:
        for cid, label in normalized.items():
            if label == target:
                return cid
    for cid, label in normalized.items():
        if "ball" in label:
            return cid
    if 32 in normalized:
        return 32

    raise ValueError(
        f"Could not auto-detect ball class ID from model classes: {dict(names)}. "
        "Specify --ball-class or --ball-model explicitly."
    )


class YOLOBallDetector(BaseBallDetector):
    """Ball detector using YOLO weights (COCO `sports ball` or custom `football`/`ball`) via ROI + pitch tiles."""

    def __init__(
        self,
        config: Optional[DetectionConfig] = None,
        model: Optional[object] = None,
    ) -> None:
        self.config = config or DetectionConfig()
        if model is not None:
            self.model = model
        else:
            from ultralytics import YOLO  # lazy import only when legacy YOLO backend is explicitly chosen

            weights = self.config.ball_model_path or self.config.model_path
            self.model = YOLO(str(weights))

        self.ball_class_id = resolve_ball_class_id(
            self.model.names,
            configured_id=self.config.ball_class_id,
        )

    def detect(
        self,
        frame_bgr: np.ndarray,
        pitch_context: Optional[PitchContext] = None,
        search_hint_center: Optional[Tuple[float, float]] = None,
        search_radius_px: Optional[float] = None,
        sample_index: int = 0,
    ) -> List[BallDetection]:
        h, w = frame_bgr.shape[:2]

        # 1. Fast local ROI search around predicted ball location when available.
        if search_hint_center is not None:
            half = int(round(search_radius_px or (self.config.ball_roi_size_px * 0.5)))
            cx, cy = search_hint_center
            x1 = max(0, int(round(cx - half)))
            y1 = max(0, int(round(cy - half)))
            x2 = min(w, int(round(cx + half)))
            y2 = min(h, int(round(cy + half)))
            if x2 - x1 >= 64 and y2 - y1 >= 64:
                roi_dets = self._infer_crop(frame_bgr[y1:y2, x1:x2], x1, y1, pitch_context, "yolo_roi")
                if roi_dets:
                    return roi_dets

        # 2. Periodic pitch-strip tile scan to (re-)acquire small balls in 1080p footage.
        interval = max(1, self.config.ball_tile_scan_interval)
        if search_hint_center is None or (sample_index % interval == 0):
            return self._scan_pitch_tiles(frame_bgr, pitch_context)

        return []

    def _scan_pitch_tiles(
        self,
        frame_bgr: np.ndarray,
        pitch_context: Optional[PitchContext],
    ) -> List[BallDetection]:
        h, w = frame_bgr.shape[:2]
        y_top = max(0, (pitch_context.pitch_y_min - 30) if pitch_context else int(0.22 * h))
        y_bot = min(h, (pitch_context.pitch_y_max + 20) if pitch_context else h)
        if y_bot - y_top < 80:
            y_top, y_bot = 0, h

        tile_w = max(480, int(round(w * 0.38)))
        stride = max(240, int(round((w - tile_w) / 2.0)))
        x_starts = [0, min(stride, max(0, w - tile_w)), max(0, w - tile_w)]
        # Deduplicate tile starts if frame is narrow
        unique_starts = list(dict.fromkeys(x_starts))

        all_dets: List[BallDetection] = []
        for x1 in unique_starts:
            x2 = min(w, x1 + tile_w)
            crop = frame_bgr[y_top:y_bot, x1:x2]
            all_dets.extend(self._infer_crop(crop, x1, y_top, pitch_context, "yolo_tile"))

        all_dets.sort(key=lambda d: d.confidence, reverse=True)
        return self._nms_simple(all_dets, iou_thresh=0.4)

    def _infer_crop(
        self,
        crop_bgr: np.ndarray,
        offset_x: int,
        offset_y: int,
        pitch_context: Optional[PitchContext],
        source: str,
    ) -> List[BallDetection]:
        use_half = self.config.use_fp16 and str(self.config.device).startswith("cuda")
        results = self.model.predict(
            source=crop_bgr,
            imgsz=self.config.ball_roi_imgsz,
            conf=self.config.ball_conf,
            iou=0.45,
            classes=[self.ball_class_id],
            device=self.config.device,
            half=use_half,
            batch=self.config.batch_size,
            verbose=False,
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []

        boxes = results[0].boxes
        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()

        detections: List[BallDetection] = []
        for xyxy, conf in zip(xyxy_arr, conf_arr):
            x1 = float(xyxy[0]) + offset_x
            y1 = float(xyxy[1]) + offset_y
            x2 = float(xyxy[2]) + offset_x
            y2 = float(xyxy[3]) + offset_y
            bw = x2 - x1
            bh = y2 - y1
            if bw < self.config.ball_min_size_px or bh < self.config.ball_min_size_px:
                continue
            if bw > self.config.ball_max_size_px or bh > self.config.ball_max_size_px:
                continue
            aspect = max(bw / max(bh, 1e-3), bh / max(bw, 1e-3))
            if aspect > self.config.ball_max_aspect_ratio:
                continue

            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            if self.config.filter_off_pitch and pitch_context is not None:
                if cy < (pitch_context.pitch_y_min + 18):
                    continue
                if not pitch_context.is_point_on_pitch(cx, cy, margin_px=0):
                    continue

            detections.append(
                BallDetection(
                    bbox_xyxy=(x1, y1, x2, y2),
                    confidence=float(conf),
                    center=(cx, cy),
                    radius_px=0.25 * (bw + bh),
                    source=source,
                )
            )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    @staticmethod
    def _nms_simple(dets: List[BallDetection], iou_thresh: float) -> List[BallDetection]:
        kept: List[BallDetection] = []
        for det in dets:
            ax1, ay1, ax2, ay2 = det.bbox_xyxy
            overlapped = False
            for k in kept:
                bx1, by1, bx2, by2 = k.bbox_xyxy
                ix1, iy1 = max(ax1, bx1), max(ay1, by1)
                ix2, iy2 = min(ax2, bx2), min(ay2, by2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter <= 0.0:
                    continue
                area_a = (ax2 - ax1) * (ay2 - ay1)
                area_b = (bx2 - bx1) * (by2 - by1)
                if inter / max(area_a + area_b - inter, 1e-6) > iou_thresh:
                    overlapped = True
                    break
            if not overlapped:
                kept.append(det)
        return kept
