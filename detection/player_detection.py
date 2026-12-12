"""YOLO-based soccer player detector and lightweight jersey team classifier."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from sklearn.cluster import KMeans

from soccer_analytics.config import DetectionConfig
from soccer_analytics.preprocessing.frame_processor import PitchContext


@dataclass
class PlayerDetection:
    """Single-frame player detection in image space."""

    bbox_xyxy: Tuple[float, float, float, float]
    confidence: float
    class_id: int
    center: Tuple[float, float]
    footpoint: Tuple[float, float]
    team_id: str = "UNKNOWN"
    jersey_number: Optional[str] = None
    jersey_confidence: float = 0.0


def bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    """Compute intersection-over-union of two xyxy bounding boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def is_duplicate_bbox(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
    iou_thresh: float = 0.45,
    contain_thresh: float = 0.72,
) -> bool:
    """Return True when two boxes likely represent the same player (overlap or nested duplicate)."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return False
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    denom = area_a + area_b - inter
    if denom > 0.0 and (inter / denom) >= iou_thresh:
        return True
    min_area = min(area_a, area_b)
    if min_area > 0.0 and (inter / min_area) >= contain_thresh:
        cx_a = 0.5 * (a[0] + a[2])
        cx_b = 0.5 * (b[0] + b[2])
        min_w = min(a[2] - a[0], b[2] - b[0])
        if abs(cx_a - cx_b) <= 0.45 * max(min_w, 1.0):
            return True
    return False


class JerseyTeamClassifier:
    """Lightweight unsupervised two-team jersey classifier with EMA centroid adaptation."""

    def __init__(self, warmup_samples: int = 16, ema_alpha: float = 0.08) -> None:
        self.warmup_samples = warmup_samples
        self.ema_alpha = float(np.clip(ema_alpha, 0.0, 0.5))
        self._sample_buffer: List[np.ndarray] = []
        self._centers: Optional[np.ndarray] = None  # shape (2, 3) in Lab space
        self._team_labels: Tuple[str, str] = ("TEAM_A", "TEAM_B")

    @staticmethod
    def _extract_torso_feature(
        frame_bgr: np.ndarray, bbox_xyxy: Tuple[float, float, float, float]
    ) -> Optional[np.ndarray]:
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox_xyxy
        bw = x2 - x1
        bh = y2 - y1
        if bw < 6 or bh < 14:
            return None

        tx1 = max(0, int(round(x1 + 0.22 * bw)))
        tx2 = min(w, int(round(x2 - 0.22 * bw)))
        ty1 = max(0, int(round(y1 + 0.18 * bh)))
        ty2 = min(h, int(round(y1 + 0.52 * bh)))
        if tx2 <= tx1 or ty2 <= ty1:
            return None

        crop = frame_bgr[ty1:ty2, tx1:tx2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # Exclude green grass pixels from torso color estimate.
        non_green = ~((hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 88) & (hsv[:, :, 1] >= 25))
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        pixels = lab[non_green]
        if len(pixels) < 8:
            pixels = lab.reshape(-1, 3)
        return np.median(pixels.astype(np.float32), axis=0)

    def fit_and_predict(
        self, frame_bgr: np.ndarray, detections: List[PlayerDetection]
    ) -> None:
        """Assign tentative TEAM_A / TEAM_B / UNKNOWN labels in-place."""
        features: List[Optional[np.ndarray]] = []
        valid_feats: List[np.ndarray] = []
        for det in detections:
            feat = self._extract_torso_feature(frame_bgr, det.bbox_xyxy)
            features.append(feat)
            if feat is not None:
                valid_feats.append(feat)

        if self._centers is None:
            self._sample_buffer.extend(valid_feats)
            if len(self._sample_buffer) >= self.warmup_samples:
                arr = np.vstack(self._sample_buffer)
                km = KMeans(n_clusters=2, n_init=5, random_state=42)
                km.fit(arr)
                centers = km.cluster_centers_
                # Order deterministically by L* brightness (darker = TEAM_A, lighter = TEAM_B)
                order = np.argsort(centers[:, 0])
                self._centers = centers[order]
                self._sample_buffer.clear()

        if self._centers is None:
            return

        sep = float(np.linalg.norm(self._centers[0] - self._centers[1]))
        if sep < 12.0:
            return

        assigned_0: List[np.ndarray] = []
        assigned_1: List[np.ndarray] = []
        for det, feat in zip(detections, features):
            if feat is None:
                det.team_id = "UNKNOWN"
                continue
            d0 = float(np.linalg.norm(feat - self._centers[0]))
            d1 = float(np.linalg.norm(feat - self._centers[1]))
            # Leave ambiguous/outliers (e.g. referees/GKs far from both clusters) as UNKNOWN.
            min_d = min(d0, d1)
            max_d = max(d0, d1)
            if min_d > 58.0 or (max_d - min_d) < 4.0:
                det.team_id = "UNKNOWN"
            elif d0 <= d1:
                det.team_id = self._team_labels[0]
                assigned_0.append(feat)
            else:
                det.team_id = self._team_labels[1]
                assigned_1.append(feat)

        # Smoothly adapt team centroids with EMA (handles changing stadium lighting/shadows)
        if self.ema_alpha > 0.0:
            if len(assigned_0) >= 2:
                m0 = np.median(np.vstack(assigned_0), axis=0)
                cand0 = (1.0 - self.ema_alpha) * self._centers[0] + self.ema_alpha * m0
                if float(np.linalg.norm(cand0 - self._centers[1])) >= 14.0:
                    self._centers[0] = cand0
            if len(assigned_1) >= 2:
                m1 = np.median(np.vstack(assigned_1), axis=0)
                cand1 = (1.0 - self.ema_alpha) * self._centers[1] + self.ema_alpha * m1
                if float(np.linalg.norm(self._centers[0] - cand1)) >= 14.0:
                    self._centers[1] = cand1


_CUSTOM_PLAYER_CLASS_NAMES = {"player", "players", "goalkeeper", "gk", "footballer"}
_COCO_PERSON_CLASS_NAMES = {"person"}


def resolve_player_class_ids(
    names: Mapping[int, str],
    configured_ids: Optional[Sequence[int]] = None,
    fallback_id: int = 0,
) -> List[int]:
    """Resolve player class IDs from model class names (supports COCO and custom soccer models)."""
    if configured_ids is not None:
        ids = [int(cid) for cid in configured_ids]
        missing = [cid for cid in ids if cid not in names]
        if missing:
            raise ValueError(
                f"Configured player_class_ids={ids} missing from model classes: {dict(names)}"
            )
        return ids

    normalized = {int(cid): str(label).strip().lower() for cid, label in names.items()}
    custom_matches = [
        cid for cid, label in normalized.items() if label in _CUSTOM_PLAYER_CLASS_NAMES
    ]
    if custom_matches:
        return sorted(custom_matches)

    person_matches = [
        cid for cid, label in normalized.items() if label in _COCO_PERSON_CLASS_NAMES
    ]
    if person_matches:
        return sorted(person_matches)

    if fallback_id in normalized:
        return [int(fallback_id)]

    raise ValueError(
        f"Could not auto-detect player class IDs from model classes: {dict(names)}. "
        "Specify --player-classes explicitly."
    )


class PlayerDetector:
    """Optional legacy YOLO player detector (lazy-imports ultralytics only if requested)."""

    def __init__(
        self,
        config: Optional[DetectionConfig] = None,
        model: Optional[object] = None,
    ) -> None:
        self.config = config or DetectionConfig()
        if model is not None:
            self.model = model
        else:
            from ultralytics import YOLO  # lazy import so default commercial stack has zero AGPL imports

            self.model = YOLO(str(self.config.model_path))
        self.player_class_ids = resolve_player_class_ids(
            self.model.names,
            configured_ids=self.config.player_class_ids,
            fallback_id=self.config.person_class_id,
        )
        self.team_classifier = (
            JerseyTeamClassifier(ema_alpha=self.config.team_ema_alpha)
            if self.config.enable_team_classification
            else None
        )

    @property
    def class_names(self) -> dict:
        return dict(self.model.names)

    def detect(
        self,
        frame_bgr: np.ndarray,
        pitch_context: Optional[PitchContext] = None,
    ) -> List[PlayerDetection]:
        use_half = self.config.use_fp16 and str(self.config.device).startswith("cuda")
        results = self.model.predict(
            source=frame_bgr,
            imgsz=self.config.player_imgsz,
            conf=self.config.player_conf,
            iou=self.config.player_iou,
            classes=self.player_class_ids,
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
        cls_arr = boxes.cls.cpu().numpy()

        detections: List[PlayerDetection] = []
        for xyxy, conf, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
            x1, y1, x2, y2 = (float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]))
            w = x2 - x1
            h = y2 - y1
            if h < self.config.min_player_height_px or h > self.config.max_player_height_px:
                continue
            if w <= 1.0 or (w / h) > self.config.max_player_aspect_ratio:
                continue

            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            fx = cx
            fy = y2

            if (
                self.config.filter_off_pitch
                and pitch_context is not None
                and not pitch_context.is_point_on_pitch(
                    fx, fy, margin_px=self.config.pitch_margin_px
                )
            ):
                continue

            detections.append(
                PlayerDetection(
                    bbox_xyxy=(x1, y1, x2, y2),
                    confidence=float(conf),
                    class_id=int(cls_id),
                    center=(cx, cy),
                    footpoint=(fx, fy),
                )
            )

        detections = self._deduplicate_detections(detections)

        if self.team_classifier is not None and detections:
            self.team_classifier.fit_and_predict(frame_bgr, detections)

        return detections

    def _deduplicate_detections(
        self, detections: List[PlayerDetection]
    ) -> List[PlayerDetection]:
        """Suppress overlapping/nested YOLO boxes so each player has one detection."""
        if len(detections) <= 1:
            return detections
        ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
        kept: List[PlayerDetection] = []
        for det in ordered:
            if any(
                is_duplicate_bbox(
                    det.bbox_xyxy,
                    other.bbox_xyxy,
                    iou_thresh=self.config.dedup_iou_thresh,
                    contain_thresh=self.config.dedup_contain_thresh,
                )
                for other in kept
            ):
                continue
            kept.append(det)
        return kept
