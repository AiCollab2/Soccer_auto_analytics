"""Commercial-safe Apache-2.0 joint player + ball detector using RT-DETRv2 (HuggingFace)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch

from soccer_analytics.config import DetectionConfig
from soccer_analytics.detection.ball_detection import BallDetection, resolve_ball_class_id
from soccer_analytics.detection.player_detection import (
    JerseyTeamClassifier,
    PlayerDetection,
    is_duplicate_bbox,
    resolve_player_class_ids,
)
from soccer_analytics.preprocessing.frame_processor import PitchContext


class CommercialRTDETRDetector:
    """Apache-2.0 RT-DETRv2 detector running batched full-frame + pitch-tile inference.

    Detects both players (`person`) and small 8-12 px footballs (`sports ball`) in a single
    FP16 GPU forward pass with zero AGPL/Ultralytics dependencies.
    """

    def __init__(
        self,
        config: Optional[DetectionConfig] = None,
        model: Optional[torch.nn.Module] = None,
        image_processor: Optional[object] = None,
    ) -> None:
        self.config = config or DetectionConfig()
        self.device = torch.device(self.config.device)
        self.use_amp = self.config.use_fp16 and self.device.type == "cuda"

        if model is not None and image_processor is not None:
            self.model = model
            self.image_processor = image_processor
        else:
            from transformers import AutoImageProcessor, AutoModelForObjectDetection

            ckpt = self.config.hf_model_id
            self.image_processor = AutoImageProcessor.from_pretrained(ckpt)
            self.model = AutoModelForObjectDetection.from_pretrained(ckpt)
            self.model.to(self.device)
            self.model.eval()

        raw_id2label = getattr(getattr(self.model, "config", None), "id2label", None) or {
            0: "person",
            32: "sports ball",
        }
        self.class_names: Dict[int, str] = {int(k): str(v) for k, v in raw_id2label.items()}
        self.player_class_ids = set(
            resolve_player_class_ids(
                self.class_names,
                configured_ids=self.config.player_class_ids,
                fallback_id=self.config.person_class_id,
            )
        )
        self.ball_class_id = resolve_ball_class_id(
            self.class_names,
            configured_id=self.config.ball_class_id,
        )
        self.team_classifier = (
            JerseyTeamClassifier(ema_alpha=self.config.team_ema_alpha)
            if self.config.enable_team_classification
            else None
        )

    def _build_crops(
        self,
        frame_bgr: np.ndarray,
        pitch_context: Optional[PitchContext],
        search_hint_center: Optional[Tuple[float, float]] = None,
        search_radius_px: Optional[float] = None,
    ) -> List[Tuple[np.ndarray, int, int, str]]:
        """Build full-frame + overlapping pitch-strip tiles (+ optional ball ROI)."""
        h, w = frame_bgr.shape[:2]
        crops: List[Tuple[np.ndarray, int, int, str]] = [(frame_bgr, 0, 0, "full")]

        if self.config.enable_pitch_tiling and w >= 960:
            y_top = max(0, (pitch_context.pitch_y_min - 40) if pitch_context else int(0.18 * h))
            y_bot = min(h, (pitch_context.pitch_y_max + 25) if pitch_context else h)
            if y_bot - y_top < 160:
                y_top, y_bot = 0, h

            # 3 overlapping horizontal pitch tiles give ~2.5x effective resolution for small balls & far players
            tile_w = max(640, int(round(w * 0.42)))
            stride = max(320, int(round((w - tile_w) / 2.0)))
            x_starts = list(dict.fromkeys([0, min(stride, max(0, w - tile_w)), max(0, w - tile_w)]))
            for x1 in x_starts:
                x2 = min(w, x1 + tile_w)
                crops.append((frame_bgr[y_top:y_bot, x1:x2], x1, y_top, "tile"))

        if search_hint_center is not None:
            half = int(round(search_radius_px or (self.config.ball_roi_size_px * 0.45)))
            cx, cy = search_hint_center
            x1 = max(0, int(round(cx - half)))
            y1 = max(0, int(round(cy - half)))
            x2 = min(w, int(round(cx + half)))
            y2 = min(h, int(round(cy + half)))
            if x2 - x1 >= 96 and y2 - y1 >= 96:
                crops.append((frame_bgr[y1:y2, x1:x2], x1, y1, "roi"))

        return crops

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        pitch_context: Optional[PitchContext] = None,
        search_hint_center: Optional[Tuple[float, float]] = None,
        search_radius_px: Optional[float] = None,
    ) -> Tuple[List[PlayerDetection], List[BallDetection]]:
        """Run one batched Apache-2.0 RT-DETRv2 pass returning players and ball candidates."""
        crops = self._build_crops(
            frame_bgr,
            pitch_context=pitch_context,
            search_hint_center=search_hint_center,
            search_radius_px=search_radius_px,
        )
        pil_images = [
            Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
            for (crop_bgr, _, _, _) in crops
        ]
        target_sizes = torch.tensor(
            [(img.height, img.width) for img in pil_images],
            device=self.device,
        )

        inputs = self.image_processor(images=pil_images, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        min_thresh = min(self.config.player_conf, self.config.ball_conf)
        with torch.inference_mode():
            if self.use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    outputs = self.model(**inputs)
            else:
                outputs = self.model(**inputs)

        processed = self.image_processor.post_process_object_detection(
            outputs,
            target_sizes=target_sizes,
            threshold=min_thresh,
        )

        players: List[PlayerDetection] = []
        balls: List[BallDetection] = []

        for res, (_, ox, oy, src) in zip(processed, crops):
            scores = res["scores"].detach().cpu().numpy()
            labels = res["labels"].detach().cpu().numpy()
            boxes = res["boxes"].detach().cpu().numpy()

            for score, label_id, box in zip(scores, labels, boxes):
                cid = int(label_id)
                conf = float(score)
                x1 = float(box[0]) + ox
                y1 = float(box[1]) + oy
                x2 = float(box[2]) + ox
                y2 = float(box[3]) + oy
                bw = x2 - x1
                bh = y2 - y1

                if cid in self.player_class_ids and src != "roi":
                    if conf < self.config.player_conf:
                        continue
                    if bh < self.config.min_player_height_px or bh > self.config.max_player_height_px:
                        continue
                    if bw <= 1.0 or (bw / bh) > self.config.max_player_aspect_ratio:
                        continue
                    cx = 0.5 * (x1 + x2)
                    cy = 0.5 * (y1 + y2)
                    fx, fy = cx, y2
                    if (
                        self.config.filter_off_pitch
                        and pitch_context is not None
                        and not pitch_context.is_point_on_pitch(
                            fx, fy, margin_px=self.config.pitch_margin_px
                        )
                    ):
                        continue
                    players.append(
                        PlayerDetection(
                            bbox_xyxy=(x1, y1, x2, y2),
                            confidence=conf,
                            class_id=cid,
                            center=(cx, cy),
                            footpoint=(fx, fy),
                        )
                    )
                elif cid == self.ball_class_id:
                    if conf < self.config.ball_conf:
                        continue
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
                        if cy < (pitch_context.pitch_y_min + 12):
                            continue
                        if not pitch_context.is_point_on_pitch(cx, cy, margin_px=6):
                            continue
                    balls.append(
                        BallDetection(
                            bbox_xyxy=(x1, y1, x2, y2),
                            confidence=conf,
                            center=(cx, cy),
                            radius_px=0.25 * (bw + bh),
                            source=f"rtdetr_{src}",
                        )
                    )

        players = self._deduplicate_players(players)
        if self.team_classifier is not None and players:
            self.team_classifier.fit_and_predict(frame_bgr, players)

        balls.sort(key=lambda d: d.confidence, reverse=True)
        balls = self._nms_balls(balls, iou_thresh=0.4)
        return players, balls

    def _deduplicate_players(self, detections: List[PlayerDetection]) -> List[PlayerDetection]:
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

    @staticmethod
    def _nms_balls(dets: List[BallDetection], iou_thresh: float) -> List[BallDetection]:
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
