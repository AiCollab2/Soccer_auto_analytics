"""Jersey number OCR detector for tracked soccer players."""

from __future__ import annotations

import logging
import re
from typing import Any, Optional, Tuple

import cv2
import numpy as np

from soccer_analytics.config import DetectionConfig

_PURE_DIGITS_RE = re.compile(r"^\d{1,2}$")
_EDGE_ARTIFACT_RE = re.compile(r"^[^\d]?(\d{1,2})[^\d]?$")


def parse_jersey_digits(text: str, score: float, min_conf: float = 0.50) -> Optional[Tuple[str, float]]:
    """Validate an OCR token as a 1-2 digit soccer jersey number (1-99)."""
    cleaned = text.strip()
    if not cleaned:
        return None

    if _PURE_DIGITS_RE.match(cleaned):
        required_conf = min_conf
        digits = cleaned
    else:
        match = _EDGE_ARTIFACT_RE.match(cleaned)
        if not match:
            return None
        # Require slightly stronger confidence when stripping a 1-char edge artifact.
        required_conf = max(min_conf, 0.55)
        digits = match.group(1)

    if score < required_conf:
        return None

    num = int(digits)
    if num < 1 or num > 99:
        return None
    return str(num), float(score)


class JerseyNumberDetector:
    """Reads 1-2 digit jersey numbers from player torso crops using RapidOCR."""

    def __init__(
        self,
        config: Optional[DetectionConfig] = None,
        ocr_engine: Optional[Any] = None,
    ) -> None:
        self.config = config or DetectionConfig()
        self._ocr: Optional[Any] = ocr_engine
        self._init_attempted = ocr_engine is not None
        self._injected_engine = ocr_engine is not None

    def _ensure_engine(self) -> Optional[Any]:
        if self._init_attempted:
            return self._ocr
        self._init_attempted = True
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._ocr = RapidOCR(
                det_thresh=0.16,
                det_box_thresh=0.16,
                det_unclip_ratio=2.1,
                text_score=0.30,
            )
            return self._ocr
        except Exception:
            pass

        try:
            from rapidocr import RapidOCR

            logging.getLogger("RapidOCR").setLevel(logging.ERROR)
            try:
                self._ocr = RapidOCR(
                    params={
                        "Global.log_level": "error",
                        "Det.thresh": 0.16,
                        "Det.box_thresh": 0.16,
                        "Det.unclip_ratio": 2.1,
                        "Global.text_score": 0.30,
                    }
                )
            except Exception:
                self._ocr = RapidOCR()
            logging.getLogger("RapidOCR").setLevel(logging.ERROR)
        except Exception:
            self._ocr = None
        return self._ocr

    @staticmethod
    def _prepare_torso_crop(
        frame_bgr: np.ndarray,
        bbox_xyxy: Tuple[float, float, float, float],
        min_sharpness: float = 0.0,
    ) -> Optional[np.ndarray]:
        h_img, w_img = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox_xyxy
        bw = x2 - x1
        bh = y2 - y1
        if bw < 20.0 or bh < 45.0:
            return None

        tx1 = max(0, int(round(x1 + 0.12 * bw)))
        tx2 = min(w_img, int(round(x2 - 0.12 * bw)))
        ty1 = max(0, int(round(y1 + 0.16 * bh)))
        ty2 = min(h_img, int(round(y1 + 0.58 * bh)))
        if tx2 - tx1 < 12 or ty2 - ty1 < 14:
            return None

        roi = frame_bgr[ty1:ty2, tx1:tx2]
        if min_sharpness > 0.0:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            # Skip heavily motion-blurred or blank uniform crops before invoking OCR.
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if sharpness < min_sharpness and float(gray.std()) < 14.0:
                return None

        roi_h = roi.shape[0]
        scale = min(2.5, max(1.0, 96.0 / max(roi_h, 1)))
        up = (
            cv2.resize(roi, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            if scale > 1.05
            else roi
        )
        blur = cv2.GaussianBlur(up, (0, 0), 1.2)
        sharp = cv2.addWeighted(up, 1.5, blur, -0.5, 0)
        lab = cv2.cvtColor(sharp, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_ch = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4)).apply(l_ch)
        enh = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        return cv2.copyMakeBorder(enh, 8, 8, 8, 8, cv2.BORDER_REPLICATE)

    def _run_ocr(
        self,
        image_bgr: np.ndarray,
        use_det: bool = True,
        min_conf_override: Optional[float] = None,
    ) -> Optional[Tuple[str, float]]:
        engine = self._ensure_engine()
        if engine is None:
            return None
        try:
            raw = engine(image_bgr, use_det=use_det, use_cls=False, use_rec=True)
        except TypeError:
            if not use_det:
                return None
            raw = engine(image_bgr)
        if not raw:
            return None

        min_conf = (
            min_conf_override
            if min_conf_override is not None
            else self.config.jersey_ocr_min_conf
        )

        # Normalize both modern RapidOCROutput (txts/scores) and legacy (results, elapse) tuples.
        pairs = []
        if hasattr(raw, "txts") and hasattr(raw, "scores"):
            txts = raw.txts or ()
            scores = raw.scores or ()
            pairs = [(str(t), float(s)) for t, s in zip(txts, scores)]
        else:
            results = raw[0] if isinstance(raw, tuple) and len(raw) == 2 else raw
            if not results:
                return None
            for item in results:
                if len(item) >= 3:
                    pairs.append((str(item[1]), float(item[2])))
                elif len(item) == 2:
                    pairs.append((str(item[0]), float(item[1])))

        best: Optional[Tuple[str, float]] = None
        for text, score in pairs:
            parsed = parse_jersey_digits(text, score, min_conf=min_conf)
            if parsed is not None and (best is None or parsed[1] > best[1]):
                best = parsed
        return best

    def detect(
        self,
        frame_bgr: np.ndarray,
        bbox_xyxy: Tuple[float, float, float, float],
    ) -> Optional[Tuple[str, float]]:
        """Detect a player's jersey number `(number_str, confidence)` from a frame crop."""
        if not self.config.enable_jersey_number_detection:
            return None
        bh = bbox_xyxy[3] - bbox_xyxy[1]
        if bh < self.config.jersey_ocr_min_height_px:
            return None

        min_sharp = 0.0 if self._injected_engine else self.config.jersey_ocr_min_sharpness
        crop = self._prepare_torso_crop(frame_bgr, bbox_xyxy, min_sharpness=min_sharp)
        if crop is None:
            return None

        res = self._run_ocr(crop, use_det=True)
        if res is not None or not self.config.jersey_ocr_multipass:
            return res

        # Optional multi-pass fallback when jersey_ocr_multipass=True.
        inv_crop = 255 - crop
        res = self._run_ocr(inv_crop, use_det=True)
        if res is not None:
            return res

        rec_conf = max(self.config.jersey_ocr_min_conf, 0.72)
        res = self._run_ocr(crop, use_det=False, min_conf_override=rec_conf)
        if res is not None:
            return res
        return self._run_ocr(inv_crop, use_det=False, min_conf_override=rec_conf)
        
