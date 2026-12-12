"""Commercial-safe (Apache-2.0) jersey number recognizer with GPU PARSeq + legibility gate."""

from __future__ import annotations

import logging
import re
from typing import Any, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from soccer_analytics.config import DetectionConfig

_PURE_DIGITS_RE = re.compile(r"^\d{1,2}$")
_EDGE_ARTIFACT_RE = re.compile(r"^[^\d]?(\d{1,2})[^\d]?$")


def parse_jersey_digits(
    text: str, score: float, min_conf: float = 0.50
) -> Optional[Tuple[str, float]]:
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
        required_conf = max(min_conf, 0.55)
        digits = match.group(1)

    if score < required_conf:
        return None

    num = int(digits)
    if num < 1 or num > 99:
        return None
    return str(num), float(score)


def decode_parseq_confidence(prob_tensor: Any) -> float:
    """Safely convert PARSeq per-character confidence tensor to a scalar float."""
    if hasattr(prob_tensor, "numel"):
        if prob_tensor.numel() == 0:
            return 0.0
        # Exclude trailing <eos> token when multiple elements are present
        sliced = prob_tensor[:-1] if prob_tensor.numel() > 1 else prob_tensor
        return float(sliced.mean().item())
    if isinstance(prob_tensor, (list, tuple)) and prob_tensor:
        vals = prob_tensor[:-1] if len(prob_tensor) > 1 else prob_tensor
        return float(sum(vals) / len(vals))
    return float(prob_tensor)


class JerseyNumberDetector:
    """Reads 1-2 digit jersey numbers using batched GPU PARSeq (Apache-2.0) with RapidOCR fallback."""

    def __init__(
        self,
        config: Optional[DetectionConfig] = None,
        ocr_engine: Optional[Any] = None,
    ) -> None:
        self.config = config or DetectionConfig()
        self._ocr: Optional[Any] = ocr_engine
        self._init_attempted = ocr_engine is not None
        self._injected_engine = ocr_engine is not None
        self._backend_name: str = "injected" if ocr_engine is not None else "uninitialized"
        self._parseq_model: Optional[Any] = None
        self._parseq_transform: Optional[Any] = None
        self._parseq_device: Optional[Any] = None

    @property
    def active_backend(self) -> str:
        self._ensure_engine()
        return self._backend_name

    def _try_init_parseq(self) -> bool:
        try:
            import torch
            from torchvision import transforms as T

            device = torch.device(self.config.device)
            variant = self.config.jersey_parseq_variant or "parseq"
            model = torch.hub.load(
                "baudm/parseq",
                variant,
                pretrained=True,
                trust_repo=True,
                verbose=False,
            )
            model = model.eval().to(device)
            img_size = getattr(getattr(model, "hparams", None), "img_size", (32, 128))
            transform = T.Compose(
                [
                    T.Resize(img_size, T.InterpolationMode.BICUBIC),
                    T.ToTensor(),
                    T.Normalize(0.5, 0.5),
                ]
            )
            self._parseq_model = model
            self._parseq_transform = transform
            self._parseq_device = device
            self._backend_name = f"parseq:{variant}({device})"
            return True
        except Exception:
            self._parseq_model = None
            return False

    def _try_init_rapidocr(self) -> bool:
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._ocr = RapidOCR(
                det_thresh=0.16,
                det_box_thresh=0.16,
                det_unclip_ratio=2.1,
                text_score=0.30,
            )
            self._backend_name = "rapidocr_onnxruntime"
            return True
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
            self._backend_name = "rapidocr"
            return True
        except Exception:
            self._ocr = None
            return False

    def _ensure_engine(self) -> Optional[Any]:
        if self._init_attempted:
            return self._parseq_model if self._parseq_model is not None else self._ocr
        self._init_attempted = True

        pref = (self.config.jersey_ocr_backend or "parseq").strip().lower()
        if pref in ("parseq", "auto"):
            if self._try_init_parseq():
                return self._parseq_model
            if self._try_init_rapidocr():
                return self._ocr
        else:
            if self._try_init_rapidocr():
                return self._ocr
            if self._try_init_parseq():
                return self._parseq_model

        self._backend_name = "none"
        return None

    @staticmethod
    def _prepare_torso_crop(
        frame_bgr: np.ndarray,
        bbox_xyxy: Tuple[float, float, float, float],
        min_sharpness: float = 0.0,
        for_parseq: bool = False,
    ) -> Optional[np.ndarray]:
        """Extract an enhanced torso ROI with a fast blur/contrast legibility gate."""
        h_img, w_img = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox_xyxy
        bw = x2 - x1
        bh = y2 - y1
        if bw < 18.0 or bh < 42.0:
            return None

        # Tighter torso band isolates jersey digits cleanly for STR models like PARSeq
        if for_parseq:
            tx1 = max(0, int(round(x1 + 0.16 * bw)))
            tx2 = min(w_img, int(round(x2 - 0.16 * bw)))
            ty1 = max(0, int(round(y1 + 0.18 * bh)))
            ty2 = min(h_img, int(round(y1 + 0.54 * bh)))
        else:
            tx1 = max(0, int(round(x1 + 0.12 * bw)))
            tx2 = min(w_img, int(round(x2 - 0.12 * bw)))
            ty1 = max(0, int(round(y1 + 0.16 * bh)))
            ty2 = min(h_img, int(round(y1 + 0.58 * bh)))
        if tx2 - tx1 < 10 or ty2 - ty1 < 12:
            return None

        roi = frame_bgr[ty1:ty2, tx1:tx2]
        if min_sharpness > 0.0:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            contrast = float(gray.std())
            if sharpness < min_sharpness and contrast < 16.0:
                return None

        roi_h = roi.shape[0]
        target_h = 64.0 if for_parseq else 96.0
        scale = min(2.5, max(1.0, target_h / max(roi_h, 1)))
        up = (
            cv2.resize(roi, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            if scale > 1.05
            else roi
        )
        blur = cv2.GaussianBlur(up, (0, 0), 1.0)
        sharp = cv2.addWeighted(up, 1.45, blur, -0.45, 0)
        lab = cv2.cvtColor(sharp, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_ch = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(l_ch)
        enh = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        if for_parseq:
            return enh
        return cv2.copyMakeBorder(enh, 8, 8, 8, 8, cv2.BORDER_REPLICATE)

    def _run_parseq_batch(
        self, crops_bgr: List[np.ndarray]
    ) -> List[Optional[Tuple[str, float]]]:
        import torch

        if not crops_bgr or self._parseq_model is None or self._parseq_transform is None:
            return [None] * len(crops_bgr)

        tensors = []
        for crop in crops_bgr:
            pil_img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            tensors.append(self._parseq_transform(pil_img))
        batch = torch.stack(tensors, dim=0).to(self._parseq_device)

        use_amp = self.config.use_fp16 and getattr(self._parseq_device, "type", "") == "cuda"
        with torch.inference_mode():
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = self._parseq_model(batch)
            else:
                logits = self._parseq_model(batch)

        preds = logits.float().softmax(-1)
        labels, probs = self._parseq_model.tokenizer.decode(preds)

        min_conf = self.config.jersey_ocr_min_conf
        out: List[Optional[Tuple[str, float]]] = []
        for text, conf_tensor in zip(labels, probs):
            score = decode_parseq_confidence(conf_tensor)
            out.append(parse_jersey_digits(str(text), score, min_conf=min_conf))
        return out

    def _run_ocr(
        self,
        image_bgr: np.ndarray,
        use_det: bool = True,
        min_conf_override: Optional[float] = None,
    ) -> Optional[Tuple[str, float]]:
        engine = self._ensure_engine()
        if engine is None or self._parseq_model is not None:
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

    def detect_batch(
        self,
        frame_bgr: np.ndarray,
        bboxes: Sequence[Tuple[float, float, float, float]],
    ) -> List[Optional[Tuple[str, float]]]:
        """Batch-recognize jersey numbers for multiple players in one GPU forward pass."""
        if not self.config.enable_jersey_number_detection or not bboxes:
            return [None] * len(bboxes)

        self._ensure_engine()
        if self._parseq_model is not None:
            min_sharp = self.config.jersey_ocr_min_sharpness
            results: List[Optional[Tuple[str, float]]] = [None] * len(bboxes)
            valid_indices: List[int] = []
            valid_crops: List[np.ndarray] = []
            for idx, bbox in enumerate(bboxes):
                if (bbox[3] - bbox[1]) < self.config.jersey_ocr_min_height_px:
                    continue
                crop = self._prepare_torso_crop(
                    frame_bgr, bbox, min_sharpness=min_sharp, for_parseq=True
                )
                if crop is not None:
                    valid_indices.append(idx)
                    valid_crops.append(crop)
            if valid_crops:
                batch_preds = self._run_parseq_batch(valid_crops)
                for idx, pred in zip(valid_indices, batch_preds):
                    results[idx] = pred
            return results

        # Fallback to per-crop RapidOCR / injected mock engine
        return [self.detect(frame_bgr, bbox) for bbox in bboxes]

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

        self._ensure_engine()
        if self._parseq_model is not None:
            return self.detect_batch(frame_bgr, [bbox_xyxy])[0]

        min_sharp = 0.0 if self._injected_engine else self.config.jersey_ocr_min_sharpness
        crop = self._prepare_torso_crop(frame_bgr, bbox_xyxy, min_sharpness=min_sharp)
        if crop is None:
            return None

        res = self._run_ocr(crop, use_det=True)
        if res is not None or not self.config.jersey_ocr_multipass:
            return res

        inv_crop = 255 - crop
        res = self._run_ocr(inv_crop, use_det=True)
        if res is not None:
            return res

        rec_conf = max(self.config.jersey_ocr_min_conf, 0.72)
        res = self._run_ocr(crop, use_det=False, min_conf_override=rec_conf)
        if res is not None:
            return res
        return self._run_ocr(inv_crop, use_det=False, min_conf_override=rec_conf)
