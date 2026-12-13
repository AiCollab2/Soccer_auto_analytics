"""Commercial-safe (Apache-2.0) jersey number recognizer with clarity gate & GPU PARSeq."""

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
    text: str,
    score: float,
    min_conf: float = 0.50,
    single_digit_min_conf: Optional[float] = None,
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

    num = int(digits)
    if num < 1 or num > 99:
        return None
    norm_str = str(num)

    # Single-digit reads (1-9) are more prone to vertical stripe/fold false positives
    if len(norm_str) == 1 and single_digit_min_conf is not None:
        required_conf = max(required_conf, single_digit_min_conf)

    if score < required_conf:
        return None
    return norm_str, float(score)


def decode_parseq_confidence(prob_tensor: Any) -> float:
    """Safely convert PARSeq per-character confidence tensor to a scalar float."""
    if hasattr(prob_tensor, "numel"):
        if prob_tensor.numel() == 0:
            return 0.0
        sliced = prob_tensor[:-1] if prob_tensor.numel() > 1 else prob_tensor
        return float(sliced.mean().item())
    if isinstance(prob_tensor, (list, tuple)) and prob_tensor:
        vals = prob_tensor[:-1] if len(prob_tensor) > 1 else prob_tensor
        return float(sum(vals) / len(vals))
    return float(prob_tensor)


def compute_torso_clarity(
    frame_bgr: np.ndarray,
    bbox_xyxy: Tuple[float, float, float, float],
) -> float:
    """Score how clearly a player's jersey number zone is visible in `[0.0, 1.0]`.

    Combines bbox scale, upright posture, Laplacian edge sharpness, and bimodal
    luminance contrast in the torso center so blurry/sideways views get low weight
    and clear back/chest views trigger immediate auto-correction.
    """
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw = x2 - x1
    bh = y2 - y1
    if bw < 16.0 or bh < 40.0:
        return 0.0

    tx1 = max(0, int(round(x1 + 0.18 * bw)))
    tx2 = min(w_img, int(round(x2 - 0.18 * bw)))
    ty1 = max(0, int(round(y1 + 0.18 * bh)))
    ty2 = min(h_img, int(round(y1 + 0.54 * bh)))
    if tx2 - tx1 < 8 or ty2 - ty1 < 10:
        return 0.0

    roi = frame_bgr[ty1:ty2, tx1:tx2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # 1. Scale quality (54px -> ~0.08, 90px -> ~0.53, 128px+ -> 1.0)
    s_scale = float(np.clip((bh - 48.0) / 80.0, 0.0, 1.0))

    # 2. Upright posture quality (penalize heavily overlapping or sliding horizontal boxes)
    aspect = bw / max(bh, 1.0)
    if 0.28 <= aspect <= 0.72:
        s_pose = 1.0
    else:
        s_pose = float(np.clip(1.0 - abs(aspect - 0.50) * 1.6, 0.2, 1.0))

    # 3. Sharpness (Laplacian variance)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    s_sharp = float(np.clip(lap_var / 140.0, 0.0, 1.0))

    # 4. Bimodal contrast (printed digit vs jersey fabric luminance spread)
    p08, p92 = np.percentile(gray, (8, 92))
    contrast_spread = float(p92 - p08)
    s_contrast = float(np.clip((contrast_spread - 20.0) / 95.0, 0.0, 1.0))

    clarity = 0.35 * s_scale + 0.30 * s_sharp + 0.25 * s_contrast + 0.10 * s_pose
    return float(np.clip(clarity, 0.0, 1.0))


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

    def score_clarity(
        self,
        frame_bgr: np.ndarray,
        bbox_xyxy: Tuple[float, float, float, float],
    ) -> float:
        """Return torso clarity score in `[0.0, 1.0]`."""
        return compute_torso_clarity(frame_bgr, bbox_xyxy)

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
        except Exception as exc:
            print(f"[ocr] PARSeq init unavailable ({type(exc).__name__}: {exc}); falling back to RapidOCR", flush=True)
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
    def _enhance_crop(roi: np.ndarray, target_h: float, add_border: bool) -> np.ndarray:
        roi_h = roi.shape[0]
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
        if add_border:
            return cv2.copyMakeBorder(enh, 8, 8, 8, 8, cv2.BORDER_REPLICATE)
        return enh

    @classmethod
    def _prepare_parseq_dual_crops(
        cls,
        frame_bgr: np.ndarray,
        bbox_xyxy: Tuple[float, float, float, float],
    ) -> List[np.ndarray]:
        """Extract two tight jersey-number windows (upper-center & mid-torso) for GPU batching."""
        h_img, w_img = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox_xyxy
        bw = x2 - x1
        bh = y2 - y1
        if bw < 18.0 or bh < 42.0:
            return []

        windows = (
            (0.20, 0.80, 0.17, 0.50),  # tight center back/chest number
            (0.14, 0.86, 0.22, 0.57),  # slightly wider/lower jersey print
        )
        crops: List[np.ndarray] = []
        for fx1, fx2, fy1, fy2 in windows:
            cx1 = max(0, int(round(x1 + fx1 * bw)))
            cx2 = min(w_img, int(round(x1 + fx2 * bw)))
            cy1 = max(0, int(round(y1 + fy1 * bh)))
            cy2 = min(h_img, int(round(y1 + fy2 * bh)))
            if cx2 - cx1 >= 10 and cy2 - cy1 >= 12:
                crops.append(cls._enhance_crop(frame_bgr[cy1:cy2, cx1:cx2], 64.0, add_border=False))
        return crops

    @classmethod
    def _prepare_torso_crop(
        cls,
        frame_bgr: np.ndarray,
        bbox_xyxy: Tuple[float, float, float, float],
        min_sharpness: float = 0.0,
    ) -> Optional[np.ndarray]:
        h_img, w_img = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox_xyxy
        bw = x2 - x1
        bh = y2 - y1
        if bw < 18.0 or bh < 42.0:
            return None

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

        return cls._enhance_crop(roi, 96.0, add_border=True)

    def _run_parseq_batch(
        self, crops_bgr: List[np.ndarray]
    ) -> List[Optional[Tuple[str, float]]]:
        import torch

        if not crops_bgr or self._parseq_model is None or self._parseq_transform is None:
            return [None] * len(crops_bgr)

        tensors = [
            self._parseq_transform(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
            for crop in crops_bgr
        ]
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
        single_min_conf = self.config.jersey_ocr_single_digit_min_conf
        out: List[Optional[Tuple[str, float]]] = []
        for text, conf_tensor in zip(labels, probs):
            score = decode_parseq_confidence(conf_tensor)
            out.append(
                parse_jersey_digits(
                    str(text),
                    score,
                    min_conf=min_conf,
                    single_digit_min_conf=single_min_conf,
                )
            )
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
        single_min_conf = (
            None
            if self._injected_engine
            else self.config.jersey_ocr_single_digit_min_conf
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
            parsed = parse_jersey_digits(
                text, score, min_conf=min_conf, single_digit_min_conf=single_min_conf
            )
            if parsed is not None and (best is None or parsed[1] > best[1]):
                best = parsed
        return best

    def detect_batch_with_clarity(
        self,
        frame_bgr: np.ndarray,
        bboxes: Sequence[Tuple[float, float, float, float]],
    ) -> List[Optional[Tuple[str, float, float]]]:
        """Batch-recognize jersey numbers returning `(number_str, confidence, clarity)` per player."""
        if not self.config.enable_jersey_number_detection or not bboxes:
            return [None] * len(bboxes)

        self._ensure_engine()
        min_clarity = 0.0 if self._injected_engine else self.config.jersey_ocr_min_clarity

        if self._parseq_model is not None:
            results: List[Optional[Tuple[str, float, float]]] = [None] * len(bboxes)
            flat_crops: List[np.ndarray] = []
            crop_owners: List[Tuple[int, float]] = []

            for idx, bbox in enumerate(bboxes):
                if (bbox[3] - bbox[1]) < self.config.jersey_ocr_min_height_px:
                    continue
                clarity = compute_torso_clarity(frame_bgr, bbox)
                if clarity < min_clarity:
                    continue
                crops = self._prepare_parseq_dual_crops(frame_bgr, bbox)
                for c in crops:
                    flat_crops.append(c)
                    crop_owners.append((idx, clarity))

            if flat_crops:
                preds = self._run_parseq_batch(flat_crops)
                per_player: dict[int, List[Tuple[str, float, float]]] = {}
                for (owner_idx, clarity), pred in zip(crop_owners, preds):
                    if pred is None:
                        continue
                    num_str, conf = pred
                    # Extra single-digit guard on low-clarity distant crops
                    if len(num_str) == 1 and clarity < 0.36 and conf < 0.88:
                        continue
                    per_player.setdefault(owner_idx, []).append((num_str, conf, clarity))

                for owner_idx, cands in per_player.items():
                    # If both dual crops agreed on the exact same number, boost confidence
                    if len(cands) >= 2 and cands[0][0] == cands[1][0]:
                        best_conf = min(0.99, max(cands[0][1], cands[1][1]) + 0.05)
                        results[owner_idx] = (cands[0][0], best_conf, cands[0][2])
                    else:
                        # Prefer 2-digit candidate if confidence is close, else highest confidence
                        chosen = max(
                            cands,
                            key=lambda item: item[1] * (1.12 if len(item[0]) == 2 else 1.0),
                        )
                        results[owner_idx] = chosen
            return results

        # Fallback: RapidOCR / injected engine
        out: List[Optional[Tuple[str, float, float]]] = []
        for bbox in bboxes:
            clarity = compute_torso_clarity(frame_bgr, bbox)
            if not self._injected_engine and clarity < min_clarity:
                out.append(None)
                continue
            res = self.detect(frame_bgr, bbox)
            if res is None:
                out.append(None)
            else:
                num_str, conf = res
                if not self._injected_engine and len(num_str) == 1 and clarity < 0.36 and conf < 0.88:
                    out.append(None)
                else:
                    out.append((num_str, conf, clarity))
        return out

    def detect_batch(
        self,
        frame_bgr: np.ndarray,
        bboxes: Sequence[Tuple[float, float, float, float]],
    ) -> List[Optional[Tuple[str, float]]]:
        """Batch-recognize jersey numbers returning `(number_str, confidence)` per player."""
        detailed = self.detect_batch_with_clarity(frame_bgr, bboxes)
        return [(r[0], r[1]) if r is not None else None for r in detailed]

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
