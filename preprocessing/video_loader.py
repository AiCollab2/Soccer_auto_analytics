"""Incremental OpenCV video reader with timestamp preservation and cut detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

from soccer_analytics.config import VideoConfig


@dataclass(frozen=True)
class VideoMetadata:
    """Metadata describing the input video stream and sampling plan."""

    path: Path
    width: int
    height: int
    native_fps: float
    total_frames: int
    duration_sec: float
    sample_fps: float
    frame_step: int


@dataclass
class FramePacket:
    """Single sampled video frame with original timeline metadata."""

    frame_id: int
    sample_index: int
    timestamp: float
    dt: float
    frame_bgr: np.ndarray
    is_camera_cut: bool = False


class IncrementalVideoLoader:
    """Streams sampled frames from disk without loading the full video into RAM."""

    def __init__(self, video_path: str | Path, config: Optional[VideoConfig] = None) -> None:
        self.video_path = Path(video_path)
        self.config = config or VideoConfig()
        self._cap: Optional[cv2.VideoCapture] = None
        self._prev_thumb: Optional[np.ndarray] = None
        self._prev_hist: Optional[np.ndarray] = None
        self.metadata = self._probe_metadata()

    def _probe_metadata(self) -> VideoMetadata:
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {self.video_path}")
        try:
            native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if native_fps <= 1e-3:
                native_fps = 30.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration_sec = total_frames / native_fps if total_frames > 0 else 0.0
            target_fps = min(max(self.config.sample_fps, 0.5), native_fps)
            frame_step = max(1, int(round(native_fps / target_fps)))
            actual_sample_fps = native_fps / frame_step
            return VideoMetadata(
                path=self.video_path,
                width=width,
                height=height,
                native_fps=native_fps,
                total_frames=total_frames,
                duration_sec=duration_sec,
                sample_fps=actual_sample_fps,
                frame_step=frame_step,
            )
        finally:
            cap.release()

    def _detect_camera_cut(self, frame_bgr: np.ndarray) -> bool:
        """Detect abrupt shot cuts using downsampled frame difference and HSV histogram."""
        thumb = cv2.resize(frame_bgr, (96, 54), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hsv = cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)

        is_cut = False
        if self._prev_thumb is not None and self._prev_hist is not None:
            mad = float(np.mean(np.abs(gray - self._prev_thumb)))
            corr = float(cv2.compareHist(self._prev_hist, hist, cv2.HISTCMP_CORREL))
            if mad > self.config.camera_cut_mad_threshold and corr < self.config.camera_cut_hist_corr_threshold:
                is_cut = True

        self._prev_thumb = gray
        self._prev_hist = hist
        return is_cut

    def __enter__(self) -> IncrementalVideoLoader:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        """Release underlying OpenCV capture resources."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def iter_frames(self) -> Iterator[FramePacket]:
        """Yield sampled FramePacket objects incrementally."""
        self.close()
        self._prev_thumb = None
        self._prev_hist = None

        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {self.video_path}")
        self._cap = cap

        native_fps = self.metadata.native_fps
        frame_step = self.metadata.frame_step
        start_frame = max(0, int(round(self.config.start_sec * native_fps)))
        end_frame: Optional[int] = None
        if self.config.max_duration_sec is not None:
            end_frame = start_frame + int(round(self.config.max_duration_sec * native_fps))

        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frame_idx = start_frame
        sample_idx = 0
        prev_timestamp: Optional[float] = None

        try:
            while True:
                if end_frame is not None and frame_idx >= end_frame:
                    break

                should_decode = (frame_idx - start_frame) % frame_step == 0
                if should_decode:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    timestamp = frame_idx / native_fps
                    dt = (timestamp - prev_timestamp) if prev_timestamp is not None else (frame_step / native_fps)
                    prev_timestamp = timestamp
                    is_cut = self._detect_camera_cut(frame)
                    yield FramePacket(
                        frame_id=frame_idx,
                        sample_index=sample_idx,
                        timestamp=timestamp,
                        dt=max(dt, 1e-3),
                        frame_bgr=frame,
                        is_camera_cut=is_cut,
                    )
                    sample_idx += 1
                else:
                    if not cap.grab():
                        break

                frame_idx += 1
        finally:
            self.close()
