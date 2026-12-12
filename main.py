"""End-to-end CLI pipeline for soccer player tracking, possession, and event detection."""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import psutil

from soccer_analytics.config import DEFAULT_MODEL_PATH, PipelineConfig
from soccer_analytics.detection import JerseyNumberDetector, PlayerDetector, YOLOBallDetector
from soccer_analytics.events import EventFusionEngine
from soccer_analytics.game_state import BallStateBuilder, PossessionEstimator
from soccer_analytics.output import (
    AnnotatedVideoWriter,
    StreamingTrackingCSVWriter,
    export_events_json,
)
from soccer_analytics.preprocessing import FramePreprocessor, IncrementalVideoLoader
from soccer_analytics.tracking import BallTracker, PlayerTracker


def run_pipeline(
    video_path: str | Path,
    config: Optional[PipelineConfig] = None,
    progress_every: int = 50,
) -> Dict[str, Any]:
    """Execute the incremental soccer analytics pipeline on a match clip."""
    cfg = config or PipelineConfig()
    random.seed(42)
    np.random.seed(42)

    out_dir = Path(cfg.output.output_dir)
    if cfg.output.save_video or cfg.output.save_json or cfg.output.save_csv:
        out_dir.mkdir(parents=True, exist_ok=True)

    loader = IncrementalVideoLoader(video_path, cfg.video)
    meta = loader.metadata
    preprocessor = FramePreprocessor(
        clip_near_touchline=cfg.detection.clip_near_touchline,
    )

    # Load model once and share across player + ball detectors unless a separate ball model is set.
    player_detector = PlayerDetector(cfg.detection)
    share_model = (
        cfg.detection.ball_model_path is None
        or Path(cfg.detection.ball_model_path).resolve() == Path(cfg.detection.model_path).resolve()
    )
    ball_detector = YOLOBallDetector(
        cfg.detection,
        model=player_detector.model if share_model else None,
    )
    player_class_labels = [
        f"{cid}:{player_detector.model.names[cid]}" for cid in player_detector.player_class_ids
    ]
    ball_class_label = f"{ball_detector.ball_class_id}:{ball_detector.model.names[ball_detector.ball_class_id]}"
    print(
        f"[init] device={cfg.detection.device} | model={cfg.detection.model_path.name} "
        f"| players={player_class_labels} | ball={ball_class_label} "
        f"| sample_fps={meta.sample_fps:.1f} | imgsz={cfg.detection.player_imgsz}",
        flush=True,
    )
    jersey_detector = (
        JerseyNumberDetector(cfg.detection)
        if cfg.detection.enable_jersey_number_detection
        else None
    )

    player_tracker = PlayerTracker(cfg.tracking, sample_fps=meta.sample_fps)
    ball_tracker = BallTracker(cfg.tracking)
    ball_state_builder = BallStateBuilder()
    possession_estimator = PossessionEstimator(cfg.possession)
    event_fusion = EventFusionEngine(cfg.events)

    video_out_path = out_dir / cfg.output.annotated_video_name
    csv_out_path = out_dir / cfg.output.tracking_csv_name
    json_out_path = out_dir / cfg.output.events_json_name

    video_writer: Optional[AnnotatedVideoWriter] = None
    csv_writer: Optional[StreamingTrackingCSVWriter] = None

    if cfg.output.save_video or cfg.output.show_video:
        video_writer = AnnotatedVideoWriter(
            output_path=video_out_path if cfg.output.save_video else None,
            fps=meta.sample_fps,
            frame_size=(meta.width, meta.height),
        )
    if cfg.output.save_csv:
        csv_writer = StreamingTrackingCSVWriter(csv_out_path)

    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / 1048576.0
    t_start = time.perf_counter()

    frames_processed = 0
    total_player_obs = 0
    unique_track_ids = set()
    track_frame_counts: Counter[int] = Counter()
    ball_visible_frames = 0
    possession_counts: Counter[str] = Counter()
    camera_cuts = 0

    try:
        for packet in loader.iter_frames():
            if packet.is_camera_cut:
                camera_cuts += 1

            pitch_ctx = preprocessor.analyze(packet.frame_bgr)
            player_dets = player_detector.detect(packet.frame_bgr, pitch_ctx)
            tracked_players = player_tracker.update(
                player_dets,
                frame_id=packet.frame_id,
                timestamp=packet.timestamp,
                is_camera_cut=packet.is_camera_cut,
                frame_bgr=packet.frame_bgr,
            )

            if jersey_detector is not None and tracked_players:
                ocr_interval = max(1, cfg.detection.jersey_ocr_interval_frames)
                reverify_interval = max(
                    ocr_interval * 2, cfg.detection.jersey_ocr_reverify_interval_frames
                )
                ocr_budget = max(1, cfg.detection.jersey_ocr_max_per_frame)
                min_h = cfg.detection.jersey_ocr_min_height_px
                # Prioritize unassigned/unconfirmed/1-digit tracks first, then largest players;
                # confirmed 2-digit tracks stay on periodic re-verification so wrong reads auto-correct.
                candidates = [
                    p
                    for p in tracked_players
                    if (p.bbox_xyxy[3] - p.bbox_xyxy[1]) >= min_h
                ]
                candidates.sort(
                    key=lambda p: (
                        0
                        if (
                            not player_tracker.has_confirmed_jersey(p.track_id)
                            or not p.jersey_number
                            or len(p.jersey_number) < 2
                        )
                        else 1,
                        -(p.bbox_xyxy[3] - p.bbox_xyxy[1]),
                    )
                )
                ocr_ran = 0
                for player in candidates:
                    if ocr_ran >= ocr_budget:
                        break
                    is_locked = player_tracker.has_confirmed_jersey(player.track_id)
                    is_stable_two_digit = (
                        is_locked
                        and player.jersey_number is not None
                        and len(player.jersey_number) >= 2
                    )
                    traj_len = len(player_tracker.get_trajectory(player.track_id))
                    check_period = reverify_interval if is_stable_two_digit else ocr_interval
                    if traj_len == 1 or ((packet.sample_index + player.track_id) % check_period == 0):
                        ocr_ran += 1
                        ocr_res = jersey_detector.detect(packet.frame_bgr, player.bbox_xyxy)
                        if ocr_res is not None:
                            num_str, num_conf = ocr_res
                            bh = player.bbox_xyxy[3] - player.bbox_xyxy[1]
                            player_tracker.update_jersey_number(
                                player.track_id,
                                num_str,
                                num_conf,
                                team_id=player.team_id,
                                bbox_height=bh,
                            )
                            new_tid = player_tracker.try_relink_by_jersey(player.track_id)
                            if new_tid != player.track_id:
                                player.track_id = new_tid

                # Sync all active players with latest confirmed / auto-corrected jersey numbers
                for player in tracked_players:
                    latest_num = player_tracker.get_confirmed_jersey(player.track_id)
                    player.jersey_number = latest_num
                    player.player_identity = (
                        f"{player.team_id}_#{latest_num}"
                        if (latest_num is not None and player.team_id != "UNKNOWN")
                        else None
                    )

            hint_center, hint_radius = ball_tracker.get_search_hint(packet.timestamp)
            ball_dets = ball_detector.detect(
                packet.frame_bgr,
                pitch_context=pitch_ctx,
                search_hint_center=hint_center,
                search_radius_px=hint_radius,
                sample_index=packet.sample_index,
            )
            tracked_ball = ball_tracker.update(
                ball_dets,
                frame_id=packet.frame_id,
                timestamp=packet.timestamp,
                is_camera_cut=packet.is_camera_cut,
            )

            ball_state = ball_state_builder.build(
                tracked_ball=tracked_ball,
                dt=packet.dt,
                pitch_context=pitch_ctx,
                is_camera_cut=packet.is_camera_cut,
            )
            possession = possession_estimator.update(ball_state, tracked_players)
            new_events = event_fusion.update(ball_state, possession, tracked_players)

            if video_writer is not None:
                canvas = video_writer.write_frame(
                    frame_bgr=packet.frame_bgr,
                    players=tracked_players,
                    tracked_ball=tracked_ball,
                    ball_state=ball_state,
                    possession=possession,
                    new_events=new_events,
                )
            if cfg.output.show_video:
                   cv2.imshow("Soccer Analytics", canvas)
                   if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                       break
            if csv_writer is not None:
                csv_writer.write_frame(
                    frame_id=packet.frame_id,
                    timestamp=packet.timestamp,
                    players=tracked_players,
                    ball=tracked_ball,
                    possession=possession,
                )

            frames_processed += 1
            total_player_obs += len(tracked_players)
            for p in tracked_players:
                unique_track_ids.add(p.track_id)
                track_frame_counts[p.track_id] += 1
            if tracked_ball.status == "VISIBLE":
                ball_visible_frames += 1
            possession_counts[possession.state.value] += 1

            if frames_processed % 25 == 0:
                rss = proc.memory_info().rss / 1048576.0
                peak_rss_mb = max(peak_rss_mb, rss)

            if progress_every > 0 and frames_processed % progress_every == 0:
                elapsed_now = max(time.perf_counter() - t_start, 1e-3)
                proc_fps = frames_processed / elapsed_now
                print(
                    f"[progress] frames={frames_processed} | t={packet.timestamp:.1f}s "
                    f"| speed={proc_fps:.1f} fps | players={len(tracked_players)} "
                    f"| ball={tracked_ball.status} | events={len(event_fusion.events)}",
                    flush=True,
                )

        event_fusion.flush()
    finally:
        if cfg.output.show_video:
            cv2.destroyAllWindows()
        loader.close()
        if video_writer is not None:
            video_writer.close()
        if csv_writer is not None:
            csv_writer.close()

    all_events = event_fusion.events
    if cfg.output.save_json:
        notes: List[str] = [
            "Events are rule-based heuristic candidates for prototype demonstration, not ground-truth match stats.",
            "Tracking IDs are short-term visual IDs within continuous shots and do not represent persistent player identities.",
            "Goal regions are uncalibrated image-space heuristics unless homography is supplied; goal events remain GOAL_CANDIDATE.",
        ]
        export_events_json(
            output_path=json_out_path,
            match_id=cfg.output.match_id,
            events=all_events,
            video_meta=meta,
            notes=notes,
        )

    elapsed_sec = time.perf_counter() - t_start
    rss_now = proc.memory_info().rss / 1048576.0
    peak_rss_mb = max(peak_rss_mb, rss_now)

    del player_detector, ball_detector
    gc.collect()

    event_counts = Counter(e.event_type for e in all_events)
    lengths = sorted(track_frame_counts.values())
    avg_track_len = round(sum(lengths) / len(lengths), 1) if lengths else 0.0
    median_track_len = float(np.median(lengths)) if lengths else 0.0
    return {
        "video": str(meta.path),
        "device": cfg.detection.device,
        "player_classes": player_class_labels,
        "ball_class": ball_class_label,
        "frames_processed": frames_processed,
        "sample_fps": round(meta.sample_fps, 2),
        "elapsed_sec": round(elapsed_sec, 2),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "avg_players_per_frame": round(total_player_obs / max(frames_processed, 1), 2),
        "unique_track_ids": len(unique_track_ids),
        "avg_track_length_frames": avg_track_len,
        "median_track_length_frames": median_track_len,
        "reid_merges": player_tracker.reid_merges,
        "jersey_reid_merges": player_tracker.jersey_reid_merges,
        "jersey_confirmed_players": len(player_tracker._confirmed_jerseys),
        "jersey_corrections": len(player_tracker.jersey_corrections),
        "team_flips": player_tracker.team_flips,
        "ball_visible_frames": ball_visible_frames,
        "ball_visibility_rate": round(ball_visible_frames / max(frames_processed, 1), 3),
        "camera_cuts": camera_cuts,
        "possession_counts": dict(possession_counts),
        "event_counts": dict(event_counts),
        "total_events": len(all_events),
        "outputs": {
            "video": str(video_out_path) if cfg.output.save_video else None,
            "json": str(json_out_path) if cfg.output.save_json else None,
            "csv": str(csv_out_path) if cfg.output.save_csv else None,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated Soccer Player Tracking & Event Detection Prototype"
    )
    parser.add_argument("--video", required=True, help="Path to input soccer MP4 video.")
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to pretrained or custom YOLO .pt weights (e.g. best.pt, yolo26x.pt).",
    )
    parser.add_argument(
        "--ball-model",
        default=None,
        help="Optional separate YOLO .pt weights for ball detection (defaults to --model).",
    )
    parser.add_argument(
        "--player-classes",
        default=None,
        help="Optional comma-separated player class IDs (e.g. '0' or '1,2'). Auto-detected if omitted.",
    )
    parser.add_argument(
        "--ball-class",
        type=int,
        default=None,
        help="Optional ball class ID (e.g. 1 for custom best.pt, 32 for COCO). Auto-detected if omitted.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=50,
        help="Print progress every N processed frames (0 to disable).",
    )
    parser.add_argument("--fps", type=float, default=5.0, help="Sampling FPS (e.g. 5 or 10).")
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="YOLO inference input size for players (e.g. 416 or 640).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Inference device: auto, cpu, cuda:0, or mps.",
    )
    parser.add_argument("--start", type=float, default=0.0, help="Start timestamp in seconds.")
    parser.add_argument(
        "--max-duration",
        type=float,
        default=None,
        help="Optional maximum clip duration in seconds.",
    )
    parser.add_argument("--match-id", default="MATCH_001", help="Match ID for JSON export.")
    parser.add_argument(
        "--output-dir",
        default=str(PipelineConfig().output.output_dir),
        help="Output directory for annotated MP4, JSON, and CSV.",
    )
    parser.add_argument("--no-video", action="store_true", help="Skip annotated MP4 export.")
    parser.add_argument(
        "--no-filter-off-pitch",
        action="store_true",
        help="Disable off-pitch filtering and track all detections in the frame.",
    )
    parser.add_argument(
        "--no-jersey-numbers",
        action="store_true",
        help="Disable automatic jersey number OCR detection.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display annotated video live in a window while processing (press q or Esc to quit).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Skip saving all output files (MP4, JSON, CSV).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PipelineConfig()
    cfg.video.sample_fps = args.fps
    cfg.video.start_sec = args.start
    cfg.video.max_duration_sec = args.max_duration
    cfg.detection.model_path = Path(args.model)
    if args.ball_model:
        cfg.detection.ball_model_path = Path(args.ball_model)
    if args.player_classes:
        cfg.detection.player_class_ids = tuple(
            int(tok.strip()) for tok in args.player_classes.split(",") if tok.strip()
        )
    if args.ball_class is not None:
        cfg.detection.ball_class_id = args.ball_class
    cfg.detection.player_imgsz = args.imgsz
    if args.device == "auto":
        import torch
        
        if torch.cuda.is_available():
            cfg.detection.device = "cuda:0"
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            cfg.detection.device = "mps"
        else:
            cfg.detection.device = "cpu"
    else:
        cfg.detection.device = args.device
    cfg.output.match_id = args.match_id
    cfg.output.output_dir = Path(args.output_dir)
    cfg.output.save_video = not args.no_video
    cfg.output.show_video = args.show
    if args.no_save:
        cfg.output.save_video = False
        cfg.output.save_json = False
        cfg.output.save_csv = False
    if args.no_filter_off_pitch:
        cfg.detection.filter_off_pitch = False
    if args.no_jersey_numbers:
        cfg.detection.enable_jersey_number_detection = False

    summary = run_pipeline(args.video, cfg, progress_every=args.progress_every)
    for k, v in summary.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
