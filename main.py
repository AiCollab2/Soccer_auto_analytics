"""End-to-end commercial-safe CLI pipeline for soccer tracking, jersey ID, and event detection."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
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

from soccer_analytics.config import (
    DEFAULT_HF_MODEL_ID,
    DEFAULT_MODEL_PATH,
    PipelineConfig,
)
from soccer_analytics.detection import (
    CommercialRTDETRDetector,
    JerseyNumberDetector,
    PlayerDetector,
    YOLOBallDetector,
)
from soccer_analytics.events import EventFusionEngine
from soccer_analytics.game_state import BallStateBuilder, PossessionEstimator
from soccer_analytics.output import (
    AnnotatedVideoWriter,
    StreamingTrackingCSVWriter,
    export_events_json,
)
from soccer_analytics.preprocessing import FramePreprocessor, IncrementalVideoLoader
from soccer_analytics.tracking import BallTracker, PlayerTracker


def _backfill_csv_jerseys(
    csv_path: Path, final_jerseys: Dict[int, str]
) -> int:
    """Retroactively harmonize `jersey_number` in tracking.csv with each track's final auto-corrected number."""
    if not csv_path.exists() or not final_jerseys:
        return 0
    tmp_path = csv_path.with_suffix(".csv.tmp")
    updated_rows = 0
    with csv_path.open("r", newline="", encoding="utf-8") as src, tmp_path.open(
        "w", newline="", encoding="utf-8"
    ) as dst:
        reader = csv.reader(src)
        writer = csv.writer(dst)
        header = next(reader, None)
        if header is None:
            return 0
        writer.writerow(header)
        try:
            tid_idx = header.index("track_id")
            j_idx = header.index("jersey_number")
        except ValueError:
            return 0
        for row in reader:
            if len(row) > max(tid_idx, j_idx) and row[tid_idx]:
                try:
                    tid = int(row[tid_idx])
                except ValueError:
                    tid = -1
                final_num = final_jerseys.get(tid)
                if final_num is not None and row[j_idx] != final_num:
                    row[j_idx] = final_num
                    updated_rows += 1
            writer.writerow(row)
    tmp_path.replace(csv_path)
    return updated_rows


def run_pipeline(
    video_path: str | Path,
    config: Optional[PipelineConfig] = None,
    progress_every: int = 50,
) -> Dict[str, Any]:
    """Execute the incremental commercial-safe soccer analytics pipeline on a match clip."""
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

    backend = (cfg.detection.detector_backend or "rtdetr_v2").strip().lower()
    rtdetr_detector: Optional[CommercialRTDETRDetector] = None
    player_detector: Optional[PlayerDetector] = None
    ball_detector: Optional[YOLOBallDetector] = None

    if backend == "rtdetr_v2":
        rtdetr_detector = CommercialRTDETRDetector(cfg.detection)
        player_class_labels = [
            f"{cid}:{rtdetr_detector.class_names[cid]}"
            for cid in sorted(rtdetr_detector.player_class_ids)
        ]
        ball_class_label = (
            f"{rtdetr_detector.ball_class_id}:"
            f"{rtdetr_detector.class_names[rtdetr_detector.ball_class_id]}"
        )
        model_display = cfg.detection.hf_model_id
        license_tag = "Apache-2.0/MIT/BSD"
    else:
        player_detector = PlayerDetector(cfg.detection)
        share_model = (
            cfg.detection.ball_model_path is None
            or Path(cfg.detection.ball_model_path).resolve()
            == Path(cfg.detection.model_path).resolve()
        )
        ball_detector = YOLOBallDetector(
            cfg.detection,
            model=player_detector.model if share_model else None,
        )
        player_class_labels = [
            f"{cid}:{player_detector.model.names[cid]}"
            for cid in player_detector.player_class_ids
        ]
        ball_class_label = (
            f"{ball_detector.ball_class_id}:"
            f"{ball_detector.model.names[ball_detector.ball_class_id]}"
        )
        model_display = cfg.detection.model_path.name
        license_tag = "Legacy-YOLO(AGPL-3.0)"

    jersey_detector = (
        JerseyNumberDetector(cfg.detection)
        if cfg.detection.enable_jersey_number_detection
        else None
    )
    ocr_backend_label = jersey_detector.active_backend if jersey_detector is not None else "disabled"

    print(
        f"[init] backend={backend} | license={license_tag} | device={cfg.detection.device} "
        f"| model={model_display} | ocr={ocr_backend_label} "
        f"| players={player_class_labels} | ball={ball_class_label} "
        f"| sample_fps={meta.sample_fps:.1f} | fp16={cfg.detection.use_fp16}",
        flush=True,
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
    max_speed_kmh = 0.0

    try:
        for packet in loader.iter_frames():
            if packet.is_camera_cut:
                camera_cuts += 1

            pitch_ctx = preprocessor.analyze(packet.frame_bgr)
            hint_center, hint_radius = ball_tracker.get_search_hint(packet.timestamp)

            if rtdetr_detector is not None:
                player_dets, ball_dets = rtdetr_detector.detect_frame(
                    packet.frame_bgr,
                    pitch_context=pitch_ctx,
                    search_hint_center=hint_center,
                    search_radius_px=hint_radius,
                )
            else:
                assert player_detector is not None and ball_detector is not None
                player_dets = player_detector.detect(packet.frame_bgr, pitch_ctx)
                ball_dets = ball_detector.detect(
                    packet.frame_bgr,
                    pitch_context=pitch_ctx,
                    search_hint_center=hint_center,
                    search_radius_px=hint_radius,
                    sample_index=packet.sample_index,
                )

            tracked_players = player_tracker.update(
                player_dets,
                frame_id=packet.frame_id,
                timestamp=packet.timestamp,
                is_camera_cut=packet.is_camera_cut,
                frame_bgr=packet.frame_bgr,
            )

            # Batched GPU jersey recognition + clarity-triggered auto-correction
            if jersey_detector is not None and tracked_players:
                ocr_interval = max(1, cfg.detection.jersey_ocr_interval_frames)
                reverify_interval = max(
                    ocr_interval * 2, cfg.detection.jersey_ocr_reverify_interval_frames
                )
                ocr_budget = max(1, cfg.detection.jersey_ocr_max_per_frame)
                min_h = cfg.detection.jersey_ocr_min_height_px
                scored_candidates = []
                for p in tracked_players:
                    bh = p.bbox_xyxy[3] - p.bbox_xyxy[1]
                    if bh < min_h:
                        continue
                    clarity = jersey_detector.score_clarity(packet.frame_bgr, p.bbox_xyxy)
                    prev_best_clarity = player_tracker.get_best_jersey_clarity(p.track_id)
                    # Immediate re-check whenever a clearer view of this player's jersey appears!
                    is_clearer_view = clarity >= 0.45 and clarity >= prev_best_clarity + 0.12
                    is_locked = player_tracker.has_confirmed_jersey(p.track_id)
                    is_stable_two_digit = (
                        is_locked
                        and p.jersey_number is not None
                        and len(p.jersey_number) >= 2
                    )
                    traj_len = len(player_tracker.get_trajectory(p.track_id))
                    check_period = reverify_interval if is_stable_two_digit else ocr_interval
                    due = (
                        is_clearer_view
                        or traj_len == 1
                        or ((packet.sample_index + p.track_id) % check_period == 0)
                    )
                    if due:
                        priority = 0 if is_clearer_view else (1 if not is_stable_two_digit else 2)
                        scored_candidates.append((priority, -clarity, -bh, p))

                scored_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
                to_query = [item[3] for item in scored_candidates[:ocr_budget]]

                if to_query:
                    prev_corr_count = len(player_tracker.jersey_corrections)
                    batch_res = jersey_detector.detect_batch_with_clarity(
                        packet.frame_bgr,
                        [p.bbox_xyxy for p in to_query],
                    )
                    for player, ocr_res in zip(to_query, batch_res):
                        if ocr_res is not None:
                            num_str, num_conf, obs_clarity = ocr_res
                            bh = player.bbox_xyxy[3] - player.bbox_xyxy[1]
                            player_tracker.update_jersey_number(
                                player.track_id,
                                num_str,
                                num_conf,
                                team_id=player.team_id,
                                bbox_height=bh,
                                clarity=obs_clarity,
                            )
                            new_tid = player_tracker.try_relink_by_jersey(player.track_id)
                            if new_tid != player.track_id:
                                player.track_id = new_tid
                    for cid, old_n, new_n in player_tracker.jersey_corrections[prev_corr_count:]:
                        print(
                            f"[jersey-autocorrect] t={packet.timestamp:.1f}s | ID {cid}: #{old_n} -> #{new_n}",
                            flush=True,
                        )

                for player in tracked_players:
                    latest_num = player_tracker.get_confirmed_jersey(player.track_id)
                    player.jersey_number = latest_num
                    player.player_identity = (
                        f"{player.team_id}_#{latest_num}"
                        if (latest_num is not None and player.team_id != "UNKNOWN")
                        else None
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
                    team_possession_pct=possession_estimator.get_team_possession_pct(),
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
                if p.speed_kmh > max_speed_kmh:
                    max_speed_kmh = p.speed_kmh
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
                    f"| ball={tracked_ball.status} | events={len(event_fusion.events)} "
                    f"| jerseys={len(player_tracker._confirmed_jerseys)}",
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

    if cfg.output.save_csv and player_tracker._confirmed_jerseys:
        _backfill_csv_jerseys(csv_out_path, player_tracker._confirmed_jerseys)

    all_events = event_fusion.events
    if cfg.output.save_json:
        notes: List[str] = [
            f"Detector backend: {backend} ({license_tag}); OCR backend: {ocr_backend_label}.",
            "Events are rule-based heuristic candidates for prototype evaluation; production MVP pairs T-DEED action spotting with calibrated pitch coordinates.",
            "Player speeds are camera-compensated using OpenCV optical flow and assumed 1.8m average player height.",
            "Goal regions are uncalibrated image-space heuristics unless pitch homography is supplied; goal events remain GOAL_CANDIDATE.",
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

    del rtdetr_detector, player_detector, ball_detector
    gc.collect()

    event_counts = Counter(e.event_type for e in all_events)
    lengths = sorted(track_frame_counts.values())
    avg_track_len = round(sum(lengths) / len(lengths), 1) if lengths else 0.0
    median_track_len = float(np.median(lengths)) if lengths else 0.0
    pct_a, pct_b = possession_estimator.get_team_possession_pct()
    return {
        "video": str(meta.path),
        "detector_backend": backend,
        "license": license_tag,
        "ocr_backend": ocr_backend_label,
        "device": cfg.detection.device,
        "player_classes": player_class_labels,
        "ball_class": ball_class_label,
        "frames_processed": frames_processed,
        "sample_fps": round(meta.sample_fps, 2),
        "elapsed_sec": round(elapsed_sec, 2),
        "throughput_fps": round(frames_processed / max(elapsed_sec, 1e-3), 2),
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
        "max_player_speed_kmh": round(max_speed_kmh, 1),
        "team_possession_pct": {"TEAM_A": pct_a, "TEAM_B": pct_b},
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
        description="Commercial-Safe (Apache-2.0/MIT) Automated Soccer Tracking & Event Detection"
    )
    parser.add_argument("--video", required=True, help="Path to input soccer MP4 video.")
    parser.add_argument(
        "--backend",
        choices=["rtdetr_v2", "yolo"],
        default="rtdetr_v2",
        help="Detector backend: 'rtdetr_v2' (default, Apache-2.0 commercial-safe) or legacy 'yolo'.",
    )
    parser.add_argument(
        "--hf-model",
        default=DEFAULT_HF_MODEL_ID,
        help="HuggingFace RT-DETRv2 model ID (default: PekingU/rtdetr_v2_r50vd, Apache-2.0).",
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to legacy YOLO .pt weights (only used when --backend yolo).",
    )
    parser.add_argument(
        "--ball-model",
        default=None,
        help="Optional separate legacy YOLO .pt weights for ball detection.",
    )
    parser.add_argument(
        "--ocr-backend",
        choices=["parseq", "rapidocr", "auto"],
        default="parseq",
        help="Jersey OCR backend (default: 'parseq' GPU Apache-2.0 with automatic fallback).",
    )
    parser.add_argument(
        "--no-tiling",
        action="store_true",
        help="Disable pitch tiling for RT-DETRv2 (faster on CPU, lower small-ball recall).",
    )
    parser.add_argument(
        "--player-classes",
        default=None,
        help="Optional comma-separated player class IDs (auto-detected if omitted).",
    )
    parser.add_argument(
        "--ball-class",
        type=int,
        default=None,
        help="Optional ball class ID (auto-detected if omitted).",
    )
    parser.add_argument("--fps", type=float, default=10.0, help="Sampling FPS (e.g. 5 or 10).")
    parser.add_argument(
        "--imgsz",
        type=int,
        default=960,
        help="Input size for legacy YOLO backend (ignored by RT-DETRv2).",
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
    parser.add_argument(
        "--progress-every",
        type=int,
        default=50,
        help="Print progress every N processed frames (0 to disable).",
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
        help="Display annotated video live in a window while processing.",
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
    cfg.detection.detector_backend = args.backend
    cfg.detection.hf_model_id = args.hf_model
    cfg.detection.model_path = Path(args.model)
    cfg.detection.jersey_ocr_backend = args.ocr_backend
    cfg.detection.enable_pitch_tiling = not args.no_tiling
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
