# Soccer Player Tracking and Event Detection System (Prototype)

A modular, CPU-friendly Python prototype for automated soccer player tracking, ball detection/tracking, possession estimation, and rule-based temporal event candidate detection on recorded match footage.

## Architecture

```
Input Soccer Video
    │
    ▼ (IncrementalVideoLoader + FramePreprocessor)
Pitch Mask & Camera-Cut Analysis
    │
    ├──► PlayerDetector (YOLO26n person) ──► PlayerTracker (ByteTrack + optional GMC)
    │
    └──► YOLOBallDetector (YOLO26n sports ball via ROI + pitch tiles) ──► BallTracker
                                                                              │
                                                                              ▼
                                                            BallStateBuilder + PossessionEstimator
                                                                              │
                                                                              ▼
                                                            EventFusionEngine (6 temporal detectors)
                                                                              │
                                                                              ▼
                                                Annotated MP4 + Events JSON + Streaming Tracking CSV
```

## Project Structure

- `config.py`: Centralized dataclasses for video, detection, tracking, possession, event, and output thresholds.
- `preprocessing/`
  - `video_loader.py`: Incremental OpenCV video reader (`IncrementalVideoLoader`) with original timestamp preservation (`frame_id / native_fps`), configurable `sample_fps`, and histogram/MAD camera-cut detection.
  - `frame_processor.py`: Downscaled HSV green-turf pitch mask and uncalibrated boundary goal-zone heuristic (`FramePreprocessor`).
- `detection/`
  - `player_detection.py`: Batch-1 CPU YOLO person detector filtered to pitch bounds, plus lightweight Lab-space jersey `JerseyTeamClassifier` (`TEAM_A`, `TEAM_B`, `UNKNOWN`).
  - `ball_detection.py`: Pluggable `BaseBallDetector` and `YOLOBallDetector` reusing COCO class `32` (`sports ball`) via local ROI tracking + periodic pitch-strip tile scanning to detect small 8–12 px balls in 1080p footage.
- `tracking/`
  - `player_tracker.py`: Ultralytics `BYTETracker` integration (with automatic sparse optical-flow `GMC` enabled for `sample_fps >= 8.0`), bounded trajectory deques, and explicit separation between short-term `track_id` and `player_identity`.
  - `ball_tracker.py`: Ball velocity/direction tracker that sets `status="NOT_VISIBLE"` / `"UNKNOWN"` and `center=None` whenever the ball is not detected (never fabricates coordinates).
- `game_state/`
  - `ball_state.py`: Structured `GameBallState` with optional `PitchTransform` support.
  - `possession.py`: `PossessionEstimator` implementing `PLAYER_CONTROLLED`, `FREE_BALL`, `CONTESTED`, and `UNKNOWN` with footpoint distances, velocity checks, release hysteresis, and confirmation smoothing.
- `events/`
  - `pass_detection.py`: Pass candidate detector (`SUCCESSFUL`, `INTERCEPTED`, `UNSUCCESSFUL`, `UNCERTAIN`).
  - `interception_detection.py`: Trajectory-corridor interception candidate detector.
  - `shot_detection.py`: Goal-directed high-velocity shot candidate detector.
  - `goal_detection.py`: Goal-line crossing detector emitting `GOAL_CANDIDATE` (`REQUIRES_VERIFICATION`) when goal geometry is uncalibrated.
  - `tackle_detection.py`: Close opposing-player challenge detector (`TACKLE` / `TACKLE_CANDIDATE`).
  - `dribble_detection.py`: Sustained ball-carry detector (`DRIBBLE_CARRY_CANDIDATE`).
  - `event_fusion.py`: Multi-detector runner with time-window deduplication and sequential `EVT_001` IDs.
- `output/`
  - `video_visualizer.py`: Incremental MP4 writer (no frame buffering).
  - `event_exporter.py`: JSON timeline exporter.
  - `tracking_exporter.py`: Streaming CSV exporter.

## Usage

Run unit tests:
```powershell
python -m pytest soccer_analytics/tests -v
```

Run the pipeline on a match clip (CPU, low RAM):
```powershell
python -m soccer_analytics.main --video IMG_5673.mp4 --fps 10 --imgsz 640 --match-id MATCH_001
```

Configurable options:
- `--fps 5` or `--fps 10`: Sampling FPS (5 FPS is faster; 10 FPS improves ByteTrack continuity during fast camera pans).
- `--imgsz 416` or `--imgsz 640`: YOLO player input resolution (416 is fastest on CPU; 640 captures far-side players much more reliably in 1080p wide-angle footage).
- `--start` / `--max-duration`: Process a sub-clip window without loading the video into RAM.
- `--model` / `--ball-model`: Use either a custom YOLO checkpoint (e.g. `best.pt` with `['player', 'football']` or Roboflow 4-class weights) or COCO weights (`yolo26n.pt` / `yolo26x.pt`). Player and ball class IDs are auto-detected from `model.names` (or override with `--player-classes` / `--ball-class`).
- `--device auto`: Automatically selects `cuda:0` on GPU (e.g. Google Colab), `mps` on Apple Silicon, or `cpu`.
- `--no-video`: Export only JSON and CSV.

## Run on Google Colab (GPU Training & Inference)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AiCollab2/Soccer_auto_analytics/blob/main/colab_soccer_analytics.ipynb)

1. Push your latest commits to `AiCollab2/Soccer_auto_analytics` (or upload `colab_soccer_analytics.ipynb` directly to Google Colab).
2. In Google Drive, upload your large assets under `MyDrive/SoccerProject/`:
   - `videos/IMG_5673.mp4`
   - `models/best.pt` (optional custom weights)
   - `datasets/soccer_player.zip` (optional, for GPU fine-tuning)
3. Open `colab_soccer_analytics.ipynb` in Colab, switch runtime to **T4 GPU** (`Runtime → Change runtime type → T4 GPU`), and run the cells in order.
4. Note: When cloning manually in Colab, always clone into a folder named `soccer_analytics` so Python imports match the package name:
   ```bash
   git clone https://github.com/AiCollab2/Soccer_auto_analytics.git /content/soccer_analytics
   ```

## Known Limitations (Prototype)

1. **Sampled-Frame Tracking & Camera Pans**: At 5 FPS (`dt = 0.2s`), fast broadcast camera pans move small players 15–30 px between samples, reducing IoU association; 10 FPS with `GMC` substantially improves track retention.
2. **Track IDs != Player Identities**: `track_id` is a short-term within-shot visual ID; occlusion or players leaving/re-entering the frame can assign a new ID.
3. **Uncalibrated Image Space**: Without pitch homography calibration, distances are in pixels, which vary with camera perspective between near and far touchlines.
4. **Heuristic Event Candidates**: Events are rule-based temporal candidates (`status="CANDIDATE"`) for demonstration, not production-grade action recognition. Goal detection emits `GOAL_CANDIDATE` when calibrated goal-line geometry is unavailable.
5. **Small Ball Detection**: On wide 1080p footage, the ball is ~8–12 px wide; motion blur or player occlusion still produces `NOT_VISIBLE` segments.
