# VisionForge Architecture & Engineering Notes

VisionForge is a scoped end-to-end Computer Vision data engineering prototype designed around **data quality first** before model training.

## 1. Pipeline Stages

```text
Raw CCTV Clips (data/raw_videos/*.mp4)
   │
   ▼  src/video_pipeline.py
[1] Stream Inspection + SHA-256 Deduplication + 1-FPS Sampling
   ├──▶ reports/video_inventory.csv
   ├──▶ reports/frames_manifest.csv
   └──▶ data/interim/frames/*.jpg
          │
          ▼  CVAT (docs/annotation_guidelines.md)
[2] Manual Bounding Box Annotation (4 Classes, YOLO 1.0 Export)
          │
          ▼  src/qa_validator.py
[3] Automated Schema/Bounds QA + Video-Level Leak-Free Split
   ├──▶ reports/qa_report.csv
   ├──▶ reports/split_distribution.csv
   └──▶ data/processed/dataset_v1/
          │
          ▼  YOLO11n (configs/training.yaml)
[4] Transfer Learning & Held-Out Camera Evaluation
   └──▶ runs/traffic_v1/weights/best.pt
          │
          ▼  src/infer_track.py + app/streamlit_app.py
[5] Multi-Frame Object Tracking (persist=True) + H.264 + CSV Export
```

## 2. Key Engineering Decisions

* **1-FPS Interval Sampling:** Adjacent frames at `30` FPS are ~99% identical. Sampling `1` frame per second cuts manual labeling overhead by `30x` and prevents near-duplicate leakage across splits.
* **Decode Verification (`cap.read()`):** `cv2.VideoCapture.isOpened()` alone only checks container headers. Reading the first frame guarantees corrupted streams are caught and logged as `Invalid` without halting batch ingestion.
* **SHA-256 Incremental Skipping:** Unchanged videos already marked `Valid` + `Completed` in `reports/video_inventory.csv` are skipped automatically on re-runs, while modified or new clips trigger clean frame re-extraction.
* **Video-Level Splitting:** Random frame-level splitting leaks frames seconds apart from the same camera into `train` and `test`. Keeping `clip_01` in `train` and `clip_02` in `val`/`test` exposes generalization gaps honestly.
* **Browser-Ready Video Output:** OpenCV's `mp4v` codec is unsupported by many HTML5 video players; `_make_browser_ready` transcodes to H.264 (`yuv420p`) when `ffmpeg` is available and falls back safely otherwise.

## 3. Scaling Roadmap (`v1` -> `v2`)

1. Expand annotations across `clip_03`–`clip_05` (`3+` camera angles) to balance `motorcycle` and `bus` classes.
2. Add model-assisted pre-labeling in CVAT using `v1` weights for faster human-in-the-loop review.
3. Introduce class-weighted sampling or tuned learning rate (`lr0=0.001`) to prevent single-camera overfitting.
