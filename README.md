# VisionForge — End-to-End CCTV Data QA, YOLO11n & Tracking Prototype

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Ultralytics](https://img.shields.io/badge/YOLO11n-Ultralytics-00B4D8)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B)
![QA](https://img.shields.io/badge/QA%20Errors-0-2EA043)

> **Honest Scope Note:** Scoped `55`-frame (`541`-box) Computer Vision & Data QA prototype built to demonstrate production-aligned engineering habits: `SHA-256` incremental ingestion, written annotation guidelines, automated `Pandas` QA, video-level leak-free splitting, `YOLO11n` fine-tuning, and `Streamlit` multi-frame tracking with `CSV` reporting.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A[Raw CCTV Clips] -->|OpenCV + SHA-256 + 1-FPS| B[video_pipeline.py]
    B --> C[CVAT Annotation: 4 Classes]
    C -->|YOLO 1.0 Export| D[qa_validator.py]
    D -->|0 Errors + Video-Level Split| E[YOLO11n Fine-Tuning]
    E -->|best.pt| F[infer_track.py + Streamlit UI]
    F --> G[Tracked MP4 + Summary/Track CSVs]
```

1. **Incremental CCTV Ingestion ([src/video_pipeline.py](src/video_pipeline.py))** — Inspects `.mp4/.avi/.mkv/.mov` streams with `OpenCV` (`cap.isOpened()` + first-frame decode check), skips unchanged `Completed` clips via `SHA-256` hashing, samples `1` frame/sec (`175` frames across `5` clips) to avoid adjacent-frame leakage, and writes `reports/video_inventory.csv` and `reports/frames_manifest.csv`.
2. **Manual Annotation ([docs/annotation_guidelines.md](docs/annotation_guidelines.md))** — Annotated `55` frames (`541` boxes) in `CVAT` across `4` locked classes (`0: car`, `1: motorcycle`, `2: bus`, `3: truck`) using tight boxes, occlusion (`>= 30–40%`), truncation, and verified negatives, exported as `Ultralytics YOLO Detection 1.0`.
3. **Automated QA & Leak-Free Split ([src/qa_validator.py](src/qa_validator.py))** — Validates image readability, `5`-column YOLO schema, class IDs (`0–3`), finite values, and normalized bounds (`0.0–1.0`), verified via fault injection (`class_id=9`, `x=1.45`). Splits strictly by source clip (`clip_01` train / `clip_02` val & test) to prevent temporal frame leakage.
4. **YOLO11n Fine-Tuning & Tracking ([src/infer_track.py](src/infer_track.py), [app/streamlit_app.py](app/streamlit_app.py))** — Fine-tuned `yolo11n.pt` on Colab T4 (`mAP@50 = 0.7220` on held-out `clip_02` test frames) and built a `3`-tab `Streamlit` dashboard running `model.track(..., persist=True)` (`26` unique cars from `1,158` frame detections on `unseen_test.mp4`) with `ffmpeg` H.264 browser encoding and downloadable `CSV` logs.

---

## Held-Out Test Metrics (`clip_02` Unseen Frames)

| Class | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All** | `10` | `139` | `0.8781` | `0.4447` | `0.7220` | `0.3447` |
| `car` | `10` | `124` | `0.9220` | `0.6670` | `0.8800` | `0.5210` |
| `truck` | `6` | `6` | `0.7120` | `0.6670` | `0.8160` | `0.4120` |
| `motorcycle` | `8` | `9` | `1.0000` | `0.0000` | `0.4700` | `0.1020` |
| `bus` | `0` | `0` | `N/A` | `N/A` | `N/A` | `N/A` |

> **Honest v2 Findings:** `qa_validator.py` surfaced `0` `motorcycle` and `0` `bus` instances in `train` (`clip_01`), while `9` motorcycles appeared only in `test`. `v2` expands annotations across `clip_03`–`clip_05` (`3+` camera angles) to balance all `4` classes and lower `lr0=0.001` to curb single-camera overfitting. See [reports/model_eval_summary.md](reports/model_eval_summary.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Project Structure

```text
VisionForge/
├── app/
│   └── streamlit_app.py        # 3-tab live tracking, QA & model metrics dashboard
├── assets/                     # Training plots, confusion matrix & UI screenshots
├── configs/
│   └── training.yaml           # YOLO11n training configuration
├── docs/
│   ├── ARCHITECTURE.md         # Pipeline data flow & engineering decisions
│   └── annotation_guidelines.md# 1-page CVAT labeling standard
├── reports/
│   ├── frames_manifest.csv     # 1-FPS extracted frame index
│   ├── model_eval_summary.md   # Held-out test evaluation & v2 roadmap
│   ├── qa_report.csv           # Automated label/image QA log (0 errors)
│   ├── split_distribution.csv  # Leak-free class counts per split
│   └── video_inventory.csv     # Stream metadata & SHA-256 ingestion state
├── src/
│   ├── infer_track.py          # YOLO tracking + H.264 conversion + CSV summary
│   ├── qa_validator.py         # Label QA validator & video-level splitter
│   └── video_pipeline.py       # Incremental video inspector & frame sampler
├── tests/
│   ├── test_infer_track.py     # Tracking & non-ffmpeg fallback unit tests
│   ├── test_qa_validator.py    # Schema QA, fault-injection & split tests
│   └── test_video_pipeline.py  # Ingestion, corrupt-file & SHA-256 skip tests
├── requirements.txt
└── README.md
```

---

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Inspect videos & extract 1-FPS frames (incremental SHA-256)
python src/video_pipeline.py

# 2. Validate labels & build leak-free train/val/test split
python src/qa_validator.py

# 3. Run unit tests
python -m unittest discover -s tests -v

# 4. Launch Streamlit dashboard
streamlit run app/streamlit_app.py
```

---

## Visual Results

### Training Curves & Held-Out Confusion Matrix
![Training Curves](assets/results.png)
![Confusion Matrix](assets/confusion_matrix.png)

### Streamlit Dashboard & Live Tracking
![Streamlit Home](assets/demo_2.png)
![Upload & Tracking Run](assets/demo_5.png)
![Tracked Playback & KPIs](assets/demo_3.png)
![Zoomed Detection & Track IDs](assets/demo_1.png)
![Sample Frames & Track Log](assets/demo_4.png)
![Class Chart & CSV Exports](assets/demo_6.png)
