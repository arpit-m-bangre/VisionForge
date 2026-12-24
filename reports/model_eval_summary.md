# VisionForge v1 — Model Evaluation Summary

* **Model:** `yolo11n.pt` (transfer-learned on Google Colab T4 GPU)
* **Dataset (`dataset_v1`):** `55` QA-verified frames (`35` `clip_01` train | `10` `clip_02` val | `10` `clip_02` test)
* **Early Stopping:** Triggered at Epoch `11` (`patience=10`); `best.pt` saved from Epoch `1` before single-camera overfitting.

## Held-Out Test Set Metrics (`clip_02` Unseen Frames)

| Class | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All** | `10` | `139` | `0.8781` | `0.4447` | `0.7220` | `0.3447` |
| `car` | `10` | `124` | `0.9220` | `0.6670` | `0.8800` | `0.5210` |
| `truck` | `6` | `6` | `0.7120` | `0.6670` | `0.8160` | `0.4120` |
| `motorcycle` | `8` | `9` | `1.0000` | `0.0000` | `0.4700` | `0.1020` |
| `bus` | `0` | `0` | `N/A` | `N/A` | `N/A` | `N/A` |

## 3 Honest Findings & v2 Improvement Plan

1. **`motorcycle` Recall = `0.000`:** `qa_validator.py` surfaced `0` motorcycles in `train` (`clip_01`) vs `9` in `test` (`clip_02`). **v2 Fix:** Annotate `clip_03`–`clip_05` frames containing motorcycles and balance across `train` / `val` / `test`.
2. **`bus` Missing (`0` Instances):** No buses appeared in the `55`-frame `v1` subset. **v2 Fix:** Add bus-heavy city and highway clips before production deployment.
3. **Single-Camera Overfitting (Epoch 8+):** Training on a single camera (`clip_01`) caused validation loss to climb after Epoch `5`. **v2 Fix:** Train across `3+` diverse camera angles with lower learning rate (`lr0=0.001`).
