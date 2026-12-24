"""VisionForge: YOLO11n Video Inference, Multi-Frame Tracking & CSV Reporting."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import cv2
import pandas as pd
from ultralytics import YOLO


def _make_browser_ready(src_path: Path, dst_path: Path) -> Path:
    """Transcode mp4v -> H.264 if ffmpeg exists so browsers play output natively."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [
            ffmpeg, "-y", "-i", str(src_path),
            "-vcodec", "libx264", "-pix_fmt", "yuv420p",
            str(dst_path),
        ]
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode == 0 and dst_path.exists():
            try:
                src_path.unlink(missing_ok=True)
            except PermissionError:
                pass
            return dst_path

    src_path.replace(dst_path)
    return dst_path


def track_video(
    video_path: Path,
    weights_path: Path,
    output_video_path: Path,
    conf: float = 0.35,
) -> tuple[Path, pd.DataFrame, pd.DataFrame, list]:
    """Run YOLO tracking on a video, save annotated MP4, and return summary + track tables."""
    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")
    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_raw_out = output_video_path.with_name(f"_raw_{output_video_path.name}")

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video stream: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    finally:
        cap.release()

    writer = cv2.VideoWriter(
        str(tmp_raw_out),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to initialize VideoWriter at {tmp_raw_out}")

    model = YOLO(str(weights_path))
    track_records: dict[tuple[int, str], dict[str, object]] = {}
    frame_detections: dict[str, int] = {}
    sample_frames: list = []

    try:
        results = model.track(
            source=str(video_path),
            conf=conf,
            persist=True,
            stream=True,
            verbose=False,
        )

        for frame_idx, res in enumerate(results):
            annotated = res.plot()
            writer.write(annotated)

            if frame_idx in (15, 60, 120):
                sample_frames.append(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))

            if res.boxes is not None and len(res.boxes) > 0:
                cls_list = res.boxes.cls.int().tolist()
                conf_list = res.boxes.conf.tolist()
                id_list = (
                    res.boxes.id.int().tolist()
                    if res.boxes.id is not None
                    else [-1] * len(cls_list)
                )

                for cid, score, tid in zip(cls_list, conf_list, id_list):
                    cname = model.names[cid]
                    frame_detections[cname] = frame_detections.get(cname, 0) + 1

                    if tid >= 0:
                        key = (tid, cname)
                        if key not in track_records:
                            track_records[key] = {
                                "track_id": tid,
                                "class": cname,
                                "first_frame": frame_idx,
                                "last_frame": frame_idx,
                                "frames_seen": 1,
                                "max_conf": round(score, 3),
                            }
                        else:
                            rec = track_records[key]
                            rec["last_frame"] = frame_idx
                            rec["frames_seen"] = int(rec["frames_seen"]) + 1
                            rec["max_conf"] = max(float(rec["max_conf"]), round(score, 3))
    finally:
        writer.release()

    final_video = _make_browser_ready(tmp_raw_out, output_video_path)

    tracks_df = pd.DataFrame(
        list(track_records.values()),
        columns=["track_id", "class", "first_frame", "last_frame", "frames_seen", "max_conf"],
    )
    if not tracks_df.empty:
        tracks_df = tracks_df.sort_values("track_id").reset_index(drop=True)

    classes_seen = sorted(set(frame_detections) | (set(tracks_df["class"]) if not tracks_df.empty else set()))
    summary_rows = [
        {
            "class": cname,
            "unique_tracked_objects": int((tracks_df["class"] == cname).sum()) if not tracks_df.empty else 0,
            "total_frame_detections": frame_detections.get(cname, 0),
        }
        for cname in classes_seen
    ]
    summary_df = pd.DataFrame(
        summary_rows,
        columns=["class", "unique_tracked_objects", "total_frame_detections"],
    )
    return final_video, summary_df, tracks_df, sample_frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VisionForge YOLO11n vehicle tracking CLI.")
    parser.add_argument("--video", type=Path, default=Path("data/unseen_test.mp4"))
    parser.add_argument("--weights", type=Path, default=Path("runs/traffic_v1/weights/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("runs/unseen_tracked.mp4"))
    parser.add_argument("--conf", type=float, default=0.35)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    out_vid, summary_df, tracks_df, _ = track_video(
        video_path=args.video,
        weights_path=args.weights,
        output_video_path=args.output,
        conf=args.conf,
    )
    print(f"Saved tracked video: {out_vid}")
    if not summary_df.empty:
        print("\nSummary:")
        print(summary_df.to_string(index=False))
    print(f"\nUnique tracks logged: {len(tracks_df)}")
