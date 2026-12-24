"""VisionForge: Incremental CCTV Video Inspection & 1-FPS Frame Extraction."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import cv2
import pandas as pd

SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov"}

INVENTORY_COLUMNS = [
    "video_id",
    "filename",
    "file_path",
    "file_size_mb",
    "width",
    "height",
    "fps",
    "total_frames",
    "duration_sec",
    "status",
    "error",
    "sha256",
    "processing_status",
]

MANIFEST_COLUMNS = [
    "frame_id",
    "video_id",
    "frame_index",
    "timestamp_sec",
    "image_path",
    "width",
    "height",
    "split",
    "annotation_status",
]


def calculate_file_hash(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_video(video_path: Path) -> dict[str, Any]:
    """Inspect a CCTV video stream and return structured metadata."""
    record: dict[str, Any] = {
        "video_id": video_path.stem,
        "filename": video_path.name,
        "file_path": video_path.as_posix(),
        "file_size_mb": 0.0,
        "width": 0,
        "height": 0,
        "fps": 0.0,
        "total_frames": 0,
        "duration_sec": 0.0,
        "status": "Invalid",
        "error": "",
    }

    if not video_path.exists():
        record["error"] = "File not found"
        return record
    if not video_path.is_file():
        record["error"] = "Path is not a file"
        return record
    if video_path.stat().st_size == 0:
        record["error"] = "File is empty"
        return record

    record["file_size_mb"] = round(video_path.stat().st_size / (1024 * 1024), 2)
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            record["error"] = "Cannot open video"
            return record

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        if width <= 0 or height <= 0:
            record["error"] = "Invalid video resolution"
            return record

        success, _ = cap.read()
        if not success:
            record["error"] = "Cannot read first video frame"
            return record

        duration = total_frames / fps if fps > 0 else 0.0
        record.update(
            {
                "width": width,
                "height": height,
                "fps": round(fps, 2),
                "total_frames": total_frames,
                "duration_sec": round(duration, 2),
                "status": "Valid",
                "error": "",
            }
        )
        return record
    except Exception as exc:
        record["error"] = str(exc)
        return record
    finally:
        cap.release()


def extract_frames(
    video_path: Path,
    output_dir: Path,
    interval_sec: float = 1.0,
    max_frames: int = 40,
) -> list[dict[str, Any]]:
    """Extract frames at fixed time intervals and return manifest rows."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    manifest_rows: list[dict[str, Any]] = []

    try:
        if not cap.isOpened():
            return manifest_rows

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        effective_fps = fps if fps > 0 else 30.0
        frame_step = max(1, int(round(effective_fps * interval_sec)))

        frame_idx = 0
        saved_count = 0
        video_id = video_path.stem

        while saved_count < max_frames:
            success, frame = cap.read()
            if not success:
                break

            if frame_idx % frame_step == 0:
                frame_id = f"{video_id}_f{frame_idx:06d}"
                image_path = output_dir / f"{frame_id}.jpg"
                if cv2.imwrite(str(image_path), frame):
                    height, width = frame.shape[:2]
                    manifest_rows.append(
                        {
                            "frame_id": frame_id,
                            "video_id": video_id,
                            "frame_index": frame_idx,
                            "timestamp_sec": round(frame_idx / effective_fps, 2),
                            "image_path": image_path.as_posix(),
                            "width": width,
                            "height": height,
                            "split": "",
                            "annotation_status": "Pending",
                        }
                    )
                    saved_count += 1

            frame_idx += 1

        return manifest_rows
    finally:
        cap.release()


def _read_csv_if_nonempty(csv_path: Path) -> pd.DataFrame:
    if csv_path.exists() and csv_path.stat().st_size > 0:
        return pd.read_csv(csv_path)
    return pd.DataFrame()


def _is_already_processed(existing_inventory: pd.DataFrame, file_path: str, file_hash: str) -> bool:
    required = {"file_path", "sha256", "status", "processing_status"}
    if existing_inventory.empty or not required.issubset(existing_inventory.columns):
        return False

    normalized_paths = existing_inventory["file_path"].astype(str).str.replace("\\", "/", regex=False)
    matches = existing_inventory[
        (normalized_paths == file_path)
        & (existing_inventory["sha256"] == file_hash)
        & (existing_inventory["status"] == "Valid")
        & (existing_inventory["processing_status"] == "Completed")
    ]
    return not matches.empty


def run_pipeline(
    raw_dir: Path,
    frames_dir: Path,
    reports_dir: Path,
    interval_sec: float = 1.0,
    max_frames: int = 40,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Process only new or modified videos and preserve prior reports."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Video folder not found: {raw_dir}")

    inventory_path = reports_dir / "video_inventory.csv"
    manifest_path = reports_dir / "frames_manifest.csv"

    existing_inventory = _read_csv_if_nonempty(inventory_path)
    existing_frames = _read_csv_if_nonempty(manifest_path)

    video_files = sorted(
        path for path in raw_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    new_inventory_rows: list[dict[str, Any]] = []
    new_frame_rows: list[dict[str, Any]] = []
    processed_count = 0
    skipped_count = 0

    for video_path in video_files:
        file_hash = calculate_file_hash(video_path)
        file_path = video_path.as_posix()

        if _is_already_processed(existing_inventory, file_path, file_hash):
            skipped_count += 1
            continue

        print(f"Processing: {video_path.name}")
        info = inspect_video(video_path)
        info["sha256"] = file_hash
        info["processing_status"] = "Pending"

        if not existing_inventory.empty and "file_path" in existing_inventory.columns:
            norm_existing = existing_inventory["file_path"].astype(str).str.replace("\\", "/", regex=False)
            existing_inventory = existing_inventory[norm_existing != file_path]

        if not existing_frames.empty and "video_id" in existing_frames.columns:
            existing_frames = existing_frames[existing_frames["video_id"] != video_path.stem]

        if info["status"] == "Valid":
            try:
                extracted_frames = extract_frames(
                    video_path,
                    output_dir=frames_dir,
                    interval_sec=interval_sec,
                    max_frames=max_frames,
                )
                new_frame_rows.extend(extracted_frames)
                info["processing_status"] = "Completed"
                processed_count += 1
            except Exception as exc:
                info["processing_status"] = "Failed"
                info["error"] = str(exc)
                print(f"Frame extraction failed: {video_path.name}: {exc}")
        else:
            info["processing_status"] = "Invalid"

        new_inventory_rows.append(info)

    new_inventory_df = pd.DataFrame(new_inventory_rows)
    inventory_parts = [df for df in (existing_inventory, new_inventory_df) if not df.empty]
    inventory_df = pd.concat(inventory_parts, ignore_index=True) if inventory_parts else pd.DataFrame(columns=INVENTORY_COLUMNS)

    new_frames_df = pd.DataFrame(new_frame_rows)
    frame_parts = [df for df in (existing_frames, new_frames_df) if not df.empty]
    frames_df = pd.concat(frame_parts, ignore_index=True) if frame_parts else pd.DataFrame(columns=MANIFEST_COLUMNS)

    inventory_df.to_csv(inventory_path, index=False)
    frames_df.to_csv(manifest_path, index=False)

    print(f"New videos processed: {processed_count}")
    print(f"Previously processed videos skipped: {skipped_count}")
    return inventory_df, frames_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VisionForge incremental CCTV video ingestion pipeline.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw_videos"))
    parser.add_argument("--frames-dir", type=Path, default=Path("data/interim/frames"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--interval-sec", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int, default=40)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        raw_dir=args.raw_dir,
        frames_dir=args.frames_dir,
        reports_dir=args.reports_dir,
        interval_sec=args.interval_sec,
        max_frames=args.max_frames,
    )
