"""VisionForge: Automated YOLO Label QA & Video-Level Leak-Free Dataset Split."""

from __future__ import annotations

import argparse
import math
import shutil
import sys
from pathlib import Path

import cv2
import pandas as pd
import yaml

VALID_CLASSES = {0, 1, 2, 3}
CLASS_NAMES = {0: "car", 1: "motorcycle", 2: "bus", 3: "truck"}


def validate_dataset(
    frames_dir: Path,
    labels_dir: Path,
    reports_dir: Path,
) -> tuple[list[tuple[Path, Path]], pd.DataFrame, dict[int, int]]:
    """Check image/label pairs, schema, class IDs, and normalized box bounds."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    issues: list[dict[str, object]] = []
    valid_pairs: list[tuple[Path, Path]] = []
    class_counts = {cid: 0 for cid in VALID_CLASSES}

    # Inspect only non-empty label files (frames that were actually annotated)
    label_files = sorted(
        p for p in labels_dir.rglob("*.txt")
        if p.is_file() and p.read_text(encoding="utf-8").strip()
    )

    for lbl_path in label_files:
        frame_id = lbl_path.stem
        img_path = frames_dir / f"{frame_id}.jpg"

        if not img_path.exists():
            issues.append({"frame_id": frame_id, "line_num": 0, "issue": "Missing image file"})
            continue

        img = cv2.imread(str(img_path))
        if img is None or img.size == 0:
            issues.append({"frame_id": frame_id, "line_num": 0, "issue": "Corrupted/unreadable image"})
            continue

        lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        frame_has_error = False

        for line_num, line in enumerate(lines, start=1):
            parts = line.split()
            if len(parts) != 5:
                issues.append(
                    {"frame_id": frame_id, "line_num": line_num, "issue": f"Expected 5 columns, got {len(parts)}"}
                )
                frame_has_error = True
                continue

            try:
                cid = int(parts[0])
                x_c, y_c, w, h = (float(v) for v in parts[1:])
            except ValueError:
                issues.append({"frame_id": frame_id, "line_num": line_num, "issue": "Non-numeric label value"})
                frame_has_error = True
                continue

            if cid not in VALID_CLASSES:
                issues.append({"frame_id": frame_id, "line_num": line_num, "issue": f"Invalid class_id={cid}"})
                frame_has_error = True
                continue

            coords = (x_c, y_c, w, h)
            if any(math.isnan(v) or math.isinf(v) for v in coords):
                issues.append({"frame_id": frame_id, "line_num": line_num, "issue": "NaN or Inf coordinate"})
                frame_has_error = True
                continue

            if not (0.0 <= x_c <= 1.0 and 0.0 <= y_c <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                issues.append({"frame_id": frame_id, "line_num": line_num, "issue": f"Box out of bounds: {coords}"})
                frame_has_error = True
                continue

            class_counts[cid] += 1

        if not frame_has_error:
            valid_pairs.append((img_path, lbl_path))

    qa_df = pd.DataFrame(issues, columns=["frame_id", "line_num", "issue"])
    qa_df.to_csv(reports_dir / "qa_report.csv", index=False)
    return valid_pairs, qa_df, class_counts


def build_leak_free_split(
    valid_pairs: list[tuple[Path, Path]],
    output_dir: Path,
    reports_dir: Path,
) -> pd.DataFrame:
    """Split clean pairs by source clip without frame leakage: clip_01 -> train, others -> val/test."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    if output_dir.exists():
        shutil.rmtree(output_dir)

    for split in ("train", "val", "test"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    clip_01 = sorted(
        [(img, lbl) for img, lbl in valid_pairs if img.stem.startswith("clip_01")],
        key=lambda pair: pair[0].stem,
    )
    held_out = sorted(
        [(img, lbl) for img, lbl in valid_pairs if not img.stem.startswith("clip_01")],
        key=lambda pair: pair[0].stem,
    )

    mid = len(held_out) // 2
    splits = {
        "train": clip_01,
        "val": held_out[:mid],
        "test": held_out[mid:],
    }

    dist_rows: list[dict[str, object]] = []
    for split_name, pairs in splits.items():
        counts = {name: 0 for name in CLASS_NAMES.values()}
        for img_path, lbl_path in pairs:
            shutil.copy2(img_path, output_dir / "images" / split_name / img_path.name)
            shutil.copy2(lbl_path, output_dir / "labels" / split_name / lbl_path.name)

            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    cid = int(line.split()[0])
                    counts[CLASS_NAMES[cid]] += 1

        dist_rows.append({"split": split_name, "frames": len(pairs), **counts})

    dataset_yaml = {
        "path": output_dir.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": CLASS_NAMES,
    }
    (output_dir / "dataset.yaml").write_text(
        yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8"
    )

    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(reports_dir / "split_distribution.csv", index=False)
    return dist_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VisionForge automated QA and leak-free dataset splitter.")
    parser.add_argument("--frames-dir", type=Path, default=Path("data/interim/frames"))
    parser.add_argument("--labels-dir", type=Path, default=Path("data/interim/cvat_export/labels"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/dataset_v1"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    valid_pairs, qa_df, _ = validate_dataset(args.frames_dir, args.labels_dir, args.reports_dir)
    if not qa_df.empty:
        print("QA FAILED! Fix issues in reports/qa_report.csv first:")
        print(qa_df.to_string(index=False))
        sys.exit(1)

    dist_df = build_leak_free_split(valid_pairs, args.output_dir, args.reports_dir)
    print("QA PASSED! Leak-free dataset built:")
    print(dist_df.to_string(index=False))
