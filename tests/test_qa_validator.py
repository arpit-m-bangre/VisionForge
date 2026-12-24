"""Unit tests for YOLO dataset QA validation and leak-free video splitting."""

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qa_validator import build_leak_free_split, validate_dataset


class TestQAValidator(unittest.TestCase):
    def _create_pair(self, frames_dir: Path, labels_dir: Path, stem: str, label_text: str) -> None:
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        cv2.imwrite(str(frames_dir / f"{stem}.jpg"), img)
        (labels_dir / f"{stem}.txt").write_text(label_text, encoding="utf-8")

    def test_valid_pairs_and_leak_free_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames_dir = root / "frames"
            labels_dir = root / "labels"
            reports_dir = root / "reports"
            output_dir = root / "dataset_v1"
            frames_dir.mkdir(parents=True)
            labels_dir.mkdir(parents=True)

            self._create_pair(frames_dir, labels_dir, "clip_01_f000000", "0 0.5 0.5 0.2 0.2\n")
            self._create_pair(frames_dir, labels_dir, "clip_02_f000000", "3 0.4 0.5 0.3 0.2\n")
            self._create_pair(frames_dir, labels_dir, "clip_02_f000030", "1 0.6 0.6 0.1 0.1\n")

            valid_pairs, qa_df, counts = validate_dataset(frames_dir, labels_dir, reports_dir)
            self.assertTrue(qa_df.empty)
            self.assertEqual(len(valid_pairs), 3)
            self.assertEqual(counts[0], 1)
            self.assertEqual(counts[1], 1)
            self.assertEqual(counts[3], 1)

            dist_df = build_leak_free_split(valid_pairs, output_dir, reports_dir)
            split_frames = dict(zip(dist_df["split"], dist_df["frames"]))
            self.assertEqual(split_frames, {"train": 1, "val": 1, "test": 1})
            self.assertTrue((output_dir / "dataset.yaml").exists())

    def test_fault_injection_caught(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames_dir = root / "frames"
            labels_dir = root / "labels"
            reports_dir = root / "reports"
            frames_dir.mkdir(parents=True)
            labels_dir.mkdir(parents=True)

            self._create_pair(
                frames_dir,
                labels_dir,
                "clip_01_f000000",
                "9 0.5 0.5 0.2 0.2\n0 1.45 0.5 0.2 0.2\n",
            )

            valid_pairs, qa_df, _ = validate_dataset(frames_dir, labels_dir, reports_dir)
            self.assertEqual(len(valid_pairs), 0)
            self.assertEqual(len(qa_df), 2)
            issues = " | ".join(qa_df["issue"].tolist())
            self.assertIn("Invalid class_id=9", issues)
            self.assertIn("Box out of bounds", issues)


if __name__ == "__main__":
    unittest.main()
