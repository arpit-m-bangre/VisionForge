"""Unit tests for incremental CCTV ingestion, corrupt-file handling, and SHA-256 skipping."""

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video_pipeline import calculate_file_hash, inspect_video, run_pipeline


class TestVideoPipeline(unittest.TestCase):
    def _write_dummy_mp4(self, path: Path, num_frames: int = 20, fps: float = 10.0) -> None:
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
        try:
            for idx in range(num_frames):
                frame = np.full((240, 320, 3), (idx * 10) % 255, dtype=np.uint8)
                writer.write(frame)
        finally:
            writer.release()

    def test_valid_corrupt_and_incremental_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            frames_dir = root / "frames"
            reports_dir = root / "reports"
            raw_dir.mkdir(parents=True)

            valid_clip = raw_dir / "clip_01.mp4"
            self._write_dummy_mp4(valid_clip, num_frames=20, fps=10.0)

            corrupt_clip = raw_dir / "corrupt_clip.mp4"
            corrupt_clip.write_bytes(b"not-a-valid-mp4-stream")

            inv_df, frm_df = run_pipeline(
                raw_dir=raw_dir,
                frames_dir=frames_dir,
                reports_dir=reports_dir,
                interval_sec=1.0,
                max_frames=10,
            )

            self.assertEqual(len(inv_df), 2)
            statuses = dict(zip(inv_df["filename"], inv_df["status"]))
            self.assertEqual(statuses["clip_01.mp4"], "Valid")
            self.assertEqual(statuses["corrupt_clip.mp4"], "Invalid")
            self.assertEqual(len(frm_df), 2)
            self.assertTrue((reports_dir / "video_inventory.csv").exists())
            self.assertTrue((reports_dir / "frames_manifest.csv").exists())

            # Second run should skip unchanged Completed valid clip without losing rows
            inv_df_2, frm_df_2 = run_pipeline(
                raw_dir=raw_dir,
                frames_dir=frames_dir,
                reports_dir=reports_dir,
                interval_sec=1.0,
                max_frames=10,
            )
            self.assertEqual(len(inv_df_2), 2)
            self.assertEqual(len(frm_df_2), 2)

    def test_hash_and_empty_file_inspection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty_file = Path(tmp) / "empty.mp4"
            empty_file.write_bytes(b"")

            rec = inspect_video(empty_file)
            self.assertEqual(rec["status"], "Invalid")
            self.assertEqual(rec["error"], "File is empty")
            self.assertEqual(len(calculate_file_hash(empty_file)), 64)


if __name__ == "__main__":
    unittest.main()
