"""Unit tests for YOLO video tracking and browser-ready fallback logic."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import infer_track


class _DummyBoxes:
    def __init__(self, tid: int) -> None:
        self.cls = torch.tensor([0])
        self.conf = torch.tensor([0.9])
        self.id = torch.tensor([tid])

    def __len__(self) -> int:
        return 1


class _DummyYOLO:
    def __init__(self, _weights: str) -> None:
        self.names = {0: "car", 1: "motorcycle", 2: "bus", 3: "truck"}

    def track(self, source: str, conf: float = 0.35, persist: bool = True, stream: bool = True, verbose: bool = False):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        for tid in (1, 1, 2):
            yield SimpleNamespace(plot=lambda f=frame: f, boxes=_DummyBoxes(tid))


class TestInferTrack(unittest.TestCase):
    def test_track_video_without_ffmpeg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vid_path = root / "sample.mp4"
            weights_path = root / "best.pt"
            out_path = root / "out" / "tracked.mp4"
            weights_path.write_bytes(b"stub")

            writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
            for _ in range(3):
                writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
            writer.release()

            with patch.object(infer_track, "YOLO", _DummyYOLO), patch("shutil.which", return_value=None):
                final_vid, summary_df, tracks_df, _ = infer_track.track_video(
                    vid_path, weights_path, out_path, conf=0.35
                )

            self.assertTrue(final_vid.exists())
            self.assertEqual(int(summary_df.loc[0, "unique_tracked_objects"]), 2)
            self.assertEqual(int(summary_df.loc[0, "total_frame_detections"]), 3)
            self.assertEqual(len(tracks_df), 2)


if __name__ == "__main__":
    unittest.main()
