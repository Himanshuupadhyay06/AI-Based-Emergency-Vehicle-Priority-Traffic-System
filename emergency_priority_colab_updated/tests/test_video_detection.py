import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.video_detection import detections_from_result, run_video_detection


class FakeBox:
    def __init__(self):
        self.cls = np.array([2])
        self.conf = np.array([0.91])
        self.xyxy = np.array([[10.0, 11.0, 50.0, 60.0]])
        self.id = np.array([7])


class FakeResult:
    names = {2: "car"}

    def __init__(self, frame):
        self.boxes = [FakeBox()]
        self._frame = frame

    def plot(self):
        return self._frame.copy()


class FakeModel:
    names = {2: "car"}

    def track(self, source, **kwargs):
        return [FakeResult(source)]


class VideoDetectionTests(unittest.TestCase):
    def test_result_conversion_keeps_emergency_disabled(self):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        rows = detections_from_result(FakeResult(frame), {2: "car"}, 3, 0.5)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["class_name"], "car")
        self.assertEqual(rows[0]["track_id"], 7)
        self.assertEqual(rows[0]["emergency_classification"], "NOT_CLASSIFIED")
        self.assertFalse(rows[0]["priority_eligible"])

    def test_video_pipeline_writes_outputs_without_yolo_install(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            video = root / "tiny.mp4"
            writer = cv2.VideoWriter(
                str(video), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (64, 64)
            )
            if not writer.isOpened():
                self.skipTest("MP4V writer unavailable in this OpenCV build")
            for i in range(4):
                writer.write(np.full((64, 64, 3), i * 20, dtype=np.uint8))
            writer.release()

            result = run_video_detection(
                project_dir=root,
                video_path=video,
                model_path=root / "fake-weights.pt",
                output_dir=root / "outputs",
                model=FakeModel(),
                max_frames=2,
            )
            self.assertEqual(result["summary"]["frames_inferred"], 2)
            self.assertEqual(result["summary"]["detection_rows"], 2)
            self.assertFalse(result["summary"]["priority_activation_enabled"])
            for path in result["summary"]["outputs"].values():
                self.assertTrue(Path(path).is_file(), path)

    def test_invalid_frame_stride_rejected(self):
        with self.assertRaises(ValueError):
            run_video_detection(frame_stride=0, model=FakeModel())


if __name__ == "__main__":
    unittest.main()
