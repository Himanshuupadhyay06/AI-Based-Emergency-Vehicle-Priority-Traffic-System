import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from src.emergency_classifier import validate_classifier_classes, inspect_classification_dataset, normalize_label, classify_video_detections

class EmergencyClassifierTests(unittest.TestCase):
    def test_coco_names_rejected(self):
        with self.assertRaises(ValueError):
            validate_classifier_classes({0: "person", 2: "car", 5: "bus", 7: "truck"})

    def test_explicit_emergency_and_normal_names_accepted(self):
        names = validate_classifier_classes({0: "ambulance", 1: "normal_vehicle", 2: "fire_truck"})
        self.assertEqual(names[0], "ambulance")
        self.assertEqual(names[1], "normal_vehicle")

    def test_label_normalization(self):
        self.assertEqual(normalize_label("Fire Truck"), "fire_truck")
        self.assertEqual(normalize_label("Police-Car"), "police_car")

    def test_classification_adapter_marks_explicit_emergency_candidate(self):
        class FakeProbs:
            top1 = 0
            top1conf = 0.96
        class FakeResult:
            probs = FakeProbs()
        class FakeClassifier:
            names = {0: "ambulance", 1: "normal_vehicle"}
            def predict(self, source, verbose=False):
                return [FakeResult()]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            video = root / "source.mp4"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (64, 64))
            if not writer.isOpened():
                self.skipTest("MP4V writer unavailable in this OpenCV build")
            writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
            writer.release()
            csv_path = root / "detections.csv"
            pd.DataFrame([{"frame_index": 0, "x1": 5, "y1": 5, "x2": 40, "y2": 40, "class_name": "car"}]).to_csv(csv_path, index=False)
            result = classify_video_detections(csv_path, video, root / "fake.pt", model=FakeClassifier())
            row = result["detections"].iloc[0]
            self.assertEqual(row["emergency_classification"], "ambulance")
            self.assertTrue(bool(row["priority_eligible"]))
            self.assertFalse(result["summary"]["priority_controller_enabled"])
            self.assertTrue(Path(result["summary"]["classification_output_csv"]).is_file())

    def test_missing_dataset_not_ready(self):
        with tempfile.TemporaryDirectory() as temp:
            report = inspect_classification_dataset(Path(temp) / "missing")
            self.assertFalse(report["ready"])
            self.assertIn("Dataset folder does not exist.", report["issues"])

    def test_dataset_audit_requires_matching_classes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split in ("train", "val"):
                (root / split / "ambulance").mkdir(parents=True)
                (root / split / "normal_vehicle").mkdir(parents=True)
                (root / split / "ambulance" / "sample.jpg").write_bytes(b"placeholder")
                (root / split / "normal_vehicle" / "sample.jpg").write_bytes(b"placeholder")
            report = inspect_classification_dataset(root)
            self.assertTrue(report["ready"], report["issues"])
            (root / "val" / "police_car").mkdir()
            report = inspect_classification_dataset(root)
            self.assertFalse(report["ready"])
            self.assertTrue(any("class folders do not match" in issue for issue in report["issues"]))

if __name__ == "__main__":
    unittest.main()
