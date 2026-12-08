import tempfile
import unittest
from pathlib import Path

from src.emergency_pipeline import SignalController, load_inputs, run_pipeline

PROJECT = Path(__file__).resolve().parents[1]


class PipelineTests(unittest.TestCase):
    def test_load_inputs(self):
        df, center = load_inputs(PROJECT)
        self.assertEqual(len(df), 239)
        self.assertEqual(df["vehicle_id"].nunique(), 6)
        self.assertEqual(int(df["is_emergency"].sum()), 30)
        self.assertEqual(center, (200.0, 200.0))

    def test_pipeline_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "outputs"
            result = run_pipeline(PROJECT, out, priority_threshold_m=200)
            self.assertEqual(result["summary"]["input_records"], 239)
            self.assertTrue((out / "vehicle_priority_results.csv").exists())
            self.assertTrue((out / "signal_state_timeline.csv").exists())
            self.assertTrue((out / "pipeline_summary.json").exists())
            self.assertEqual(len(result["signals"]), result["vehicles"]["time_s"].nunique())
            self.assertTrue(set(result["signals"]["signal_state"]).issubset({
                "NORMAL", "YELLOW", "ALL_RED", "EMERGENCY_GREEN", "RETURN_YELLOW", "RETURN_ALL_RED"
            }))

    def test_controller_sequence(self):
        c = SignalController(yellow_seconds=1, all_red_seconds=1, max_emergency_green=5)
        self.assertEqual(c.update(False), "NORMAL")
        self.assertEqual(c.update(True, 100), "YELLOW")
        self.assertEqual(c.update(True, 90), "ALL_RED")
        self.assertEqual(c.update(True, 80), "EMERGENCY_GREEN")
        # A very small distance alone must not end green while the vehicle is
        # still flagged on the approach/internal junction lane.
        self.assertEqual(c.update(True, 1), "EMERGENCY_GREEN")
        self.assertEqual(c.update(False), "RETURN_YELLOW")

    def test_priority_stops_after_ambulance_leaves_junction(self):
        result = run_pipeline(PROJECT, priority_threshold_m=200)
        vehicles = result["vehicles"]
        ambulance = vehicles[vehicles["vehicle_id"] == "ambulance1"].set_index("time_s")
        # Incoming edge and internal junction lanes remain priority-active.
        self.assertTrue(bool(ambulance.loc[24.0, "priority_active"]))
        self.assertTrue(bool(ambulance.loc[25.0, "priority_active"]))
        self.assertTrue(bool(ambulance.loc[26.0, "priority_active"]))
        # Once on the outgoing C_S edge, the ambulance no longer requests priority.
        self.assertFalse(bool(ambulance.loc[27.0, "priority_active"]))

    def test_controller_returns_to_normal_after_clearance(self):
        result = run_pipeline(PROJECT, priority_threshold_m=200)
        timeline = result["signals"].set_index("time_s")
        self.assertEqual(timeline.loc[16.0, "signal_state"], "EMERGENCY_GREEN")
        self.assertEqual(timeline.loc[27.0, "signal_state"], "RETURN_YELLOW")
        self.assertEqual(timeline.loc[30.0, "signal_state"], "RETURN_ALL_RED")
        self.assertEqual(timeline.loc[32.0, "signal_state"], "NORMAL")

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            run_pipeline(PROJECT, priority_threshold_m=0)


if __name__ == "__main__":
    unittest.main()
