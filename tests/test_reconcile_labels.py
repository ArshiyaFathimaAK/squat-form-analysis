import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from squat_pipeline import load_labeled


ROOT = Path(__file__).resolve().parents[1]


class ReconcileLabelTests(unittest.TestCase):
    def test_requires_and_applies_adjudication_before_consensus(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "annotations").mkdir()
            pd.DataFrame([{
                "clip": "clip01",
                "rep": 1,
                "bottom_s": 1.2,
                "min_knee_angle": 112.0,
                "max_torso_lean": 20.0,
                "max_valgus_deviation": 0.02,
            }]).to_csv(root / "reps_to_label.csv", index=False)
            pd.DataFrame([{
                "clip": "clip01",
                "person": "participant",
                "view": "front",
                "camera_angle": "front_0",
                "lighting": "bright",
                "speed": "normal",
                "true_reps": 1,
                "split": "calib",
            }]).to_csv(root / "clips.csv", index=False)

            columns = ["clip", "rep", "view", "bottom_s", "depth_err",
                       "lean_err", "valgus_err", "notes"]
            values = [
                ["clip01", 1, "front", 1.2, 1, "", 0, ""],
                ["clip01", 1, "front", 1.2, 0, "", 0, ""],
            ]
            for name, row in zip(("annotator_1.csv", "annotator_2.csv"), values):
                with (root / "annotations" / name).open("w", newline="", encoding="utf-8") as file:
                    writer = csv.writer(file)
                    writer.writerow(columns)
                    writer.writerow(row)

            command = [sys.executable, str(ROOT / "reconcile_labels.py")]
            first = subprocess.run(command, cwd=root, capture_output=True, text=True)
            self.assertNotEqual(first.returncode, 0)
            self.assertIn("Found 1 disagreements", first.stdout + first.stderr)
            self.assertFalse((root / "labels.csv").exists())

            adjudication_path = root / "annotations" / "adjudication.csv"
            adjudication = pd.read_csv(adjudication_path)
            adjudication.loc[0, "adjudicated"] = 1
            adjudication.to_csv(adjudication_path, index=False)
            second = subprocess.run(command, cwd=root, capture_output=True, text=True)

            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            consensus = pd.read_csv(root / "labels.csv")
            self.assertEqual(int(consensus.loc[0, "depth_err"]), 1)
            self.assertEqual(int(consensus.loc[0, "valgus_err"]), 0)
            self.assertEqual(float(consensus.loc[0, "min_knee_angle"]), 112.0)
            previous_dir = os.getcwd()
            try:
                os.chdir(root)
                loaded = load_labeled()
            finally:
                os.chdir(previous_dir)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(int(loaded.loc[0, "depth_err"]), 1)


if __name__ == "__main__":
    unittest.main()
