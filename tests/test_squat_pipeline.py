import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from squat_pipeline import cmd_evaluate, count_reps


class RepCountingTests(unittest.TestCase):
    def test_counts_complete_stand_squat_stand_cycles(self):
        angles = [170] * 5 + [120, 100, 120] + [170] * 5
        angles += [120, 100, 120] + [170] * 5
        features = pd.DataFrame({
            "knee_angle": angles,
            "hip_depth": [0.0] * len(angles),
            "torso_lean": [10.0] * len(angles),
            "valgus_deviation": [0.0] * len(angles),
        })

        reps = count_reps(features, down_angle=130, up_angle=140)

        self.assertEqual(len(reps), 2)
        self.assertLess(reps[0]["min_knee_angle"], 130)
        self.assertLess(reps[1]["start"], reps[1]["end"])

    def test_does_not_count_an_incomplete_descent(self):
        angles = [170] * 5 + [120, 100, 120]
        features = pd.DataFrame({
            "knee_angle": angles,
            "hip_depth": [0.0] * len(angles),
            "torso_lean": [10.0] * len(angles),
            "valgus_deviation": [0.0] * len(angles),
        })

        self.assertEqual(len(count_reps(features, 130, 140)), 0)

    def test_evaluate_reports_rep_counts_when_form_thresholds_are_missing(self):
        data = pd.DataFrame([
            {"clip": "clip01", "rep": 1, "split": "test"},
            {"clip": "clip02", "rep": 1, "split": "test"},
        ])
        with tempfile.TemporaryDirectory() as temp_dir:
            pd.DataFrame([
                {"clip": "clip01", "split": "test", "true_reps": 1},
                {"clip": "clip02", "split": "test", "true_reps": 2},
            ]).to_csv(Path(temp_dir) / "clips.csv", index=False)
            original_cwd = os.getcwd()
            try:
                os.chdir(temp_dir)
                output = io.StringIO()
                with patch("squat_pipeline.load_labeled", return_value=data):
                    with contextlib.redirect_stdout(output):
                        cmd_evaluate()
            finally:
                os.chdir(original_cwd)

        report = output.getvalue()
        self.assertIn("Test rep counting: mean abs error 0.50 reps/clip", report)
        self.assertIn("Form-error F1 and robustness metrics skipped", report)
        self.assertNotIn("== Overall test set ==", report)


if __name__ == "__main__":
    unittest.main()
