import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from squat_pipeline import (RepCounter, cmd_calibrate, cmd_evaluate, count_reps,
                            frame_features, live_features, KEEP, matched_groups,
                            predict, scores)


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

    @staticmethod
    def features(angles):
        return pd.DataFrame({"knee_angle": angles, "hip_depth": [0.0] * len(angles),
                             "torso_lean": [10.0] * len(angles),
                             "valgus_deviation": [0.0] * len(angles)})

    def test_splits_reps_without_full_lockout(self):
        angles = [170, 120, 75, 110, 137, 110, 80, 120, 170]
        reps = count_reps(self.features(angles), 130, 140)
        self.assertEqual([r["bottom"] for r in reps], [2, 6])

    def test_jitter_does_not_split_a_rep(self):
        angles = [170, 120, 100, 106, 98, 122, 112, 131, 128, 135, 150]
        self.assertEqual(len(count_reps(self.features(angles), 130, 140)), 1)

    def test_front_view_counts_squats_with_straight_looking_knees(self):
        heights = [100, 100, 90, 60, 45, 60, 98, 100, 85, 50, 40, 70, 99]
        valgus = [0, 0, 0.5, 0.04, -0.05, -0.05, 0, 0, 0.5, -0.1, -0.12, -0.1, 0]
        features = self.features([172] * len(heights))
        features["leg_height"], features["valgus_deviation"] = heights, valgus
        reps = count_reps(features, 130, 140, view="front")
        self.assertEqual([r["bottom"] for r in reps], [4, 10])
        self.assertAlmostEqual(reps[0]["max_valgus_deviation"], 0.04)
        self.assertAlmostEqual(reps[0]["min_leg_ratio"], 0.45)
        self.assertAlmostEqual(reps[1]["max_valgus_deviation"], -0.1)
        self.assertEqual(len(count_reps(features, 130, 140)), 0)

    def test_phases(self):
        counter, phases = RepCounter(130, 140), []
        for i, angle in enumerate([170, 120, 80, 85, 110, 150]):
            counter.update(i, {"knee_angle": angle, "hip_depth": 0,
                               "torso_lean": 0, "valgus_deviation": 0})
            phases.append(counter.phase())
        self.assertEqual(phases, ["STANDING", "DESCENT", "DESCENT", "BOTTOM", "ASCENT", "STANDING"])


class FormRuleTests(unittest.TestCase):
    def test_live_features_match_offline_features(self):
        rng = np.random.default_rng(0)
        frames = [{f"{axis}{i}": rng.uniform(0.1, 500) for i in KEEP for axis in "xyv"}
                  for _ in range(5)]
        for size in range(1, 6):
            offline = frame_features(pd.DataFrame(frames[:size])).iloc[-1].to_dict()
            live = live_features(frames[:size])
            for key, value in offline.items():
                self.assertAlmostEqual(live[key], value)

    def test_thresholds_are_inclusive_and_view_specific(self):
        th = {"depth_err": -0.3, "depth_err_front": 0.5, "lean_err": 50.0, "valgus_err": 0.1}
        rep = {"max_hip_depth": -0.3, "min_leg_ratio": 0.5, "max_torso_lean": 50.0,
               "max_valgus_deviation": 0.1}
        self.assertEqual(predict(rep, th, "side"), {"depth_err": 1, "lean_err": 1})
        self.assertEqual(predict(rep, th, "front"), {"depth_err": 1, "valgus_err": 1})
        self.assertEqual(predict(rep, {"depth_err": -0.31}, "side"), {"depth_err": 0})
        self.assertEqual(predict(rep, {"depth_err": -0.3}, "front"), {})

    def test_scores_without_positives_are_undefined(self):
        d = pd.DataFrame([{"view": "side", "depth_err": 0, "max_hip_depth": -0.5}])
        row = scores(d, {"depth_err": -0.3}).iloc[0]
        self.assertTrue(pd.isna(row.f1))
        self.assertEqual(row.false_alarms, 1)

    def test_calibration_skips_one_class_errors(self):
        d = pd.DataFrame([
            {"split": "calib", "view": "side", "max_hip_depth": -0.5, "max_torso_lean": 40,
             "max_valgus_deviation": 0, "depth_err": 1, "lean_err": 0, "valgus_err": None},
            {"split": "calib", "view": "side", "max_hip_depth": 0.1, "max_torso_lean": 41,
             "max_valgus_deviation": 0, "depth_err": 0, "lean_err": 0, "valgus_err": None},
        ])
        with tempfile.TemporaryDirectory() as temp_dir:
            out = Path(temp_dir) / "th.json"
            with patch("squat_pipeline.load_labeled", return_value=d), \
                    contextlib.redirect_stdout(io.StringIO()):
                cmd_calibrate(out=out)
            th = json.loads(out.read_text())
        self.assertEqual(list(th), ["depth_err"])
        self.assertAlmostEqual(th["depth_err"], -0.2)

    def test_matched_groups_hold_other_factors_constant(self):
        clips = pd.DataFrame([
            ("a", "front", "front_0", "bright", "fast"), ("a", "front", "front_0", "dim", "fast"),
            ("a", "front", "front_0", "dim", "slow"),
        ], columns=["person", "view", "camera_angle", "lighting", "speed"])
        groups = list(matched_groups(clips, "lighting"))
        self.assertEqual(len(groups), 1)
        self.assertEqual(set(groups[0][1]["lighting"]), {"bright", "dim"})
        self.assertEqual(groups[0][0]["speed"], "fast")


if __name__ == "__main__":
    unittest.main()
