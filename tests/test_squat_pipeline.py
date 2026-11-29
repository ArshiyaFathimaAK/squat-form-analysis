import unittest

import pandas as pd

from squat_pipeline import count_reps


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


if __name__ == "__main__":
    unittest.main()
