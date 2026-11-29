import json
import tempfile
import unittest
from pathlib import Path

from session_store import SessionRecorder


class SessionRecorderTests(unittest.TestCase):
    def test_saves_metrics_only_after_stopping(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            recorder = SessionRecorder(temp_dir)
            recorder.start("side")
            recorder.record_rep(87.5)

            with self.assertRaises(RuntimeError):
                recorder.save()

            recorder.stop()
            path = recorder.save()
            saved = json.loads(Path(path).read_text(encoding="utf-8"))

        self.assertEqual(saved["view"], "side")
        self.assertEqual(saved["recording_mode"], "metrics_only")
        self.assertEqual(saved["rep_count"], 1)
        self.assertEqual(saved["reps"][0]["rep"], 1)
        self.assertEqual(saved["reps"][0]["min_knee_angle"], 87.5)
        self.assertNotIn("video", saved)
        self.assertFalse(recorder.has_pending)

    def test_requires_saving_before_starting_another_session(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            recorder = SessionRecorder(temp_dir)
            recorder.start("front")
            recorder.stop()

            with self.assertRaises(RuntimeError):
                recorder.start("side")

            recorder.save()
            recorder.start("side")

        self.assertTrue(recorder.is_active)


if __name__ == "__main__":
    unittest.main()
