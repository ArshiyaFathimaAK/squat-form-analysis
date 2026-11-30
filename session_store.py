import json
import time
from datetime import datetime, timezone
from pathlib import Path


class SessionRecorder:
    def __init__(self, output_dir="sessions"):
        self.output_dir = Path(output_dir)
        self.active_session = None
        self.pending_session = None
        self._started_monotonic = None

    @property
    def is_active(self):
        return self.active_session is not None

    @property
    def has_pending(self):
        return self.pending_session is not None

    def start(self, view):
        if view not in ("side", "front"):
            raise ValueError("view must be 'side' or 'front'")
        if self.is_active:
            raise RuntimeError("A session is already active.")
        if self.has_pending:
            raise RuntimeError("Save the completed session before starting another.")

        now = datetime.now(timezone.utc)
        session_id = now.strftime("%Y%m%dT%H%M%S_%fZ")
        self.active_session = {
            "session_id": session_id,
            "started_at": now.isoformat(timespec="seconds"),
            "view": view,
            "recording_mode": "metrics_only",
            "reps": [],
        }
        self._started_monotonic = time.monotonic()

    def record_rep(self, min_knee_angle):
        if not self.is_active:
            raise RuntimeError("Start a session before recording repetitions.")
        self.active_session["reps"].append({
            "rep": len(self.active_session["reps"]) + 1,
            "elapsed_seconds": round(time.monotonic() - self._started_monotonic, 3),
            "min_knee_angle": round(float(min_knee_angle), 2),
        })

    def stop(self, performance=None):
        if not self.is_active:
            raise RuntimeError("There is no active session to stop.")

        now = datetime.now(timezone.utc)
        self.active_session["ended_at"] = now.isoformat(timespec="seconds")
        self.active_session["duration_seconds"] = round(
            time.monotonic() - self._started_monotonic, 3
        )
        self.active_session["rep_count"] = len(self.active_session["reps"])
        if performance is not None:
            self.active_session["performance"] = performance
        self.pending_session = self.active_session
        self.active_session = None
        self._started_monotonic = None

    def save(self):
        if not self.has_pending:
            raise RuntimeError("Stop the active session before saving it.")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        filename = f"session_{self.pending_session['session_id']}.json"
        path = self.output_dir / filename
        with path.open("x", encoding="utf-8") as output:
            json.dump(self.pending_session, output, indent=2)
            output.write("\n")
        self.pending_session = None
        return path
