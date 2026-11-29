"""
Squat form analysis pipeline (CS 4391 project)
MediaPipe Pose -> joint angles -> rep segmentation -> rule-based errors -> evaluation.

pip install mediapipe opencv-python numpy pandas
Model file: download pose_landmarker_full.task from the MediaPipe Pose Landmarker page
and put it next to this script.

Usage:
  python squat_pipeline.py extract  videos/            # landmarks -> landmarks/<clip>.csv
  python squat_pipeline.py reps                         # rep segmentation + features -> reps_to_label.csv
  (fill in the 0/1 label columns in reps_to_label.csv and save it as labels.csv; fill clips.csv)
  python squat_pipeline.py calibrate                    # fit thresholds on split=calib clips -> thresholds.json
  python squat_pipeline.py evaluate                     # P/R/F1 on split=test + robustness table
  python squat_pipeline.py live                         # webcam real-time feedback + FPS/latency
"""
import sys, json, time, glob, os
os.environ.setdefault("GLOG_minloglevel", "2")       # hide MediaPipe INFO/WARNING spam
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
try:
    import pandas as pd
except ModuleNotFoundError:
    sys.exit("Missing dependency 'pandas'. Install it with: python -m pip install pandas")
import cv2
from session_store import SessionRecorder

MODEL = "pose_landmarker_full.task"
# MediaPipe landmark indices
L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 11, 12, 23, 24, 25, 26, 27, 28
KEEP = [L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK]
ERRORS = ["depth_err", "valgus_err", "lean_err"]
# which camera views can see which error (depth shows in both: hip drops toward knee level)
VIEW_FOR = {"depth_err": ("side", "front"), "lean_err": ("side",), "valgus_err": ("front",)}


def make_landmarker():
    if not os.path.exists(MODEL):
        sys.exit(f"Missing {MODEL}. Run setup.bat (Windows) or setup.sh (Mac/Linux) first.")
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    opts = vision.PoseLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO, num_poses=1)
    return mp, vision.PoseLandmarker.create_from_options(opts)


def frame_landmarks(mp, lm, frame_bgr, ts_ms, max_dimension=640):
    """Return dict of pixel coords + visibility for the joints we use, or None."""
    h, w = frame_bgr.shape[:2]
    scale = min(1.0, max_dimension / max(h, w))
    if scale < 1:
        frame_bgr = cv2.resize(
            frame_bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
        )
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    res = lm.detect_for_video(img, ts_ms)
    if not res.pose_landmarks:
        return None
    p = res.pose_landmarks[0]
    out = {}
    for i in KEEP:
        out[f"x{i}"], out[f"y{i}"], out[f"v{i}"] = p[i].x * w, p[i].y * h, p[i].visibility
    return out


# ---------------------------------------------------------------- geometry
def angle(a, b, c):
    """Angle ABC in degrees; a, b, c are (N,2) arrays."""
    ba, bc = a - b, c - b
    cos = (ba * bc).sum(1) / (np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def pt(df, i):
    return df[[f"x{i}", f"y{i}"]].to_numpy(float)


def frame_features(df):
    """Per-frame features. Uses the body side the camera sees best (higher visibility)."""
    left = df[[f"v{L_HIP}", f"v{L_KNEE}", f"v{L_ANK}"]].mean().mean()
    right = df[[f"v{R_HIP}", f"v{R_KNEE}", f"v{R_ANK}"]].mean().mean()
    sh, hip, knee, ank = (L_SH, L_HIP, L_KNEE, L_ANK) if left >= right else (R_SH, R_HIP, R_KNEE, R_ANK)
    f = pd.DataFrame(index=df.index)
    f["knee_angle"] = angle(pt(df, hip), pt(df, knee), pt(df, ank))
    # torso lean from vertical (0 = upright). Proxy for "rounded back": MediaPipe has no spine points.
    v = pt(df, sh) - pt(df, hip)
    f["torso_lean"] = np.degrees(np.arctan2(np.abs(v[:, 0]), -v[:, 1]))
    # hip below knee, normalized by thigh length (>0 means hip crease below knee = full depth)
    thigh = np.linalg.norm(pt(df, hip) - pt(df, knee), axis=1) + 1e-9
    f["hip_depth"] = (pt(df, hip)[:, 1] - pt(df, knee)[:, 1]) / thigh
    # The inward knee displacement from the hip-to-ankle line, normalized by
    # leg length. Positive values indicate medial movement toward the body midline.
    mid_x = (df[f"x{L_HIP}"].to_numpy(float) + df[f"x{R_HIP}"].to_numpy(float)) / 2

    def medial_deviation(hip_i, knee_i, ank_i):
        hip_pt, knee_pt, ank_pt = pt(df, hip_i), pt(df, knee_i), pt(df, ank_i)
        fraction = (knee_pt[:, 1] - hip_pt[:, 1]) / (ank_pt[:, 1] - hip_pt[:, 1] + 1e-9)
        line_x = hip_pt[:, 0] + np.clip(fraction, 0, 1) * (ank_pt[:, 0] - hip_pt[:, 0])
        inward = np.sign(mid_x - hip_pt[:, 0])
        leg_length = np.linalg.norm(ank_pt - hip_pt, axis=1) + 1e-9
        return (knee_pt[:, 0] - line_x) * inward / leg_length

    left_valgus = medial_deviation(L_HIP, L_KNEE, L_ANK)
    right_valgus = medial_deviation(R_HIP, R_KNEE, R_ANK)
    f["valgus_deviation"] = np.maximum(left_valgus, right_valgus)
    # Retain this width ratio as a diagnostic feature, not the valgus classifier.
    kw = np.abs(df[f"x{L_KNEE}"] - df[f"x{R_KNEE}"])
    aw = np.abs(df[f"x{L_ANK}"] - df[f"x{R_ANK}"]) + 1e-9
    f["knee_ankle_ratio"] = kw / aw
    return f.rolling(5, center=True, min_periods=1).mean()  # smooth jitter


# ---------------------------------------------------------------- rep counting
class RepCounter:
    """Knee-angle state machine with hysteresis: UP -> DOWN when < down_t, back UP when > up_t."""
    def __init__(self, down_t=140, up_t=160):
        self.down_t, self.up_t, self.state, self.cur = down_t, up_t, "UP", None

    def update(self, i, feats):
        """feats: dict of current-frame features. Returns finished rep dict or None."""
        ka = feats["knee_angle"]
        if self.state == "UP" and ka < self.down_t:
            self.state, self.cur = "DOWN", {"start": i, "bottom": i, "min_knee_angle": ka,
                                            "max_hip_depth": feats["hip_depth"],
                                            "max_torso_lean": feats["torso_lean"],
                                            "max_valgus_deviation": feats["valgus_deviation"]}
        elif self.state == "DOWN":
            c = self.cur
            if ka < c["min_knee_angle"]:
                c["min_knee_angle"], c["bottom"] = ka, i
            c["max_hip_depth"] = max(c["max_hip_depth"], feats["hip_depth"])
            c["max_torso_lean"] = max(c["max_torso_lean"], feats["torso_lean"])
            c["max_valgus_deviation"] = max(c["max_valgus_deviation"], feats["valgus_deviation"])
            if ka > self.up_t:
                self.state, c["end"] = "UP", i
                self.cur = None
                return c
        return None


# ---------------------------------------------------------------- rules
def predict(rep, th, view):
    """Rule-based errors. Only predicts errors visible from this view."""
    p = {"depth_err": int(rep["min_knee_angle"] > th["depth_err"])}
    if view == "side":
        p["lean_err"] = int(rep["max_torso_lean"] > th["lean_err"])
    if view == "front":
        p["valgus_err"] = int(rep["max_valgus_deviation"] > th["valgus_err"])
    return p


FEATURE_FOR = {"depth_err": ("min_knee_angle", ">"), "lean_err": ("max_torso_lean", ">"),
               "valgus_err": ("max_valgus_deviation", ">")}
ROBUSTNESS_BASELINES = {
    "camera_angle": "side_90",
    "lighting": "bright",
    "speed": "normal",
    "person": "anthony",
}
DEFAULT_TH = {"depth_err": 100.0, "lean_err": 45.0, "valgus_err": 0.05}
DEFAULT_REP_TH = {"down_angle": 140.0, "up_angle": 160.0}


def prf(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    tp = int(((y == 1) & (yhat == 1)).sum()); fp = int(((y == 0) & (yhat == 1)).sum())
    fn = int(((y == 1) & (yhat == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f, int(y.sum())


def count_reps(features, down_angle, up_angle):
    counter = RepCounter(down_t=down_angle, up_t=up_angle)
    reps = []
    for idx in range(len(features)):
        rep = counter.update(idx, features.iloc[idx].to_dict())
        if rep:
            reps.append(rep)
    return reps


# ---------------------------------------------------------------- commands
def cmd_extract(video_dir):
    os.makedirs("landmarks", exist_ok=True)
    mp, lm = make_landmarker()
    exts = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm")
    vids = sorted(p for p in glob.glob(os.path.join(video_dir, "*")) if p.lower().endswith(exts))
    if not vids:
        sys.exit(f"No videos found in {video_dir}")
    for path in vids:
        clip = os.path.splitext(os.path.basename(path))[0]
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        rows, i = [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            d = frame_landmarks(mp, lm, frame, int(i * 1000 / fps))
            if d:
                d.update(frame=i, t=i / fps); rows.append(d)
            i += 1
        cap.release()
        pd.DataFrame(rows).to_csv(f"landmarks/{clip}.csv", index=False)
        print(f"{clip}: {i} frames, pose found in {len(rows)}")
        mp, lm = make_landmarker()  # fresh timestamps per video


def cmd_reps():
    clips = pd.read_csv("clips.csv") if os.path.exists("clips.csv") else pd.DataFrame()
    metadata = clips.set_index("clip") if not clips.empty else pd.DataFrame()
    data = {}
    for path in sorted(glob.glob("landmarks/*.csv")):
        clip = os.path.splitext(os.path.basename(path))[0]
        if clip in ("kwon_8", "kwon_9"):
            clip = clip.replace("_", "_0")
        if os.path.getsize(path) < 10:
            print(f"{clip}: empty landmarks file, skipped")
            continue
        df = pd.read_csv(path)
        if not df.empty:
            data[clip] = (df, frame_features(df))

    candidates = []
    if not metadata.empty and {"split", "true_reps"}.issubset(metadata.columns):
        calibration_clips = [
            clip for clip in data
            if clip in metadata.index and metadata.loc[clip, "split"] == "calib"
        ]
        if calibration_clips:
            for down in range(110, 151, 5):
                for up in range(down + 10, 171, 5):
                    error = sum(
                        abs(len(count_reps(data[clip][1], down, up))
                            - int(metadata.loc[clip, "true_reps"]))
                        for clip in calibration_clips
                    )
                    candidates.append((error, down, up))

    if candidates:
        # Lower transition angles break calibration ties in favor of detecting
        # shallow or fast repetitions without consulting held-out clip counts.
        error, down, up = min(candidates)
        rep_th = {"down_angle": float(down), "up_angle": float(up)}
        print(f"Rep thresholds from calibration clips: down={down}, up={up} "
              f"(calibration count error={error})")
    else:
        rep_th = DEFAULT_REP_TH.copy()
        print("No calibration clips available; using default repetition thresholds.")
    with open("rep_thresholds.json", "w") as f:
        json.dump(rep_th, f, indent=2)

    out = []
    for clip, (df, features) in sorted(data.items()):
        reps = count_reps(features, rep_th["down_angle"], rep_th["up_angle"])
        for n, rep in enumerate(reps, 1):
            out.append({"clip": clip, "rep": n,
                        "start_s": round(df.t.iloc[rep["start"]], 2),
                        "bottom_s": round(df.t.iloc[rep["bottom"]], 2),
                        "end_s": round(df.t.iloc[rep["end"]], 2),
                        **{k: round(v, 3) for k, v in rep.items()
                           if k not in ("start", "bottom", "end")},
                        "depth_err": "", "valgus_err": "", "lean_err": ""})
        print(f"{clip}: {len(reps)} reps detected")
    pd.DataFrame(out).to_csv("reps_to_label.csv", index=False)
    print("Wrote reps_to_label.csv -> manually verify counts and label errors")


def load_labeled():
    if not os.path.exists("labels.csv"):
        sys.exit("Missing consensus labels.csv. Fill both annotator files and run reconcile_labels.py first.")
    reps = pd.read_csv(
        "labels.csv",
        dtype={error: str for error in ERRORS},
        keep_default_na=False,
    )
    clips = pd.read_csv("clips.csv")  # clip, person, view, lighting, speed, camera_angle, split, true_reps
    required = {"clip", "rep", *ERRORS}
    if not required.issubset(reps.columns):
        sys.exit("labels.csv must include clip, rep, depth_err, valgus_err, and lean_err.")
    merged = reps.merge(clips, on="clip", validate="many_to_one")
    normalized_labels = {error: [] for error in ERRORS}
    for row in merged.itertuples(index=False):
        visible = VIEW_FOR
        for error in ERRORS:
            value = str(getattr(row, error)).strip().upper()
            can_assess = row.view in visible[error]
            if can_assess and value not in ("0", "1", "NA"):
                sys.exit(f"Missing/invalid {error} label for {row.clip}, rep {row.rep}.")
            if not can_assess and value:
                sys.exit(f"{error} is not assessed from {row.view} view ({row.clip}, rep {row.rep}).")
            normalized_labels[error].append(
                np.nan if value in ("", "NA") else int(value)
            )
    for error, values in normalized_labels.items():
        merged[error] = values
    return merged


def cmd_calibrate():
    d = load_labeled(); cal = d[d.split == "calib"]
    th = {}
    for err, (feat, op) in FEATURE_FOR.items():
        sub = cal[cal.view.isin(VIEW_FOR[err])].dropna(subset=[err])
        classes = set(sub[err].unique())
        if classes != {0, 1}:
            missing = sorted({0, 1} - classes)
            sys.exit(
                f"Calibration set needs both correct and error examples for {err}; "
                f"found {sorted(classes)}, missing {missing}. Add independently "
                "labeled examples to the calibration split; do not move held-out "
                "test examples into calibration."
            )
        best = (-1, -1, DEFAULT_TH[err])
        for t in np.unique(sub[feat]):
            yhat = (sub[feat] >= t) if op == ">" else (sub[feat] <= t)
            p, r, f, _ = prf(sub[err], yhat.astype(int))
            if (f, r) > best[:2]:  # max F1, tie-break on recall (your key metric)
                best = (f, r, float(t))
        th[err] = best[2]
        print(f"{err}: threshold {feat} {op}= {best[2]:.3f}  (calib F1={best[0]:.2f}, R={best[1]:.2f})")
    # store as strict thresholds used by predict()
    eps = {"depth_err": -1e-6, "lean_err": -1e-6, "valgus_err": 1e-6}
    json.dump({k: v + eps[k] for k, v in th.items()}, open("thresholds.json", "w"), indent=2)


def scores(d, th):
    rows = []
    for err in ERRORS:
        sub = d[d.view.isin(VIEW_FOR[err])].dropna(subset=[err])
        if sub.empty:
            continue
        yhat = [predict(r, th, r["view"])[err] for _, r in sub.iterrows()]
        p, r, f, n = prf(sub[err].astype(int), yhat)
        rows.append({"error": err, "precision": p, "recall": r, "f1": f, "positives": n, "reps": len(sub)})
    return pd.DataFrame(rows)


def cmd_evaluate():
    d = load_labeled()
    # rep counting accuracy
    det = d.groupby("clip").rep.max().rename("detected")
    clips = pd.read_csv("clips.csv").set_index("clip")
    cnt = clips[clips.split == "test"].join(det)
    cnt["abs_err"] = (cnt.detected - cnt.true_reps).abs()
    print(f"\nTest rep counting: mean abs error {cnt.abs_err.mean():.2f} reps/clip, "
          f"exact on {(cnt.abs_err == 0).mean():.0%} of clips")
    if "intentional_form_error" in clips:
        intentional = clips[
            (clips.split == "test") & (clips.intentional_form_error == 1)
        ]
        if not intentional.empty:
            print(
                "Intentional form-error test clips (rep counts still evaluated normally): "
                + ", ".join(intentional.index.astype(str))
            )
    if not os.path.exists("thresholds.json"):
        print(
            "\nForm-error F1 and robustness metrics skipped: thresholds.json is missing. "
            "Calibration needs both positive and negative examples for each error "
            "in the calibration split; held-out test examples cannot be used to "
            "fit thresholds."
        )
        return
    th = json.load(open("thresholds.json"))
    test = d[d.split == "test"]
    print("\n== Overall test set ==")
    print(scores(test, th).round(3).to_string(index=False))
    for err in ERRORS:
        values = set(test[test.view.isin(VIEW_FOR[err])][err].dropna().unique())
        if values != {0, 1}:
            print(f"Warning: test labels for {err} do not include both classes; its F1 is not conclusive.")
    # robustness: vary one factor, compare F1 to baseline value of that factor
    print("\n== Robustness (F1 by condition) ==")
    for factor in ["camera_angle", "lighting", "speed", "person"]:
        if factor not in test:
            continue
        baseline = ROBUSTNESS_BASELINES[factor]
        baseline_scores = scores(test[test[factor] == baseline], th)
        baseline_f1 = dict(zip(baseline_scores["error"], baseline_scores["f1"]))
        for val, g in test.groupby(factor):
            s = scores(g, th)
            if not s.empty:
                parts = []
                for row in s.itertuples():
                    delta = baseline_f1.get(row.error)
                    delta_text = "baseline" if val == baseline else (
                        f"delta={row.f1 - delta:+.2f}" if delta is not None else "delta=n/a"
                    )
                    parts.append(f"{row.error} F1={row.f1:.2f} {delta_text} (n={row.reps})")
                print(f"{factor}={val}: " + ", ".join(parts))
    print("\nNote: if a condition has <10 reps, report it but say the estimate is noisy.")


def cmd_live(view="side", src=0):
    if view not in ("side", "front"):
        sys.exit("View must be 'side' or 'front'.")
    th = json.load(open("thresholds.json")) if os.path.exists("thresholds.json") else DEFAULT_TH
    rep_th = json.load(open("rep_thresholds.json")) if os.path.exists("rep_thresholds.json") else DEFAULT_REP_TH
    mp, lm = make_landmarker()
    cap = cv2.VideoCapture(int(src) if str(src).isdigit() else src)
    if not cap.isOpened():
        lm.close()
        sys.exit(f"Could not open video source {src!r}. Check camera permissions and device index.")
    window_name = "Squat Form Analysis"
    recorder = SessionRecorder()
    state = {
        "counter": RepCounter(rep_th["down_angle"], rep_th["up_angle"]),
        "buffer": [],
        "rep_count": 0,
        "feedback": "",
        "message": "Click Start Session to begin.",
        "buttons": {},
    }

    def handle_click(event, x, y, flags, _):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for action, (x1, y1, x2, y2) in state["buttons"].items():
            if not (x1 <= x <= x2 and y1 <= y <= y2):
                continue
            if action == "start":
                if recorder.is_active:
                    state["message"] = "A session is already recording."
                elif recorder.has_pending:
                    state["message"] = "Save the stopped session before starting another."
                else:
                    recorder.start(view)
                    state["counter"] = RepCounter(rep_th["down_angle"], rep_th["up_angle"])
                    state["buffer"] = []
                    state["rep_count"] = 0
                    state["feedback"] = ""
                    state["message"] = "Session recording. Click Stop Session when finished."
            elif action == "stop":
                if not recorder.is_active:
                    state["message"] = "Start a session before stopping."
                else:
                    recorder.stop()
                    state["message"] = "Session stopped. Click Save Session to store the summary."
            elif action == "save":
                if not recorder.has_pending:
                    state["message"] = "Stop the active session before saving."
                else:
                    try:
                        saved_path = recorder.save()
                    except OSError as error:
                        state["message"] = f"Save failed: {error}"
                        print(f"Could not save session: {error}")
                    else:
                        state["message"] = f"Saved sessions/{saved_path.name}"
                        print(f"Saved session: {saved_path.resolve()}")

    def button_layout(width, height):
        margin, gap, button_height = 12, 8, 40
        button_width = max(72, min(150, (width - 2 * margin - 2 * gap) // 3))
        y1 = max(8, height - button_height - 12)
        return {
            name: (
                margin + index * (button_width + gap),
                y1,
                margin + index * (button_width + gap) + button_width,
                y1 + button_height,
            )
            for index, name in enumerate(("start", "stop", "save"))
        }

    def draw_button(frame, rect, label, enabled):
        x1, y1, x2, y2 = rect
        color = (40, 145, 55) if enabled else (85, 85, 85)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
        font_scale = 0.45
        text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0]
        if text_size[0] > x2 - x1 - 8:
            font_scale *= (x2 - x1 - 8) / text_size[0]
            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0]
        text_x = x1 + (x2 - x1 - text_size[0]) // 2
        text_y = y1 + (y2 - y1 + text_size[1]) // 2
        cv2.putText(frame, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), 1)

    t0, lat, i = time.time(), [], 0
    try:
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window_name, handle_click)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = time.time()
            d = frame_landmarks(mp, lm, frame, int((t - t0) * 1000))
            if d:
                for i_ in KEEP:
                    cv2.circle(frame, (int(d[f"x{i_}"]), int(d[f"y{i_}"])), 5, (0, 255, 0), -1)
                if recorder.is_active:
                    state["buffer"] = (state["buffer"] + [d])[-5:]
                    feats = frame_features(pd.DataFrame(state["buffer"])).iloc[-1].to_dict()
                    rep = state["counter"].update(i, feats)
                    if rep:
                        state["rep_count"] += 1
                        recorder.record_rep(rep["min_knee_angle"])
                        errs = [e for e, value in predict(rep, th, view).items() if value]
                        state["feedback"] = "GOOD REP" if not errs else " / ".join(
                            {
                                "depth_err": "GO DEEPER",
                                "lean_err": "CHEST UP",
                                "valgus_err": "KNEES OUT",
                            }[error]
                            for error in errs
                        )
            lat.append((time.time() - t) * 1000); i += 1
            fps = i / (time.time() - t0)
            cv2.putText(frame, f"Session reps {state['rep_count']}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(frame, f"FPS {fps:.1f}  latency {np.mean(lat[-30:]):.0f} ms", (20, 68),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.putText(frame, state["feedback"], (20, 98),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 0) if state["feedback"] == "GOOD REP" else (0, 0, 255), 1)
            status = "RECORDING SESSION" if recorder.is_active else state["message"]
            cv2.putText(frame, status, (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 220, 255), 1)
            if not os.path.exists("thresholds.json"):
                cv2.putText(frame, "Form cues use default thresholds", (20, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)

            state["buttons"] = button_layout(frame.shape[1], frame.shape[0])
            draw_button(frame, state["buttons"]["start"], "Start Session",
                        not recorder.is_active and not recorder.has_pending)
            draw_button(frame, state["buttons"]["stop"], "Stop Session", recorder.is_active)
            draw_button(frame, state["buttons"]["save"], "Save Session", recorder.has_pending)
            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if recorder.is_active:
            recorder.stop()
        if recorder.has_pending:
            try:
                saved_path = recorder.save()
            except OSError as error:
                print(f"Could not save session: {error}")
            else:
                print(f"Saved session: {saved_path.resolve()}")
    finally:
        cap.release()
        lm.close()
        cv2.destroyAllWindows()
    elapsed = time.time() - t0
    if not lat:
        print("No frames were received from the video source.")
        return
    print(f"Avg FPS {i / elapsed:.1f}, mean per-frame latency {np.mean(lat):.1f} ms")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "extract": cmd_extract(sys.argv[2] if len(sys.argv) > 2 else "videos")
    elif cmd == "reps": cmd_reps()
    elif cmd == "calibrate": cmd_calibrate()
    elif cmd == "evaluate": cmd_evaluate()
    elif cmd == "live": cmd_live(*(sys.argv[2:4]))
    else: print(__doc__)