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


def pt(cols, i):
    return np.column_stack([cols[f"x{i}"], cols[f"y{i}"]])


def raw_features(cols):
    """Per-frame features before smoothing. cols maps landmark columns to arrays.

    Uses the body side the camera sees best (higher visibility).
    """
    left = np.mean([cols[f"v{L_HIP}"], cols[f"v{L_KNEE}"], cols[f"v{L_ANK}"]])
    right = np.mean([cols[f"v{R_HIP}"], cols[f"v{R_KNEE}"], cols[f"v{R_ANK}"]])
    sh, hip, knee, ank = (L_SH, L_HIP, L_KNEE, L_ANK) if left >= right else (R_SH, R_HIP, R_KNEE, R_ANK)
    f = {"knee_angle": angle(pt(cols, hip), pt(cols, knee), pt(cols, ank))}
    # torso lean from vertical (0 = upright). Proxy for "rounded back": MediaPipe has no spine points.
    v = pt(cols, sh) - pt(cols, hip)
    f["torso_lean"] = np.degrees(np.arctan2(np.abs(v[:, 0]), -v[:, 1]))
    # hip below knee, normalized by thigh length (>0 means hip joint below knee)
    thigh = np.linalg.norm(pt(cols, hip) - pt(cols, knee), axis=1) + 1e-9
    f["hip_depth"] = (pt(cols, hip)[:, 1] - pt(cols, knee)[:, 1]) / thigh
    # The inward knee displacement from the hip-to-ankle line, normalized by
    # leg length. Positive values indicate medial movement toward the body midline.
    mid_x = (cols[f"x{L_HIP}"] + cols[f"x{R_HIP}"]) / 2

    def medial_deviation(hip_i, knee_i, ank_i):
        hip_pt, knee_pt, ank_pt = pt(cols, hip_i), pt(cols, knee_i), pt(cols, ank_i)
        fraction = (knee_pt[:, 1] - hip_pt[:, 1]) / (ank_pt[:, 1] - hip_pt[:, 1] + 1e-9)
        line_x = hip_pt[:, 0] + np.clip(fraction, 0, 1) * (ank_pt[:, 0] - hip_pt[:, 0])
        inward = np.sign(mid_x - hip_pt[:, 0])
        leg_length = np.linalg.norm(ank_pt - hip_pt, axis=1) + 1e-9
        return (knee_pt[:, 0] - line_x) * inward / leg_length

    f["valgus_deviation"] = np.maximum(medial_deviation(L_HIP, L_KNEE, L_ANK),
                                       medial_deviation(R_HIP, R_KNEE, R_ANK))
    # Retain this width ratio as a diagnostic feature, not the valgus classifier.
    kw = np.abs(cols[f"x{L_KNEE}"] - cols[f"x{R_KNEE}"])
    aw = np.abs(cols[f"x{L_ANK}"] - cols[f"x{R_ANK}"]) + 1e-9
    f["knee_ankle_ratio"] = kw / aw
    # Vertical hip-to-ankle distance, used to track front-view squats.
    f["leg_height"] = ((cols[f"y{L_ANK}"] + cols[f"y{R_ANK}"])
                       - (cols[f"y{L_HIP}"] + cols[f"y{R_HIP}"])) / 2
    return f


def frame_features(df):
    """Smoothed per-frame features for a whole clip."""
    f = raw_features({c: df[c].to_numpy(float) for c in df.columns})
    return pd.DataFrame(f, index=df.index).rolling(5, center=True, min_periods=1).mean()


def live_features(buffer):
    """Latest smoothed features from recent frames, without pandas overhead."""
    f = raw_features({k: np.array([d[k] for d in buffer], float) for k in buffer[0]})
    return {k: float(v[-3:].mean()) for k, v in f.items()}  # same as the window's last row


# ---------------------------------------------------------------- rep counting
class RepCounter:
    """Squat-angle state machine with hysteresis: UP -> DOWN when < down_t, back UP when > up_t.

    Side view uses the knee angle. From the front the 2D knee angle can stay nearly
    straight in a deep squat (especially with knees caving in), so the front view
    uses hip drop instead: leg height relative to the tallest height seen so far,
    converted to the knee angle of a leg with equal thigh and shin lengths.

    A repetition without full lockout also ends when the angle has recovered by
    RECOVERY degrees from the bottom, gone back above down_t, and then dropped again
    by REBEND degrees. Otherwise two squats without a full stand merge into one.
    """
    RECOVERY = 30.0
    REBEND = 10.0
    DEEP = 110.0  # front-view valgus is only measured below this squat angle

    def __init__(self, down_t=140, up_t=160, view="side"):
        self.down_t, self.up_t, self.view = down_t, up_t, view
        self.state, self.cur = "UP", None
        self.peak, self.peak_i = None, None
        self.tallest, self.angle, self.lowest = 0.0, None, None

    def _squat_angle(self, feats):
        if self.view != "front":
            return feats["knee_angle"]
        self.tallest = max(self.tallest, feats["leg_height"])
        return float(np.degrees(2 * np.arcsin(np.clip(self._leg_ratio(feats), 0, 1))))

    def _leg_ratio(self, feats):
        """Front view: hip height above the ankles relative to standing (1 = standing)."""
        if self.view != "front" or self.tallest <= 0:
            return 1.0
        return feats["leg_height"] / self.tallest

    def update(self, i, feats):
        """feats: dict of current-frame features. Returns finished rep dict or None."""
        a = self.angle = self._squat_angle(feats)
        if self.state == "UP" and a < self.down_t:
            self.state = "DOWN"
            self._start_rep(i, feats)
        elif self.state == "DOWN":
            c = self.cur
            if (self.peak > self.down_t
                    and self.peak - self.lowest >= self.RECOVERY
                    and self.peak - a >= self.REBEND):
                c["end"] = self.peak_i
                self._start_rep(i, feats)
                return c
            valgus = feats["valgus_deviation"]
            if a < self.lowest:
                self.lowest, c["bottom"] = a, i
                self.peak, self.peak_i = a, i
                if not self.deep_seen:
                    c["max_valgus_deviation"] = valgus
            elif a > self.peak:
                self.peak, self.peak_i = a, i
            c["min_knee_angle"] = min(c["min_knee_angle"], feats["knee_angle"])
            c["max_hip_depth"] = max(c["max_hip_depth"], feats["hip_depth"])
            c["min_leg_ratio"] = min(c["min_leg_ratio"], self._leg_ratio(feats))
            c["max_torso_lean"] = max(c["max_torso_lean"], feats["torso_lean"])
            if self.view != "front" or a < self.DEEP:
                c["max_valgus_deviation"] = (max(c["max_valgus_deviation"], valgus)
                                             if self.deep_seen else valgus)
                self.deep_seen = True
            if a > self.up_t:
                self.state, c["end"] = "UP", i
                self.cur = None
                return c
        return None

    def _start_rep(self, i, feats):
        self.cur = {"start": i, "bottom": i, "min_knee_angle": feats["knee_angle"],
                    "max_hip_depth": feats["hip_depth"],
                    "min_leg_ratio": self._leg_ratio(feats),
                    "max_torso_lean": feats["torso_lean"],
                    "max_valgus_deviation": feats["valgus_deviation"]}
        self.lowest = self.peak = self.angle
        self.peak_i = i
        self.deep_seen = self.view != "front" or self.angle < self.DEEP

    def phase(self):
        """Current squat phase: STANDING, DESCENT, BOTTOM or ASCENT."""
        if self.state == "UP":
            return "STANDING"
        if self.angle <= self.lowest:
            return "DESCENT"
        return "BOTTOM" if self.angle <= self.lowest + 10 else "ASCENT"


# ---------------------------------------------------------------- rules
def exceeds(value, threshold, op):
    """True when a feature value is on the error side of its threshold (inclusive)."""
    return value >= threshold if op == ">" else value <= threshold


def rule_for(err, view):
    """Return (threshold key, feature, direction) for an error seen from a view."""
    if err == "depth_err" and view == "front":
        return ("depth_err_front", *FRONT_DEPTH)
    return (err, *FEATURE_FOR[err])


def rules():
    """All distinct rules as (error, threshold key, feature, direction, views)."""
    out = []
    for err, views in VIEW_FOR.items():
        by_key = {}
        for view in views:
            by_key.setdefault(rule_for(err, view), []).append(view)
        out += [(err, *rule, tuple(v)) for rule, v in by_key.items()]
    return out


def predict(rep, th, view):
    """Rule-based errors. Only predicts errors visible from this view that have a threshold."""
    out = {}
    for err, views in VIEW_FOR.items():
        if view in views:
            key, feat, op = rule_for(err, view)
            if key in th:
                out[err] = int(exceeds(rep[feat], th[key], op))
    return out


# From the front, hip-to-knee height is foreshortened (and looks shallow when the knees
# cave in), so front-view depth uses how far the hips dropped relative to standing.
FRONT_DEPTH = ("min_leg_ratio", ">")
FEATURE_FOR = {"depth_err": ("max_hip_depth", "<"), "lean_err": ("max_torso_lean", ">"),
               "valgus_err": ("max_valgus_deviation", ">")}
ROBUSTNESS_BASELINES = {
    "camera_angle": "side_90",
    "lighting": "bright",
    "speed": "normal",
    "person": "anthony",
}
# Uncalibrated fallbacks for the live demo only; never used for reported scores.
# Depth and lean sit just outside the range of clearly acceptable calibration reps.
DEFAULT_TH = {"depth_err": -0.30, "depth_err_front": 0.50, "lean_err": 60.0, "valgus_err": 0.05}
DEFAULT_REP_TH = {"down_angle": 140.0, "up_angle": 160.0}


def prf(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    tp = int(((y == 1) & (yhat == 1)).sum()); fp = int(((y == 0) & (yhat == 1)).sum())
    fn = int(((y == 1) & (yhat == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f, int(y.sum())


def count_reps(features, down_angle, up_angle, view="side"):
    counter = RepCounter(down_t=down_angle, up_t=up_angle, view=view)
    reps = []
    for idx, row in enumerate(features.to_dict("records")):
        rep = counter.update(idx, row)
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
    def view_of(clip):
        return metadata.loc[clip, "view"] if clip in metadata.index else "side"

    for path in sorted(glob.glob("landmarks/*.csv")):
        clip = os.path.splitext(os.path.basename(path))[0]
        if clip in ("kwon_8", "kwon_9"):
            clip = clip.replace("_", "_0")
        if os.path.getsize(path) < 10:
            print(f"{clip}: empty landmarks file, skipped")
            continue
        df = pd.read_csv(path)
        if clip in metadata.index and {"trim_start_s", "trim_end_s"}.issubset(metadata.columns):
            # Optional: ignore setup footage before and after the exercise.
            lo, hi = metadata.loc[clip, "trim_start_s"], metadata.loc[clip, "trim_end_s"]
            lo, hi = (-np.inf if pd.isna(lo) else lo), (np.inf if pd.isna(hi) else hi)
            df = df[(df["t"] >= lo) & (df["t"] <= hi)].reset_index(drop=True)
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
                        abs(len(count_reps(data[clip][1], down, up, view_of(clip)))
                            - int(metadata.loc[clip, "true_reps"]))
                        for clip in calibration_clips
                    )
                    candidates.append((error, down, up))

    if candidates:
        # Many settings tie on calibration; take the one nearest the middle of the
        # tied range so the choice has margin instead of sitting on an edge.
        error = min(candidates)[0]
        tied = [(d, u) for e, d, u in candidates if e == error]
        mid = np.mean(tied, axis=0)
        down, up = min(tied, key=lambda t: (abs(t[0] - mid[0]) + abs(t[1] - mid[1]), t))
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
        reps = count_reps(features, rep_th["down_angle"], rep_th["up_angle"], view_of(clip))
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


def load_labeled(path="labels.csv"):
    if not os.path.exists(path):
        sys.exit(f"Missing labels file {path}. Fill both annotator files and run reconcile_labels.py first.")
    reps = pd.read_csv(
        path,
        dtype={error: str for error in ERRORS},
        keep_default_na=False,
    )
    clips = pd.read_csv("clips.csv")  # clip, person, view, lighting, speed, camera_angle, split, true_reps
    required = {"clip", "rep", *ERRORS}
    if not required.issubset(reps.columns):
        sys.exit(f"{path} must include clip, rep, depth_err, valgus_err, and lean_err.")
    if os.path.exists("reps_to_label.csv"):
        current = pd.read_csv("reps_to_label.csv")
        unlabeled = sorted(set(current["clip"]) - set(reps["clip"]))
        if unlabeled:
            print("Clips without labels are not scored: " + ", ".join(unlabeled))
        current = current[~current["clip"].isin(unlabeled)]
        if set(zip(current["clip"], current["rep"])) != set(zip(reps["clip"], reps["rep"])):
            sys.exit(f"{path} does not match the repetitions in reps_to_label.csv. "
                     "Update the annotations and run reconcile_labels.py again.")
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


def fit_threshold(sub, err, feat, op):
    """Best (F1, recall, threshold), or None if the feature has a single value."""
    best = None
    values = np.unique(sub[feat])
    # Midpoints between neighboring values leave a margin on both sides.
    for t in (values[:-1] + values[1:]) / 2:
        _, r, f, _ = prf(sub[err], exceeds(sub[feat], t, op).astype(int))
        if best is None or (f, r) > best[:2]:  # max F1, tie-break on recall
            best = (f, r, float(t))
    return best


def cmd_calibrate(labels="labels.csv", out="thresholds.json"):
    d = load_labeled(labels); cal = d[d.split == "calib"]
    th = {}
    for err, key, feat, op, views in rules():
        sub = cal[cal.view.isin(views)].dropna(subset=[err])
        classes = {int(v) for v in sub[err].unique()}
        if classes != {0, 1}:
            print(f"{key}: NOT calibrated. Calibration labels contain only {sorted(classes)}; "
                  "both correct and error examples are needed. Add independently labeled "
                  "examples; do not move held-out test examples into calibration.")
            continue
        best = fit_threshold(sub, err, feat, op)
        if best is None:
            print(f"{key}: NOT calibrated. {feat} has a single value.")
            continue
        th[key] = best[2]
        print(f"{key}: threshold {feat} {op}= {best[2]:.3f}  (calib F1={best[0]:.2f}, R={best[1]:.2f})")
    if not th:
        sys.exit("No form-error threshold could be calibrated.")
    with open(out, "w") as f:
        json.dump(th, f, indent=2)
    print(f"Wrote {out}")


def scores(d, th):
    rows = []
    for err in ERRORS:
        views = [v for v in VIEW_FOR[err] if rule_for(err, v)[0] in th]
        if not views:
            continue
        sub = d[d.view.isin(views)].dropna(subset=[err])
        if sub.empty:
            continue
        yhat = [predict(r, th, r["view"])[err] for _, r in sub.iterrows()]
        y = sub[err].astype(int).to_numpy()
        p, r, f, n = prf(y, yhat)
        if n == 0:  # recall and F1 are undefined without positive examples
            p = r = f = float("nan")
        false_alarms = int(((y == 0) & (np.asarray(yhat) == 1)).sum())
        rows.append({"error": err, "precision": p, "recall": r, "f1": f,
                     "positives": n, "false_alarms": false_alarms, "reps": len(sub)})
    return pd.DataFrame(rows)


FACTORS = ["person", "view", "camera_angle", "lighting", "speed"]


def matched_groups(clips, factor):
    """Yield test-clip groups that differ in one factor while all others are constant."""
    others = [c for c in FACTORS if c != factor and c in clips]
    for key, g in clips.groupby(others):
        if g[factor].nunique() > 1:
            yield dict(zip(others, key)), g


BASELINE_SETUP = {"lighting": ["bright"], "speed": ["normal"],
                  "camera_angle": ["side_90", "front_0"]}


def print_scores(title, d, th):
    table = scores(d, th)
    print(f"\n== {title}: {d['clip'].nunique()} test clips ==")
    print("No assessable repetitions." if table.empty else table.round(3).to_string(index=False))


def print_robustness(test, clips, th):
    print("\n== Robustness: matched test clips, one factor changed ==")
    for factor in ["camera_angle", "lighting", "speed", "person"]:
        if factor not in clips:
            continue
        found = False
        for fixed, g in matched_groups(clips, factor):
            found = True
            print(f"{factor} (fixed: {', '.join(f'{k}={v}' for k, v in fixed.items())})")
            baseline, rows = ROBUSTNESS_BASELINES[factor], {}
            for val, part in g.groupby(factor):
                rows[val] = (part, scores(test[test["clip"].isin(part.index)], th))
            base = rows.get(baseline)
            base_f1 = dict(zip(base[1]["error"], base[1]["f1"])) if base and not base[1].empty else {}
            for val, (part, sc) in rows.items():
                parts = [f"rep-count MAE={part.abs_err.mean():.2f}"]
                for row in sc.itertuples():
                    if row.positives:
                        delta = ("" if val == baseline or not np.isfinite(base_f1.get(row.error, np.nan))
                                 else f" delta={row.f1 - base_f1[row.error]:+.2f}")
                        parts.append(f"{row.error} F1={row.f1:.2f}{delta} ({row.positives}/{row.reps} positive)")
                    else:
                        parts.append(f"{row.error} F1=n/a, false alarms={row.false_alarms}/{row.reps}")
                print(f"  {val}{' [baseline]' if val == baseline else ''}: {', '.join(parts)}")
        if not found:
            print(f"{factor}: no matched test clips isolate this factor.")
    print("Conditions with few reps are noisy; person is not a body-shape measurement.")


def cmd_evaluate(labels="labels.csv", thresholds="thresholds.json"):
    if labels != "labels.csv":
        print(f"EXPLORATORY: using {labels}, not the two-annotator consensus labels.")
    clips = pd.read_csv("clips.csv").set_index("clip")
    if os.path.exists("reps_to_label.csv"):
        det = pd.read_csv("reps_to_label.csv").groupby("clip").rep.max()
    else:
        det = load_labeled(labels).groupby("clip").rep.max()
    cnt = clips[clips.split == "test"].join(det.rename("detected"))
    cnt["detected"] = cnt["detected"].fillna(0)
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
    if not os.path.exists(thresholds):
        print(
            f"\nForm-error F1 and robustness metrics skipped: {thresholds} is missing. "
            "Calibration needs both positive and negative examples for at least one error "
            "in the calibration split; held-out test examples cannot be used to "
            "fit thresholds."
        )
        return
    with open(thresholds) as f:
        th = json.load(f)
    d = load_labeled(labels)
    test = d[d.split == "test"]
    print_scores("Overall test set", test, th)
    baseline = test
    for factor, allowed in BASELINE_SETUP.items():
        if factor in test:
            baseline = baseline[baseline[factor].isin(allowed)]
    print_scores("Baseline setup (bright, normal speed, side_90/front_0)", baseline, th)
    if "source" in test:
        for source, group in test.groupby("source"):
            print_scores(f"Source: {source} clips", group, th)
    for err in ERRORS:
        if not any(rule_for(err, v)[0] in th for v in VIEW_FOR[err]):
            print(f"{err}: not evaluated (no calibrated threshold).")
            continue
        values = set(test[test.view.isin(VIEW_FOR[err])][err].dropna().unique())
        if values != {0, 1}:
            print(f"Warning: test labels for {err} do not include both classes; its F1 is not conclusive.")
    print_robustness(test, cnt, th)


def cmd_crossval(labels="labels.csv"):
    """Score every clip with thresholds fitted on the other clips (then other people)."""
    d = load_labeled(labels)
    for unit in ("clip", "person"):
        print(f"\n== Leave one {unit} out (AI-generated clips excluded) ==")
        data = d[d["source"] != "ai_generated"] if "source" in d else d
        for err in ERRORS:
            parts = []
            for err_, key, feat, op, views in rules():
                if err_ != err:
                    continue
                x = data[data.view.isin(views)].dropna(subset=[err]).copy()
                x["pred"] = np.nan
                for u in x[unit].unique():
                    train = x[x[unit] != u]
                    if {int(v) for v in train[err].unique()} != {0, 1}:
                        print(f"  {key}: {unit} {u} cannot be scored (training data has one class)")
                        continue
                    t = fit_threshold(train, err, feat, op)[2]
                    held = x[unit] == u
                    x.loc[held, "pred"] = exceeds(x.loc[held, feat], t, op).astype(int)
                parts.append(x.dropna(subset=["pred"]))
            z = pd.concat(parts)
            base = z
            for factor, allowed in BASELINE_SETUP.items():
                if factor in base:
                    base = base[base[factor].isin(allowed)]
            for name, q in (("baseline", base), ("all clips", z)):
                p, r, f, n = prf(q[err].astype(int), q["pred"].astype(int))
                score = f"P={p:.2f} R={r:.2f} F1={f:.2f}" if n else "F1=n/a"
                print(f"  {err:10s} {name:9s}: {score}  ({n} errors in {len(q)} reps)")


CUES = {"depth_err": "GO DEEPER", "lean_err": "CHEST UP", "valgus_err": "KNEES OUT"}


def live_step(d, buffer, counter, i, th, view):
    """Process one frame. Returns (buffer, finished rep or None, cue text or None, phase)."""
    buffer = (buffer + [d])[-5:]
    feats = live_features(buffer)
    rep = counter.update(i, feats)
    phase = counter.phase()
    cue = None
    if rep:
        errs = [e for e, value in predict(rep, th, view).items() if value]
        cue = " / ".join(CUES[e] for e in errs) if errs else "GOOD REP"
    elif counter.state == "DOWN":
        # Lean and valgus can be cued mid-rep; depth is only known once the rep ends.
        errs = [e for e, value in predict(counter.cur, th, view).items()
                if value and e != "depth_err"]
        if errs:
            cue = " / ".join(CUES[e] for e in errs)
    return buffer, rep, cue, phase


def cmd_live(view="side", src=0):
    if view not in ("side", "front"):
        sys.exit("View must be 'side' or 'front'.")
    calibrated = json.load(open("thresholds.json")) if os.path.exists("thresholds.json") else {}
    th = {**DEFAULT_TH, **calibrated}
    uncalibrated = [e for e in ERRORS if view in VIEW_FOR[e] and rule_for(e, view)[0] not in calibrated]
    rep_th = json.load(open("rep_thresholds.json")) if os.path.exists("rep_thresholds.json") else DEFAULT_REP_TH
    mp, lm = make_landmarker()
    cap = cv2.VideoCapture(int(src) if str(src).isdigit() else src)
    if not cap.isOpened():
        lm.close()
        sys.exit(f"Could not open video source {src!r}. Check camera permissions and device index.")
    window_name = "Squat Form Analysis"
    recorder = SessionRecorder()
    state = {
        "counter": RepCounter(rep_th["down_angle"], rep_th["up_angle"], view),
        "buffer": [],
        "rep_count": 0,
        "feedback": "",
        "phase": "STANDING",
        "perf": [],
        "started": None,
        "message": "Click Start Session to begin.",
        "buttons": {},
    }

    def performance():
        """Measured live FPS and frame-to-feedback processing latency for this session."""
        if not state["perf"]:
            return None
        return {
            "frames": len(state["perf"]),
            "fps": round(len(state["perf"]) / (time.time() - state["started"]), 2),
            "mean_latency_ms": round(float(np.mean(state["perf"])), 2),
            "p95_latency_ms": round(float(np.percentile(state["perf"], 95)), 2),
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
                    state["counter"] = RepCounter(rep_th["down_angle"], rep_th["up_angle"], view)
                    state["buffer"] = []
                    state["rep_count"] = 0
                    state["feedback"] = ""
                    state["phase"] = "STANDING"
                    state["perf"] = []
                    state["started"] = time.time()
                    state["message"] = "Session recording. Click Stop Session when finished."
            elif action == "stop":
                if not recorder.is_active:
                    state["message"] = "Start a session before stopping."
                else:
                    recorder.stop(performance())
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
                    state["buffer"], rep, cue, state["phase"] = live_step(
                        d, state["buffer"], state["counter"], i, th, view)
                    if rep:
                        state["rep_count"] += 1
                        recorder.record_rep(rep["min_knee_angle"])
                    if cue:
                        state["feedback"] = cue
            lat.append((time.time() - t) * 1000); i += 1
            if recorder.is_active:
                state["perf"].append(lat[-1])
            fps = i / (time.time() - t0)
            cv2.putText(frame, f"Session reps {state['rep_count']}  {state['phase']}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(frame, f"FPS {fps:.1f}  latency {np.mean(lat[-30:]):.0f} ms", (20, 68),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.putText(frame, state["feedback"], (20, 98),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 0) if state["feedback"] == "GOOD REP" else (0, 0, 255), 1)
            status = "RECORDING SESSION" if recorder.is_active else state["message"]
            cv2.putText(frame, status, (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 220, 255), 1)
            if uncalibrated:
                cv2.putText(frame, "Uncalibrated cues: " + ", ".join(uncalibrated), (20, 150),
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
            recorder.stop(performance())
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
    elif cmd == "calibrate": cmd_calibrate(*sys.argv[2:4])
    elif cmd == "evaluate": cmd_evaluate(*sys.argv[2:4])
    elif cmd == "crossval": cmd_crossval(*sys.argv[2:3])
    elif cmd == "live": cmd_live(*(sys.argv[2:4]))
    else: print(__doc__)