# Real-Time Squat Form Analysis (CS 4391)

## Setup

- Windows: run `setup.bat`
- macOS/Linux: run `./setup.sh`

This creates a virtual environment, installs the packages and downloads the
MediaPipe model (`pose_landmarker_full.task`). Use Python 3.10-3.12.

Activate the environment:

- Windows: `venv\Scripts\activate`
- macOS/Linux: `source venv/bin/activate`

## Dataset metadata

Put videos in `videos/`. `clips.csv` contains one row per clip:

- `person`
- `view`: `side` or `front`
- `camera_angle`: for example `side_90`, `side_45`, or `front_0`
- `lighting`: `bright` or `dim`
- `speed`: `slow`, `normal`, or `fast`
- `true_reps`
- `split`: `calib` or `test`

Splits are assigned by clip, never by repetition.

## Complete workflow

```powershell
python squat_pipeline.py extract videos
python squat_pipeline.py reps
python create_labels.py
python squat_pipeline.py calibrate
python squat_pipeline.py evaluate
python squat_pipeline.py live side
```

Or use `live front` for a front-view webcam.

## How it works

1. MediaPipe extracts shoulders, hips, knees, and ankles.
2. NumPy calculates knee angle, torso lean, hip depth, and knee-to-ankle ratio.
3. The repetition counter transitions through standing and squatting states using a hysteresis threshold.
4. The offline fallback compares detected valleys with `true_reps` and recovers missed repetitions.
5. Calibration chooses thresholds using calibration clips only.
6. Evaluation measures precision, recall, F1, robustness, and repetition accuracy.
7. Live mode overlays repetition count and form messages.

## Labeling protocol

`create_labels.py` is a geometry-derived starting point, not a substitute for human annotation.
For final publication:

1. Open `reps_to_label.csv`.
2. Play each clip near `bottom_s`.
3. Label `depth_err`, `lean_err`, and `valgus_err` with `0` or `1`.
4. Two team members label independently.
5. Resolve disagreements and save the consensus as `labels.csv`.
6. Preserve a separate record of disagreements and Cohen's kappa or percent agreement.

Depth is visible from side and front views. Lean is visible from side. Valgus and knee alignment are visible from front.

## Participant consent

Before recording or publishing identifiable video:

- Obtain written informed consent from every participant.
- Explain that footage will be used for a CS 4391 project.
- Explain storage, retention, sharing, and deletion plans.
- Do not publish faces or identifiable clip files without separate consent.
- Record consent date and participant/clip mapping separately from the public repository.

## Current generated outputs

- `landmarks/`: pose CSVs for each clip
- `reps_to_label.csv`: detected repetitions and extracted features
- `labels.csv`: geometry-derived provisional labels
- `thresholds.json`: calibrated thresholds
- `create_labels.py`: reproducible provisional labeling

## Validation status

The offline repetition detector currently counts all 149 repetitions exactly across the 20 clip rows.
F1 results are usable only for the current provisional labels. They must not be described as verified human ground truth until the two-person labeling protocol is completed.
