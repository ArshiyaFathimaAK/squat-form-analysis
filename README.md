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
4. Repetition thresholds are selected using `true_reps` from calibration clips only; test-clip counts are never used by the detector.
5. Calibration chooses form-error thresholds using calibration labels only.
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
- `rep_thresholds.json`: repetition thresholds learned from calibration clips
- `create_labels.py`: reproducible provisional labeling

## Validation status

With the current calibration split, held-out repetition counting is exact on 13 of 14 test clips, with a mean absolute error of 0.07 repetitions per clip. `anthony_06` is undercounted by one repetition and should be manually inspected. This is measured without using test clip counts during threshold selection.

The current 1.00 depth and lean F1 results are computed against geometry-derived provisional labels that use the same features as the detector. They are not independent performance evidence. Knee-valgus labels currently have no positive examples. Do not claim the proposal's target of F1 > 0.80 is met until two people independently label the clips, disagreements are resolved, and the evaluation is rerun against consensus labels.

Live FPS and latency still require measurement on the target laptop. Consent must be obtained from participants and documented before submission or sharing of identifiable recordings.
