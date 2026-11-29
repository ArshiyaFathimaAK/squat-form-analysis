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
- `intentional_form_error`: `1` for a clip intentionally demonstrating a form error; this does not change its repetition-count ground truth or encode a specific error label

Splits are assigned by clip, never by repetition.

## Complete workflow

```powershell
python squat_pipeline.py extract videos
python squat_pipeline.py reps
python create_labels.py
python review_rep.py anthony_01 1
# Two annotators independently fill annotations\annotator_1.csv and
# annotations\annotator_2.csv; use 0, 1, or NA for visible errors.
python reconcile_labels.py
python squat_pipeline.py calibrate
python squat_pipeline.py evaluate
python benchmark.py videos\anthony_02.MOV
python squat_pipeline.py live side
```

The webcam window has **Start Session**, **Stop Session**, and **Save Session**
buttons. Only repetitions completed between Start and Stop are included.
Save writes a local JSON summary under `sessions/`; pressing `q` also saves a
stopped or active session before closing. The app stores metrics only, not webcam
video. Use `live front` for a front-view webcam.
`reconcile_labels.py` creates an adjudication template if annotators disagree;
complete it after discussion, then rerun the script.

## How it works

1. MediaPipe extracts shoulders, hips, knees, and ankles.
2. NumPy calculates knee angle, torso lean, hip depth, and knee-to-ankle ratio.
3. The repetition counter transitions through standing and squatting states using a hysteresis threshold.
4. Repetition thresholds are selected using `true_reps` from calibration clips only; test-clip counts are never used by the detector.
5. Two annotators independently label each visible error in the templates.
6. Disagreements are recorded and must be adjudicated before consensus labels are written.
7. Calibration chooses form-error thresholds using consensus labels from calibration clips only.
8. Evaluation measures precision, recall, F1, robustness deltas against fixed baseline conditions, and held-out repetition accuracy.
9. `benchmark.py` measures recorded-video pose throughput; webcam mode separately shows end-to-end live timing.
10. Live sessions store the view, start/end timestamps, duration, repetition count, and per-rep timing and minimum knee angle locally.

## Labeling protocol

`create_labels.py` creates blank independent annotation templates. It does not label errors.
For each visible error, enter `0`, `1`, or `NA` if the rep cannot be judged from the video:

1. Use `review_rep.py <clip> <rep>` to inspect the video around the detected bottom.
2. Annotators work independently in their own CSV file; do not copy labels between files.
3. Use `reconcile_labels.py` to calculate agreement, create an adjudication template, and write consensus `labels.csv` only after disagreements are resolved.
4. Keep the two original annotation files and the adjudication record with the project evidence.

Depth is assessed from side and front views. Excessive torso lean is assessed from side. The front-view valgus feature measures inward knee displacement from the hip-to-ankle line, normalized by leg length; it is still a 2D proxy and needs positive examples and human validation. The shoulder-to-hip torso angle cannot reliably distinguish a rounded back from ordinary forward torso lean; report it as a lean proxy unless the feature definition is improved and relabeled.

Annotation codebook:

- `depth_err=1`: at the lowest point, the hip crease does not reach approximately knee height.
- `lean_err=1`: from the side, the torso leans forward excessively for the participant's movement; do not label rounded-back shape from this proxy.
- `valgus_err=1`: from the front, one or both knees visibly move inward relative to the hip-to-ankle line during the repetition.
- Use `0` for an assessable repetition without the error and `NA` if the relevant body landmarks are occluded or the clip is not judgeable.

Calibration stops with an explicit error if a visible error has no positive or no negative examples in the calibration split. Add correctly labeled examples rather than using a default threshold to imply the class was evaluated.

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
- `annotations/annotator_1.csv` and `annotations/annotator_2.csv`: independent reviewer labels; the current labels match
- `annotations/adjudication.csv`: created only when annotators disagree
- `labels.csv`: consensus labels, created only after completed annotation and adjudication
- `labels_provisional.csv` and `thresholds_provisional.json`: legacy geometry-derived artifacts; do not use for final evaluation
- `thresholds.json`: calibrated thresholds, created from consensus labels
- `rep_thresholds.json`: repetition thresholds learned from calibration clips
- `create_labels.py`: creates blank annotation templates without overwriting existing work
- `reconcile_labels.py`: agreement, adjudication, and consensus workflow
- `benchmark_results.json`: recorded-video benchmark output
- `sessions/`: local metrics-only JSON session records (gitignored; no webcam video is saved)
- `PARTICIPANT_CONSENT_TEMPLATE.md`: unsigned consent aid; signed records belong outside Git
- `review_rep.py`: opens a clip around a selected repetition

## Validation status

With the current calibration split, held-out repetition counting is exact on 13 of 14 test clips, with a mean absolute error of 0.07 repetitions per clip. `anthony_06` was intentionally recorded as a form-error example and its true repetition count remains 8. The detector counts 7, so this is still a one-repetition undercount, not an intentional exception to the counting metric. Test counts are not used during threshold selection.

Two annotators independently reviewed all 148 detected repetitions, and their labels matched. The sole positive form-error label is insufficient depth on `anthony_06` rep 2; all other assessable labels are negative. Cohen's kappa is 1.00 for depth and undefined for lean and valgus because those labels contain only one class.

The calibration split has no positive examples for depth, lean, or valgus, so form-error thresholds cannot be calibrated and valid held-out F1 scores are unavailable. `evaluate` still reports repetition-count results and explicitly skips form-error F1 and robustness metrics while calibrated thresholds are missing. Add independently labeled positive examples to the calibration split and ensure the test split includes both positive and negative examples for each error being evaluated. Do not move the held-out `anthony_06` example into calibration. Earlier 1.00 depth and lean F1 values came from geometry-derived provisional labels that reused the detector's features and must not be reported as independently validated performance.

`benchmark.py` reports local recorded-video throughput, not webcam-to-feedback latency. Run the webcam demo on the target laptop to capture actual live FPS and latency. Participant consent must be obtained and documented before submission or sharing of identifiable recordings; the signed records must stay outside Git.

The current recorded-clip benchmark on this workstation processed 600 frames at 29.30 FPS (mean frame latency 33.84 ms, p95 34.47 ms) from a 29.57 FPS source. This is close to, but below, the source rate and excludes webcam/display overhead; the proposal's real-time webcam criterion is not yet demonstrated.

Only two participants are currently represented, and the metadata does not encode distinct body-shape groups. It is not enough to substantiate body-shape robustness.
The evaluation's camera, lighting, speed, and person subgroup comparisons are descriptive; the current clips do not fully balance or isolate every factor, so they do not prove causal robustness.

The `videos/` recordings are currently tracked in the repository. Confirm that every participant explicitly agreed to this storage and any planned sharing before pushing or submitting the repository. If that permission is absent, do not distribute the videos; retain them locally with consent and submit only permitted de-identified data.
