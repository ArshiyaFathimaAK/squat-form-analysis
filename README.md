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
- `source`: `own` or `external`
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
# Optional, exploratory only (AI-made labels, not ground truth):
python squat_pipeline.py calibrate labels_ai_review.csv thresholds_ai_review.json
python squat_pipeline.py evaluate labels_ai_review.csv thresholds_ai_review.json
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
3. The repetition counter transitions through standing, descent, bottom, and ascent using hysteresis. A squat that starts before full lockout still counts as a new repetition.
4. Repetition thresholds are selected using `true_reps` from calibration clips only; test-clip counts are never used by the detector.
5. Two annotators independently label each visible error in the templates.
6. Disagreements are recorded and must be adjudicated before consensus labels are written.
7. Calibration chooses form-error thresholds using consensus labels from calibration clips only.
8. Evaluation measures precision, recall, F1, robustness between test clips that differ in only one factor, and held-out repetition accuracy.
9. `benchmark.py` measures recorded-video throughput and feedback latency; saved webcam sessions record live FPS and latency.
10. Live sessions store the view, start/end timestamps, duration, repetition count, and per-rep timing and minimum knee angle locally.

## Labeling protocol

`create_labels.py` creates blank independent annotation templates. It adds blank rows for new repetitions and keeps existing labels. It does not label errors.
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

Calibration skips any error that has no positive or no negative examples in the calibration split, and evaluation then reports it as not evaluated. Add correctly labeled examples rather than using a default threshold to imply the class was evaluated.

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
- `annotations/annotator_1.csv` and `annotations/annotator_2.csv`: human reviewer labels, including jointly decided entries (see notes column)
- `annotations/adjudication.csv`: created only when annotators disagree
- `labels.csv`: consensus labels
- `labels_ai_review.csv`, `thresholds_ai_review.json`, `evaluation_ai_review.txt`: exploratory AI review, not ground truth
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

**Repetition counting.** Counts are exact on all 21 clips (14 of 14 test clips). Front-view counting uses hip drop because the 2D knee angle stays nearly straight when knees cave in. Thresholds are selected on calibration clips only. The partial-lockout rule was added after inspecting a missed repetition in the test clip `anthony_06`, so the test result is not fully blind; before that change it was 13 of 14.

**Human labels.** Labels cover all 152 repetitions. On 2026-11-30 the team jointly reported: depth error on `anthony_06` reps 2 and 3, depth error on `anthony_07`, and valgus error on `anthony_08`; the clip-level reports were applied to every repetition in the clip. `anthony_06` rep 2 lean was not mentioned and was entered as no error. The same joint decision was entered in both annotator files, so agreement and kappa of 1.00 do not measure independent agreement.

**External clip.** `stranger_01` is marked `external` in `clips.csv` and in the calibration split. It is a YouTube video, not our own recording; complete `external_sources.csv` with the URL, creator, and license, and disclose it in the report. The team reported valgus error on all 3 repetitions; depth was not reported and is recorded as `NA`.

**Form errors (official labels).** Output is in `evaluation_results.txt`.

- Depth: threshold `max_hip_depth <= -0.252`; test precision, recall, and F1 are 0.00 (both positives missed, 10 false alarms).
- Valgus: threshold `max_valgus_deviation >= -0.048`, calibrated on only 3 positive repetitions, all from the external clip. Test precision 1.00, recall 0.125, F1 0.222 (1 of 8 positives found, no false alarms). All 8 test positives are in `anthony_08`, so baseline-setup valgus F1 is undefined.
- Lean: not evaluated (no positive labels).

The proposal's 0.80 F1 target is not met.

**Confirmed labels and known mismatches.** The team confirmed these labels on 2026-11-30. `anthony_07` and `anthony_08` have similar measured hip depth (-0.71 to -0.33 and -0.63 to -0.20) but opposite depth labels. With the revised valgus feature, measured only in the deep part of the squat, `anthony_08` (about -0.08 to -0.05) is the least outward of our own clips but still negative (not inward). `anthony_06` rep 3 is the deepest repetition in its clip.

**Exploratory AI review.** One AI reviewer judged still frames of each bottom, having already seen some measurements. `anthony_06` rep 2 was marked positive at the project owner's suggestion. Against those labels, depth has test precision, recall, and F1 of 0.875 (8 positives in 104 reps). Nearly all positives come from one person, room, and camera setup. The 0.80 target is therefore not validated; do not report this as ground-truth performance. Lean and valgus could not be evaluated.

**Robustness.** The current test clips isolate lighting, speed, and person in a few matched comparisons. Camera angle is not isolated because every 45-degree clip is dim.

**Real time.** See `benchmark_results.json` for the latest recorded-video run, which includes high-resolution decoding and depends on laptop power mode. Run a webcam session while plugged in to demonstrate live FPS and latency.

Torso lean is not a rounded-back measurement: MediaPipe Pose has no spine landmarks.

Only two participants are currently represented, and the metadata does not encode distinct body-shape groups. It is not enough to substantiate body-shape robustness.
The matched comparisons are small and descriptive, so they do not prove causal robustness.

The `videos/` recordings are currently tracked in the repository. The team reported on 2026-11-30 that participant consent was obtained. Signed records were not reviewed here and must stay outside Git. Confirm that every participant explicitly agreed to this storage and any planned sharing before pushing or submitting the repository. If that permission is absent, do not distribute the videos; retain them locally with consent and submit only permitted de-identified data.
