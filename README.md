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
- `source`: `own`, `external` (YouTube), or `ai_generated`
- `trim_start_s`, `trim_end_s`: optional, seconds of the clip to use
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
python squat_pipeline.py crossval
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

**Repetition counting.** Counts are exact on 31 of 33 clips (19 of 20 test clips). `stranger_05` is counted as 5 instead of 6 and `arshiya_03_depth` as 6 instead of 5 (feet are out of frame). Counts for the AI, `arshiya`, and `clara` clips were entered by an AI assistant and need a human check. Front-view counting uses hip drop because the 2D knee angle stays nearly straight when knees cave in. Thresholds are selected on calibration clips only. The partial-lockout rule was added after inspecting a missed repetition in the test clip `anthony_06`, so the test result is not fully blind; before that change it was 13 of 14.

**Human labels.** Labels cover 212 repetitions; the 22 AI-clip repetitions are unlabeled. On 2026-11-30 the team jointly reported: depth error on `anthony_06` reps 2 and 3, depth error on `anthony_07`, and valgus error on `anthony_08`; the clip-level reports were applied to every repetition in the clip. `anthony_06` rep 2 lean was not mentioned and was entered as no error. The same joint decision was entered in both annotator files, so agreement and kappa of 1.00 do not measure independent agreement.

**External clip.** `stranger_01` is marked `external` in `clips.csv` and in the calibration split. It is a YouTube video, not our own recording; from the MOVE Athletic channel (name as reported; URL in `external_sources.csv`, no license or permission stated), and it must be disclosed in the report. The project owner reports that the instructor verbally allowed YouTube and AI clips. The team reported valgus error on all 3 repetitions; depth was not reported and is recorded as `NA`.

**AI-generated clips.** `stranger_02` to `stranger_05` were created with Google Generative AI (stated in their embedded C2PA records) and show no real participants. They are included at the project owner's decision and marked `ai_generated`. `stranger_04` is an exact copy of `stranger_03`, so both are in calibration and it adds no independent evidence. Splits were set before labeling, but after the clips had been inspected with the detector. Calibration uses `stranger_03` and `stranger_04`, so repetition and form thresholds are influenced by generated footage; `evaluate` also reports scores by source. Results on these clips do not show performance on real people.

**Error clips filmed by the team.** `anthony_caving` (test), `anthony_shallow` (test), and `anthony_leaning` (calibration) have 10 repetitions each. The team reported valgus, depth, and lean errors respectively on all repetitions. Columns that were not reported are `NA` (see the notes column). Splits were chosen after running the detector on the clips. The team confirmed normal speed.

**Form errors.** Output is in `evaluation_results.txt` (212 labeled repetitions; the AI clips are unlabeled and not scored).

| Error | Baseline-setup F1 | All-test-clips F1 | Note |
|---|---|---|---|
| Valgus | 1.00 (10 positives) | 0.76 (18 positives) | 7 of 8 `anthony_08` positives missed; calibration positives are `stranger_01` (external) and `arshiya_02_valgus` |
| Depth | 0.93 (22 positives) | 0.71 (22 positives) | 14 false alarms; both `anthony_06` positives missed |
| Lean | 1.00 (6 positives, `clara_01_leaning`) | 1.00 (11 positives) | No false alarms |

The team reported depth errors on all `anthony_caving` repetitions after the scores for each possible answer had been shown to the project owner, so that label was not blind; under the earlier rule, with those repetitions labeled deep enough, baseline depth F1 would have been 0.63. "Somewhat" forward lean on `anthony_shallow` rep 1 was entered as no lean error. All baseline depth and valgus positives come from one participant (`anthony`); all baseline lean positives come from another (`clara`). Front-view depth now uses hip drop (`min_leg_ratio`) with its own cutoff, adopted because calibration F1 improved (0.93 vs 0.88). It lowered test F1 (baseline 0.95 to 0.93, all clips 0.78 to 0.71) and was kept, since choosing by test score would be selection on the test set.

**Cross-validation (supplementary).** `python squat_pipeline.py crossval` (saved in `evaluation_crossval.txt`) scores each real clip with form cutoffs fitted on the other clips, then on the other people. Rep detection and method choices were not refitted, and the test results had already been seen.

| Error | Leave one clip out: baseline / all | Leave one person out: baseline / all |
|---|---|---|
| Depth | 0.90 / 0.81 | 0.91 / 0.94 (front-view clips of `anthony` cannot be scored) |
| Valgus | 1.00 / 0.81 | 1.00 / 0.84 |
| Lean | 0.88 / 0.91 | 0.70 / 0.75 |

**New lean clips.** `clara_01_leaning` (test) and `arshiya_04_leaning` (calibration) were split before scoring. They were first entered as dim because of measured brightness (130 and 140); the team then reported that the room lights were fully on, and reported lean errors and adequate depth on every repetition. Those answers were given after the interim scores were shown, so they were not blind; as dim, baseline lean F1 would be undefined. Clara's consent was reported. Videos are kept out of Git.

**Sensitivity.** Baseline depth F1 is 0.93; without `anthony_caving` it is 0.87, and with that clip labeled deep enough it would be 0.61.

**Run including AI-generated clips (interim).** `*_with_ai*` files add the AI clips using the error each was planned for (02 valgus, 03/04 depth, 05 lean), not reviewed by two people; other columns are `NA`. Clips 02 and 05 do not appear to show the planned error. Do not report this as performance on real people.

**`arshiya` clips.** Own webcam recordings (`arshiya_01_lean` test; `arshiya_02_valgus`, `arshiya_03_depth` calibration), trimmed to the exercise with `trim_start_s`/`trim_end_s`, and kept out of Git. They are entered as dim because their measured brightness (88-131) is below every other clip checked; exposure also changes during the valgus clip. Feet are mostly out of frame, so ankle-based values (knee angle) are unreliable.

**Confirmed labels and known mismatches.** The team confirmed these labels on 2026-11-30. `anthony_07` and `anthony_08` have similar measured hip depth (-0.71 to -0.33 and -0.63 to -0.20) but opposite depth labels. With the revised valgus feature, measured only in the deep part of the squat, `anthony_08` (about -0.08 to -0.05) is the least outward of our own clips but still negative (not inward). `anthony_06` rep 3 is the deepest repetition in its clip.

**Exploratory AI review (outdated, 149 repetitions only).** One AI reviewer judged still frames of each bottom, having already seen some measurements. `anthony_06` rep 2 was marked positive at the project owner's suggestion. Against those labels, depth has test precision, recall, and F1 of 0.875 (8 positives in 104 reps). Nearly all positives come from one person, room, and camera setup. The 0.80 target is therefore not validated; do not report this as ground-truth performance. Lean and valgus could not be evaluated.

**Robustness.** The current test clips isolate lighting, speed, and person in a few matched comparisons. Camera angle is not isolated because every 45-degree clip is dim.

**Real time.** A 40-second live webcam session on 2026-11-30 (side view, 1,014 frames) ran at 25.3 FPS with a mean processing latency of 25.9 ms per frame (95th percentile 30.2 ms). Latency excludes camera and display delay. The session recorded 6 repetitions; the last, 1 second after the fifth at 122 degrees, may be a false count and the true count was not recorded. `benchmark_results.json` holds the recorded-video benchmark.

Torso lean is not a rounded-back measurement: MediaPipe Pose has no spine landmarks.

Only two participants are currently represented, and the metadata does not encode distinct body-shape groups. It is not enough to substantiate body-shape robustness.
The matched comparisons are small and descriptive, so they do not prove causal robustness.

The `videos/` recordings are currently tracked in the repository. The team reported on 2026-11-30 that participant consent was obtained. Signed records were not reviewed here and must stay outside Git. Confirm that every participant explicitly agreed to this storage and any planned sharing before pushing or submitting the repository. If that permission is absent, do not distribute the videos; retain them locally with consent and submit only permitted de-identified data.
