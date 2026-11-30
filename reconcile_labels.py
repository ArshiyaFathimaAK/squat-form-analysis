import os
import sys

import pandas as pd


ANNOTATION_FILES = [
    os.path.join("annotations", "annotator_1.csv"),
    os.path.join("annotations", "annotator_2.csv"),
]
ADJUDICATION_FILE = os.path.join("annotations", "adjudication.csv")
KEYS = ["clip", "rep"]
LABELS = ["depth_err", "lean_err", "valgus_err"]
VISIBLE_BY_VIEW = {
    "side": {"depth_err", "lean_err"},
    "front": {"depth_err", "valgus_err"},
}
VALID_VALUES = {"0", "1", "NA"}


def normalize_label(value):
    normalized = str(value).strip().upper()
    return {"0.0": "0", "1.0": "1"}.get(normalized, normalized)


def fail(message):
    sys.exit(message)


def read_annotation(path, index):
    if not os.path.exists(path):
        fail(f"Missing annotation file: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = set(KEYS + ["view"] + LABELS)
    if not required.issubset(frame.columns):
        fail(f"{path} must contain columns: {', '.join(sorted(required))}")
    if frame.duplicated(KEYS).any():
        fail(f"{path} contains duplicate clip/rep rows.")
    frame = frame[KEYS + ["view"] + LABELS].rename(
        columns={column: f"{column}_{index}" for column in ["view"] + LABELS}
    )
    return frame


def kappa_and_agreement(left, right):
    pairs = [(a, b) for a, b in zip(left, right) if a in ("0", "1") and b in ("0", "1")]
    if not pairs:
        return 0, None, None
    agree = sum(a == b for a, b in pairs)
    p_observed = agree / len(pairs)
    p_left_one = sum(a == "1" for a, _ in pairs) / len(pairs)
    p_right_one = sum(b == "1" for _, b in pairs) / len(pairs)
    p_expected = p_left_one * p_right_one + (1 - p_left_one) * (1 - p_right_one)
    kappa = None if p_expected == 1 else (p_observed - p_expected) / (1 - p_expected)
    return len(pairs), p_observed, kappa


def main():
    if not os.path.exists("reps_to_label.csv") or not os.path.exists("clips.csv"):
        fail("Run the reps command and ensure clips.csv exists first.")

    annotator_1 = read_annotation(ANNOTATION_FILES[0], "1")
    annotator_2 = read_annotation(ANNOTATION_FILES[1], "2")
    reference = pd.read_csv("reps_to_label.csv", dtype={"clip": str, "rep": str})
    expected_keys = set(map(tuple, reference[KEYS].to_numpy()))
    keys_1 = set(map(tuple, annotator_1[KEYS].to_numpy()))
    keys_2 = set(map(tuple, annotator_2[KEYS].to_numpy()))
    if keys_1 != expected_keys or keys_2 != expected_keys:
        fail("Each annotator must label every repetition in reps_to_label.csv exactly once.")
    if keys_1 != keys_2:
        fail("Annotators must label the same clip/rep rows.")

    # Clips that neither annotator has started are left out instead of guessed.
    blank_1 = annotator_1.groupby("clip")[[f"{label}_1" for label in LABELS]].agg("".join).agg("".join, axis=1)
    blank_2 = annotator_2.groupby("clip")[[f"{label}_2" for label in LABELS]].agg("".join).agg("".join, axis=1)
    unlabeled = sorted(clip for clip in blank_1.index if not blank_1[clip] and not blank_2[clip])
    if unlabeled:
        print("Not labeled yet, left out of labels.csv: " + ", ".join(unlabeled))
    annotator_1 = annotator_1[~annotator_1["clip"].isin(unlabeled)]
    annotator_2 = annotator_2[~annotator_2["clip"].isin(unlabeled)]
    if annotator_1.empty:
        fail("No clip has been labeled yet.")

    combined = annotator_1.merge(annotator_2, on=KEYS, validate="one_to_one")
    if (combined["view_1"] != combined["view_2"]).any():
        fail("Annotators disagree about the camera view metadata.")

    clips = pd.read_csv("clips.csv").set_index("clip")
    for row in combined.itertuples(index=False):
        view = row.view_1
        if view not in VISIBLE_BY_VIEW:
            fail(f"Unsupported view {view!r}; expected side or front.")
        for label in LABELS:
            left = normalize_label(getattr(row, f"{label}_1"))
            right = normalize_label(getattr(row, f"{label}_2"))
            visible = label in VISIBLE_BY_VIEW[view]
            for value in (left, right):
                if visible and value not in VALID_VALUES:
                    fail(f"Both annotators must enter 0, 1, or NA for visible {label}.")
                if not visible and value:
                    fail(f"{label} is not assessed from {view} view; leave it blank.")
        if view != clips.loc[row.clip, "view"]:
            fail(f"View mismatch for {row.clip}, rep {row.rep}.")

    disagreements = []
    for row in combined.itertuples(index=False):
        for label in LABELS:
            left = normalize_label(getattr(row, f"{label}_1"))
            right = normalize_label(getattr(row, f"{label}_2"))
            if left and right and left != right:
                disagreements.append({
                    "clip": row.clip,
                    "rep": row.rep,
                    "view": row.view_1,
                    "error": label,
                    "annotator_1": left,
                    "annotator_2": right,
                    "adjudicated": "",
                    "notes": "",
                })

    if os.path.exists(ADJUDICATION_FILE):
        adjudication = pd.read_csv(ADJUDICATION_FILE, dtype=str, keep_default_na=False)
        expected = {(r["clip"], r["rep"], r["error"]) for r in disagreements}
        actual = set(map(tuple, adjudication[["clip", "rep", "error"]].to_numpy()))
        if actual != expected:
            fail("adjudication.csv does not match the current disagreements; review it before continuing.")
    elif disagreements:
        pd.DataFrame(disagreements).to_csv(ADJUDICATION_FILE, index=False)
        fail(f"Found {len(disagreements)} disagreements. Complete {ADJUDICATION_FILE}, then rerun.")
    else:
        adjudication = pd.DataFrame(columns=["clip", "rep", "error", "adjudicated"])

    adjudicated = {}
    if not adjudication.empty:
        for row in adjudication.itertuples(index=False):
            value = normalize_label(row.adjudicated)
            if value not in VALID_VALUES:
                fail("Fill each adjudicated value with 0, 1, or NA after discussing the disagreement.")
            adjudicated[(row.clip, row.rep, row.error)] = value

    for label in LABELS:
        left = combined[f"{label}_1"].map(normalize_label)
        right = combined[f"{label}_2"].map(normalize_label)
        n, agreement, kappa = kappa_and_agreement(left, right)
        agreement_text = "n/a" if agreement is None else f"{agreement:.3f}"
        kappa_text = "undefined" if kappa is None else f"{kappa:.3f}"
        print(f"{label}: paired binary labels={n}, agreement={agreement_text}, kappa={kappa_text}")

    consensus = []
    for row in combined.itertuples(index=False):
        result = {"clip": row.clip, "rep": row.rep}
        for label in LABELS:
            left = normalize_label(getattr(row, f"{label}_1"))
            right = normalize_label(getattr(row, f"{label}_2"))
            result[label] = left if left == right else adjudicated[(row.clip, row.rep, label)]
        consensus.append(result)

    features = pd.read_csv("reps_to_label.csv")
    consensus_frame = pd.DataFrame(consensus)
    consensus_frame["rep"] = pd.to_numeric(consensus_frame["rep"], errors="raise").astype(int)
    output = features.drop(columns=LABELS, errors="ignore").merge(
        consensus_frame, on=KEYS, validate="one_to_one"
    )
    output.to_csv("labels.csv", index=False)
    print(f"Wrote consensus labels.csv with {len(output)} reps.")


if __name__ == "__main__":
    main()
