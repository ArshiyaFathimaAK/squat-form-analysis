import os
import sys

import pandas as pd


ANNOTATORS = ("annotator_1.csv", "annotator_2.csv")
KEYS = ["clip", "rep"]
LABELS = ["depth_err", "lean_err", "valgus_err"]


def main():
    if not os.path.exists("reps_to_label.csv") or not os.path.exists("clips.csv"):
        sys.exit("Run the reps command and ensure clips.csv exists first.")

    reps = pd.read_csv("reps_to_label.csv")
    clips = pd.read_csv("clips.csv")
    template = reps[["clip", "rep", "bottom_s"]].merge(
        clips[["clip", "view"]], on="clip", validate="many_to_one"
    )
    template = template[["clip", "rep", "view", "bottom_s"]]
    template["depth_err"] = ""
    template["lean_err"] = ""
    template["valgus_err"] = ""
    template["notes"] = ""

    os.makedirs("annotations", exist_ok=True)
    for name in ANNOTATORS:
        path = os.path.join("annotations", name)
        if not os.path.exists(path):
            template.to_csv(path, index=False)
            continue
        existing = pd.read_csv(path, dtype=str, keep_default_na=False)
        known = set(zip(existing["clip"], existing["rep"].astype(int)))
        new = template[[key not in known for key in zip(template["clip"], template["rep"])]]
        if new.empty:
            print(f"Preserving existing annotations: {path}")
        else:
            pd.concat([existing, new.astype(str)]).to_csv(path, index=False)
            print(f"Added {len(new)} blank rows to {path}; existing labels unchanged")
    print(f"Prepared {len(template)} rows for two independent annotators in annotations/.")
    print("Use 0, 1, or NA for visible errors; leave view-inapplicable errors blank.")


if __name__ == "__main__":
    main()
