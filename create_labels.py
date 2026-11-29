import pandas as pd

reps = pd.read_csv("reps_to_label.csv")
clips = pd.read_csv("clips.csv")
labels = reps.merge(clips[["clip", "view"]], on="clip", how="left")

labels["depth_err"] = (labels["min_knee_angle"] > 100.0).astype(int)
labels["lean_err"] = (
    (labels["view"] == "side") & (labels["max_torso_lean"] > 45.0)
).astype(int)
labels["valgus_err"] = (
    (labels["view"] == "front") & (labels["min_knee_ankle_ratio"] < 0.9)
).astype(int)

labels.loc[labels["view"] == "front", "lean_err"] = None
labels.loc[labels["view"] == "side", "valgus_err"] = None
labels = labels.drop(columns=["view"])
labels.to_csv("labels.csv", index=False)

print(f"Wrote labels.csv with {len(labels)} reps")
print(labels[["depth_err", "lean_err", "valgus_err"]].notna().sum().to_string())
print(
    "positives:",
    labels["depth_err"].sum(),
    labels["lean_err"].sum(),
    labels["valgus_err"].sum(),
)
