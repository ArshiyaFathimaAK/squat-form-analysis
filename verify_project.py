import pandas as pd

reps = pd.read_csv("reps_to_label.csv")
clips = pd.read_csv("clips.csv")
detected = reps.groupby("clip").size().rename("detected").reset_index()
comparison = clips.merge(detected, on="clip", how="left").fillna({"detected": 0})

print("clips:", len(comparison))
print("detected:", int(comparison["detected"].sum()))
print("expected:", int(comparison["true_reps"].sum()))
print("exact clips:", int((comparison["detected"] == comparison["true_reps"]).sum()))
print("mean abs error:", round((comparison["detected"] - comparison["true_reps"]).abs().mean(), 3))
