import pandas as pd

reps = pd.read_csv("reps_to_label.csv")
clips = pd.read_csv("clips.csv")
detected = reps.groupby("clip").size().rename("detected").reset_index()
comparison = clips.merge(detected, on="clip", how="left").fillna({"detected": 0})
test = comparison[comparison["split"] == "test"]

print("test clips:", len(test))
print("test detected:", int(test["detected"].sum()))
print("test expected:", int(test["true_reps"].sum()))
print("exact test clips:", int((test["detected"] == test["true_reps"]).sum()))
print("test mean abs error:",
      round((test["detected"] - test["true_reps"]).abs().mean(), 3))
if "intentional_form_error" in test:
    intentional = test[test["intentional_form_error"] == 1]
    if not intentional.empty:
        print(
            "intentional form-error clips (rep counts still evaluated normally):",
            ", ".join(intentional["clip"].astype(str)),
        )
print("all-clip diagnostic (not held-out performance):")
print("clips:", len(comparison))
print("detected:", int(comparison["detected"].sum()))
print("expected:", int(comparison["true_reps"].sum()))
