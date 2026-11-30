import argparse
import glob
import os
import sys

import cv2
import pandas as pd


def clip_key(stem):
    head, separator, tail = stem.lower().rpartition("_")
    if separator and tail.isdigit():
        return head, int(tail)
    return stem.lower(), None


def main():
    parser = argparse.ArgumentParser(description="Review a squat repetition around its detected bottom.")
    parser.add_argument("clip", help="Clip ID, for example anthony_01")
    parser.add_argument("rep", type=int, help="1-based repetition number")
    parser.add_argument("--window", type=float, default=2.0, help="Seconds shown before and after bottom")
    args = parser.parse_args()

    reps = pd.read_csv("reps_to_label.csv")
    rows = reps[(reps["clip"] == args.clip) & (reps["rep"] == args.rep)]
    if rows.empty:
        sys.exit(f"No detected repetition {args.rep} for clip {args.clip}.")
    bottom = float(rows.iloc[0]["bottom_s"])
    wanted = clip_key(args.clip)
    video_path = next(
        (path for path in glob.glob(os.path.join("videos", "*"))
         if clip_key(os.path.splitext(os.path.basename(path))[0]) == wanted),
        None,
    )
    if video_path is None:
        sys.exit(f"Could not find a video for clip {args.clip} in videos/.")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    start = max(0.0, bottom - args.window)
    end = bottom + args.window
    start_frame, end_frame = round(start * fps), round(end * fps)
    print(f"Reviewing {args.clip} rep {args.rep}, bottom={bottom:.2f}s. Press q to close.")
    frame_index = 0
    try:
        # Decode in order: seeking drifts on these phone videos and would show a
        # different moment than the extracted landmarks.
        while frame_index <= end_frame:
            if not cap.grab():
                break
            if frame_index >= start_frame:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                cv2.imshow(f"{args.clip} rep {args.rep}", frame)
                if cv2.waitKey(max(1, int(1000 / fps))) & 0xFF == ord("q"):
                    break
            frame_index += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
