import argparse
import json
import os
import platform
import sys
import time

import cv2
import numpy as np

from squat_pipeline import (DEFAULT_REP_TH, DEFAULT_TH, RepCounter, frame_landmarks,
                            live_step, make_landmarker)


def main():
    parser = argparse.ArgumentParser(description="Benchmark MediaPipe on a recorded clip.")
    parser.add_argument("video", help="Path to a recorded squat video")
    parser.add_argument("--view", choices=("side", "front"), default="front")
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--max-dimension", type=int, default=640)
    parser.add_argument("--output", default="benchmark_results.json")
    args = parser.parse_args()
    if args.max_frames < 1 or args.max_dimension < 1:
        parser.error("--max-frames and --max-dimension must be positive integers")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"Could not open video: {args.video}")
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    mp, landmarker = make_landmarker()
    latencies = []
    pose_frames = 0
    frame_index = 0
    buffer, counter = [], RepCounter(DEFAULT_REP_TH["down_angle"], DEFAULT_REP_TH["up_angle"], args.view)
    feedback_latencies = []
    started = time.perf_counter()
    try:
        while frame_index < args.max_frames:
            frame_started = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            captured = time.perf_counter()
            result = frame_landmarks(
                mp, landmarker, frame, int(frame_index * 1000 / source_fps),
                max_dimension=args.max_dimension,
            )
            pose_frames += int(result is not None)
            if result is not None:
                buffer, _, _, _ = live_step(result, buffer, counter, frame_index, DEFAULT_TH, args.view)
            feedback_latencies.append((time.perf_counter() - captured) * 1000)
            latencies.append((time.perf_counter() - frame_started) * 1000)
            frame_index += 1
    finally:
        cap.release()
        landmarker.close()

    elapsed = time.perf_counter() - started
    if not frame_index:
        sys.exit("No video frames were processed.")
    report = {
        "video": os.path.basename(args.video),
        "platform": platform.system(),
        "python": platform.python_version(),
        "frames_processed": frame_index,
        "inference_max_dimension": args.max_dimension,
        "pose_found_frames": pose_frames,
        "source_fps": round(source_fps, 2),
        "processing_fps": round(frame_index / elapsed, 2),
        "mean_frame_latency_ms": round(float(np.mean(latencies)), 2),
        "p95_frame_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "mean_feedback_latency_ms": round(float(np.mean(feedback_latencies)), 2),
        "p95_feedback_latency_ms": round(float(np.percentile(feedback_latencies, 95)), 2),
        "real_time_factor": round((frame_index / elapsed) / source_fps, 3),
        "measurement": "recorded-video decode, pose, features, rep counter and rules; feedback latency excludes decode; no webcam or display",
    }
    with open(args.output, "w", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
