"""Classify a webcam or recorded video as Standing / Walking."""
import argparse
import time
from collections import deque
from pathlib import Path
from common import CLASSES, MODEL


class MotionTracker:
    """Use recent pose landmarks to distinguish motion from a still image.

    Thresholds are heuristics, not probabilities or learned weights.
    Coordinates are normalized by torso length, so subject size matters less.
    """
    def __init__(self, np):
        self.np = np
        self.history = deque()

    def clear(self):
        self.history.clear()

    def update(self, keypoints, timestamp):
        np = self.np
        xy = keypoints[:, :2]
        upper = xy[[5, 6]].mean(axis=0)
        hips = xy[[11, 12]].mean(axis=0)
        center = (upper + hips) / 2
        scale = max(float(np.linalg.norm(upper - hips)), 0.02)
        # A vector between the ankles captures changes in the person's stride.
        ankle_gap = (xy[15] - xy[16]) / scale
        ankle_quality = float(keypoints[[15, 16], 2].min())
        self.history.append((timestamp, center, scale, ankle_gap, ankle_quality))
        while self.history and timestamp - self.history[0][0] > 0.85:
            self.history.popleft()
        if len(self.history) < 5 or timestamp - self.history[0][0] < 0.45:
            return None

        t = np.array([item[0] for item in self.history])
        centers = np.array([item[1] for item in self.history])
        sizes = np.array([item[2] for item in self.history])
        gaps = np.array([item[3] for item in self.history])
        quality = np.array([item[4] for item in self.history])

        # Compare robust medians at the start and end of the window.
        n = max(2, len(t) // 4)
        dt = max(float(np.median(t[-n:]) - np.median(t[:n])), 0.1)
        typical_size = max(float(np.median(sizes)), 0.02)
        travel = float(np.linalg.norm(np.median(centers[-n:], axis=0) -
                                     np.median(centers[:n], axis=0)) / typical_size / dt)
        approach = float(abs(np.median(sizes[-n:]) - np.median(sizes[:n])) /
                         typical_size / dt)
        valid_gaps = gaps[quality >= 0.12]
        stride = 0.0
        reliable_feet = len(valid_gaps) >= max(4, len(t) // 2)
        if reliable_feet:
            stride = float(np.linalg.norm(np.percentile(valid_gaps, 90, axis=0) -
                                          np.percentile(valid_gaps, 10, axis=0)))

        # Moving sideways, changing distance plus leg motion, or a clear stride.
        if travel >= 0.65 or (approach >= 0.20 and stride >= 0.13) or (
                reliable_feet and stride >= 0.56):
            return "Walking"
        # A still pose over the full window can correct a walking-looking still image.
        if timestamp - t[0] >= 0.72 and travel < 0.19 and approach < 0.14 and stride < 0.19 and reliable_feet:
            return "Standing"
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, help="Use a recorded video instead of the webcam")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--output", type=Path,
                        help="Optional annotated MP4 file (recorded video only)")
    parser.add_argument("--no-display", action="store_true",
                        help="Use with --video and --output to process without a window")
    parser.add_argument("--pose-only", action="store_true", help="Disable temporal motion checks for comparison")
    args = parser.parse_args()
    if args.output and not args.video:
        parser.error("--output requires --video.")
    if args.no_display and not (args.video and args.output):
        parser.error("--no-display requires --video and --output.")
    if args.video and not args.video.is_file():
        parser.error(f"Video not found: {args.video}")
    if args.output and args.output.resolve() == args.video.resolve():
        parser.error("Input and output video must be different.")
    if not MODEL.is_file():
        raise SystemExit("No trained model found. Run python train.py first.")

    import cv2
    import numpy as np
    import tensorflow as tf
    from pose import PoseEstimator, features, clear_pose, draw_pose
    estimator = PoseEstimator()
    model = tf.keras.models.load_model(MODEL, compile=False)
    cap = cv2.VideoCapture(str(args.video) if args.video else args.camera)
    recent_predictions = deque(maxlen=5)
    motion = MotionTracker(np)
    motion_history = deque()
    time_origin = time.monotonic()
    writer = None
    processed = 0
    frame_counts = {"Standing": 0, "Walking": 0, "Checking motion": 0, "No clear pose": 0}
    try:
        if not cap.isOpened():
            raise RuntimeError("Could not open the video/webcam.")
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        video_fps = video_fps if 0 < video_fps < 240 else 25.0

        while True:
            start = time.monotonic()
            ok, frame = cap.read()
            if not ok:
                break
            keypoints = estimator.extract(frame)
            timestamp = processed / video_fps if args.video else time.monotonic() - time_origin
            if clear_pose(keypoints):
                probabilities = np.asarray(model(features(keypoints)[None], training=False))[0]
                recent_predictions.append(probabilities)
                probabilities = np.mean(recent_predictions, axis=0)
                index = int(np.argmax(probabilities))
                label = CLASSES[index].capitalize()
                confidence = float(probabilities[index]) * 100
                motion_label = None if args.pose_only else motion.update(keypoints, timestamp)
                if motion_label is not None:
                    motion_history.append((timestamp, motion_label))
                while motion_history and timestamp - motion_history[0][0] > 0.60:
                    motion_history.popleft()
                if not args.pose_only and (len(motion.history) < 5 or
                        timestamp - motion.history[0][0] < 0.45):
                    label = "Checking motion"
                    message = "Checking motion..."
                elif motion_history:
                    label = motion_history[-1][1]
                    message = f"{label} | motion check"
                else:
                    message = f"{label} | pose {confidence:.1f}%"
                color = (90, 230, 130) if label == "Standing" else (
                    (120, 200, 255) if label == "Walking" else (255, 210, 100))
                draw_pose(frame, keypoints)
            else:
                recent_predictions.clear()
                motion.clear()
                motion_history.clear()
                label = "No clear pose"
                message = label
                color = (255, 210, 100)
            frame_counts[label] += 1

            cv2.rectangle(frame, (0, 0), (frame.shape[1], 70), (25, 25, 25), -1)
            cv2.putText(frame, message, (12, 31), cv2.FONT_HERSHEY_SIMPLEX,
                        0.75, color, 2, cv2.LINE_AA)
            cv2.putText(frame, "Human Activity Recognition | Q: quit", (12, 57),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

            if args.output:
                if writer is None:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                                             video_fps, (width, height))
                    if not writer.isOpened():
                        raise RuntimeError("Could not create output video.")
                writer.write(frame)

            processed += 1
            if not args.no_display:
                cv2.imshow("Human Activity Recognition", frame)
                elapsed = time.monotonic() - start
                delay = max(1, round(1000 * (1 / video_fps - elapsed))) if args.video else 1
                if cv2.waitKey(delay) & 0xFF in (ord("q"), 27):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()
    print(f"Processed {processed} frames. Predictions: {frame_counts}")
    if not processed:
        raise RuntimeError("No video frames were decoded.")
    if args.output:
        print(f"Saved annotated video: {args.output}")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        raise SystemExit(str(exc))
