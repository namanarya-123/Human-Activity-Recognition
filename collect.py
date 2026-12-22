"""Collect images from a webcam or a labelled video."""
import argparse
import time
import uuid
from pathlib import Path
from common import DATASET, CLASSES, TARGETS, images


def save_image(cv2, frame, folder):
    # Preserve the full scene and aspect ratio; limit storage size.
    height, width = frame.shape[:2]
    scale = min(1.0, 640 / max(height, width))
    if scale < 1:
        frame = cv2.resize(frame, (round(width * scale), round(height * scale)),
                           interpolation=cv2.INTER_AREA)
    path = folder / f"{uuid.uuid4().hex[:16]}.jpg"
    if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise RuntimeError(f"Could not write {path}")


def collect_video(cv2, cap, folder, current, target, interval):
    """Sample a labelled clip without copying the same frame."""
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 0 < fps < 240 else 25.0
    stride = max(1, round(fps * interval))
    frame_number = 0
    while current < target:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_number % stride == 0:
            save_image(cv2, frame, folder)
            current += 1
        frame_number += 1
    return current


def collect_webcam(cv2, cap, folder, current, target, interval, label, split):
    active = False
    last_saved = 0.0
    while current < target:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Could not read from the webcam.")
        now = time.monotonic()
        # Save the original frame, NOT the text overlay.
        if active and now - last_saved >= interval:
            save_image(cv2, frame, folder)
            current += 1
            last_saved = now
        view = frame.copy()
        cv2.rectangle(view, (0, 0), (view.shape[1], 75), (25, 25, 25), -1)
        cv2.putText(view, f"{label.upper()} | {split} | {current}/{target}",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 240, 160), 2)
        prompt = "SPACE: pause/resume | Q: quit" if active else "SPACE: start/resume | Q: quit"
        cv2.putText(view, prompt, (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow("Collect activity images", view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == 32:
            active = not active
            last_saved = time.monotonic()
    return current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=CLASSES)
    parser.add_argument("split", choices=tuple(TARGETS))
    parser.add_argument("--video", type=Path, help="Optional path to a labelled video")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--count", type=int, help="Total target for this folder, not additional images")
    parser.add_argument("--interval", type=float, default=0.5, help="Seconds between saved images")
    args = parser.parse_args()
    target = args.count if args.count is not None else TARGETS[args.split]
    if target < 1 or args.interval <= 0:
        parser.error("Count and interval must be positive.")
    folder = DATASET / args.split / args.label
    folder.mkdir(parents=True, exist_ok=True)
    current = len(images(folder))
    if current >= target:
        print(f"Already have {current} images in {folder}. Nothing to do.")
        return
    if args.video and not args.video.is_file():
        parser.error(f"Video not found: {args.video}")
    import cv2
    source = str(args.video) if args.video else args.camera
    cap = cv2.VideoCapture(source)
    try:
        if not cap.isOpened():
            raise RuntimeError("Could not open the video/webcam. Check the path or camera permissions.")
        print(f"Collecting {args.label} images in {args.split}: {current}/{target}")
        if args.video:
            current = collect_video(cv2, cap, folder, current, target, args.interval)
        else:
            current = collect_webcam(cv2, cap, folder, current, target, args.interval,
                                     args.label, args.split)
        print(f"Saved dataset: {current}/{target} images. Folder: {folder}")
        if current < target:
            print("Run again with another clip or session to complete the folder.")
    finally:
        cap.release()
        if not args.video:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ModuleNotFoundError) as exc:
        raise SystemExit(str(exc))
