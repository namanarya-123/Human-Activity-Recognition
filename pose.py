"""Extract pose keypoints and features for the activity classifier."""
import cv2
import numpy as np
import tensorflow as tf
from common import ROOT

MODEL_PATH = ROOT / "pretrained" / "movenet_lightning.tflite"
SIZE = 192
# MoveNet keypoint indices: shoulders 5/6, elbows 7/8, wrists 9/10,
# hips 11/12, knees 13/14, ankles 15/16.
EDGES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11),
         (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def geometry(frame):
    height, width = frame.shape[:2]
    scale = SIZE / max(height, width)
    h, w = max(1, round(height * scale)), max(1, round(width * scale))
    return h, w, (SIZE - h) // 2, (SIZE - w) // 2


class PoseEstimator:
    """A pretrained deep-learning model; no additional training needed."""
    def __init__(self):
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"Missing pose model: {MODEL_PATH}")
        self.interpreter = tf.lite.Interpreter(model_path=str(MODEL_PATH), num_threads=2)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]

    def extract(self, frame):
        # Resize without distorting the person, and pad to a square.
        h, w, top, left = geometry(frame)
        image = np.zeros((SIZE, SIZE, 3), np.uint8)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image[top:top + h, left:left + w] = cv2.resize(rgb, (w, h))
        self.interpreter.set_tensor(self.input["index"], image[None].astype(self.input["dtype"]))
        self.interpreter.invoke()
        # 17 landmarks, each with normalized y, x, and confidence.
        return self.interpreter.get_tensor(self.output["index"])[0, 0]


def joint_angle(a, b, c):
    first, second = a - b, c - b
    cosine = np.dot(first, second) / (np.linalg.norm(first) * np.linalg.norm(second) + 1e-6)
    return np.arccos(np.clip(cosine, -1, 1)) / np.pi


def features(keypoints):
    # Relative coordinates reduce dependence on image size and location.
    xy = keypoints[:, :2].copy()
    center = xy[[11, 12]].mean(axis=0)
    torso_size = max(np.linalg.norm(xy[[5, 6]].mean(axis=0) - center), 0.02)
    xy = (xy - center) / torso_size
    relative = np.clip(xy, -5, 5)
    # Leg spacing, knee bends and leg positions help distinguish the poses.
    extra = np.hstack([
        np.abs(xy[15] - xy[16]), np.abs(xy[13] - xy[14]),
        np.abs(xy[11] - xy[12]), np.abs(xy[9] - xy[10]),
        joint_angle(xy[11], xy[13], xy[15]),
        joint_angle(xy[12], xy[14], xy[16]),
        np.abs(xy[15] - xy[11]), np.abs(xy[16] - xy[12])
    ])
    return np.hstack([relative[5:].flatten(), keypoints[5:, 2], extra]).astype(np.float32)


def flip(keypoints):
    """Training augmentation: mirror left/right keypoints."""
    mirrored = keypoints.copy()
    mirrored[:, 1] = 1 - mirrored[:, 1]
    for a, b in [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10),
                 (11, 12), (13, 14), (15, 16)]:
        mirrored[[a, b]] = mirrored[[b, a]]
    return mirrored


def clear_pose(keypoints):
    # Only classify when enough torso and lower body landmarks are detected.
    return (keypoints[[5, 6, 11, 12], 2].mean() >= 0.20 and
            keypoints[13:17, 2].mean() >= 0.15)


def draw_pose(frame, keypoints):
    h, w, top, left = geometry(frame)
    fh, fw = frame.shape[:2]
    coords = np.column_stack(((keypoints[:, 1] * SIZE - left) * fw / w,
                              (keypoints[:, 0] * SIZE - top) * fh / h)).astype(int)
    for a, b in EDGES:
        if keypoints[a, 2] >= 0.25 and keypoints[b, 2] >= 0.25:
            cv2.line(frame, tuple(coords[a]), tuple(coords[b]), (60, 220, 180), 2)
    for i in range(5, 17):
        if keypoints[i, 2] >= 0.25:
            cv2.circle(frame, tuple(coords[i]), 3, (255, 255, 255), -1)
