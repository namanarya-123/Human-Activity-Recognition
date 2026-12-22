"""Shared settings used by training and prediction."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
OUTPUT = ROOT / "outputs"
MODEL = ROOT / "activity_model.keras"
CLASSES = ("standing", "walking")
TARGETS = {"train": 80, "val": 20}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def images(folder):
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in EXTENSIONS)


def dataset_counts():
    counts = {}
    for split in TARGETS:
        for label in CLASSES:
            folder = DATASET / split / label
            folder.mkdir(parents=True, exist_ok=True)
            counts[(split, label)] = len(images(folder))
    return counts
