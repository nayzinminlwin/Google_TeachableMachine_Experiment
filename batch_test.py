"""Batch-evaluate an exported Teachable Machine Keras model on the test splits."""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
from PIL import Image, ImageOps

try:
    import tf_keras as keras
except ImportError:
    from tensorflow import keras  # type: ignore[no-redef]


BASE_DIR = Path(__file__).resolve().parent

DATASET_SUITES: dict[str, dict[str, list[Path]]] = {
    "original": {
        "Plastics": [BASE_DIR / "Plastics.coco" / "test"],
        "Metal": [BASE_DIR / "Metals.coco" / "test"],
        "Paper": [BASE_DIR / "Papers.coco" / "test"],
    },
    "tuning": {
        "Plastics": [BASE_DIR / "Plastic_DataTuning.coco" / "test"],
        "Metal": [BASE_DIR / "Metal_DataTuning.coco" / "test"],
        "Paper": [BASE_DIR / "Paper_DataTuning.coco" / "test"],
    },
    "first_n_second": {
        "Plastics": [BASE_DIR / "First_n_Second_DataSet" / "Plastics" / "test"],
        "Metal": [BASE_DIR / "First_n_Second_DataSet" / "Metal" / "test"],
        "Paper": [BASE_DIR / "First_n_Second_DataSet" / "Paper" / "test"],
    },
    "combined": {
        "Plastics": [
            BASE_DIR / "First_n_Second_DataSet" / "Plastics" / "test",
            BASE_DIR / "Plastic_DataTuning.coco" / "test",
        ],
        "Metal": [
            BASE_DIR / "First_n_Second_DataSet" / "Metal" / "test",
            BASE_DIR / "Metal_DataTuning.coco" / "test",
        ],
        "Paper": [
            BASE_DIR / "First_n_Second_DataSet" / "Paper" / "test",
            BASE_DIR / "Paper_DataTuning.coco" / "test",
        ],
    },
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_labels(path: Path) -> list[str]:
    """Load class names from Teachable Machine's labels.txt."""
    labels: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        labels.append(parts[1] if len(parts) == 2 else parts[0])
    return labels


def preprocess_image(image_path: Path, size: tuple[int, int] = (224, 224)) -> np.ndarray:
    """Resize, center-crop, and normalize an image to [-1, 1] for Teachable Machine."""
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        fitted = ImageOps.fit(rgb, size, Image.Resampling.LANCZOS)
    arr = np.asarray(fitted, dtype=np.float32)
    return (arr / 127.5) - 1.0


def load_tm_model(model_path: Path):
    """Load the Keras .h5 model, handling Keras 3 DepthwiseConv2D compatibility if needed."""
    try:
        return keras.models.load_model(model_path, compile=False)
    except TypeError as exc:
        if "groups" not in str(exc):
            raise

        class CompatDepthwiseConv2D(keras.layers.DepthwiseConv2D):
            def __init__(self, *args, groups=1, **kwargs):
                super().__init__(*args, **kwargs)

        return keras.models.load_model(
            model_path,
            compile=False,
            custom_objects={"DepthwiseConv2D": CompatDepthwiseConv2D},
        )


def evaluate_suite(
    model,
    class_names: list[str],
    suite_name: str,
    test_dirs_map: dict[str, list[Path]],
) -> tuple[int, int]:
    """Evaluate a single test suite and print per-image and summary metrics."""
    total = 0
    correct = 0
    per_class_total: dict[str, int] = defaultdict(int)
    per_class_correct: dict[str, int] = defaultdict(int)
    confusion: dict[tuple[str, str], int] = defaultdict(int)

    print(f"\n==================== Suite: {suite_name} ====================")
    for true_label, test_dirs in test_dirs_map.items():
        image_paths: list[Path] = []
        for test_dir in test_dirs:
            if not test_dir.exists():
                print(f"[SKIP] Missing test directory: {test_dir}")
                continue
            image_paths.extend(
                sorted(
                    p for p in test_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                )
            )

        if not image_paths:
            print(f"[SKIP] No images found for {true_label}")
            continue

        batch = np.stack([preprocess_image(p) for p in image_paths], axis=0)
        predictions = model.predict(batch, verbose=0)

        print(f"\n=== {true_label} ({len(image_paths)} test images) ===")
        for img_path, probs in zip(image_paths, predictions):
            pred_idx = int(np.argmax(probs))
            pred_label = class_names[pred_idx]
            confidence = float(probs[pred_idx])
            is_correct = pred_label == true_label

            total += 1
            per_class_total[true_label] += 1
            if is_correct:
                correct += 1
                per_class_correct[true_label] += 1
            confusion[(true_label, pred_label)] += 1

            status = "OK  " if is_correct else "MISS"
            print(f"  [{status}] {img_path.name}: pred={pred_label} ({confidence:.2%})")

    if total == 0:
        print("\nNo test images were evaluated.")
        return 0, 0

    print(f"\n=== {suite_name} Summary ===")
    for label in test_dirs_map:
        c_total = per_class_total[label]
        c_correct = per_class_correct[label]
        acc = (c_correct / c_total) if c_total else 0.0
        print(f"  {label:<10}: {c_correct}/{c_total} ({acc:.2%})")
    print(f"  Overall   : {correct}/{total} ({correct / total:.2%})")

    print(f"\n=== {suite_name} Confusion Matrix (rows=true, cols=predicted) ===")
    header = f"{'True \\ Pred':<12}" + "".join(f"{name:>10}" for name in class_names)
    print(header)
    for true_label in test_dirs_map:
        row = f"{true_label:<12}" + "".join(
            f"{confusion[(true_label, pred_label)]:>10}" for pred_label in class_names
        )
        print(row)

    return correct, total


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-test an exported Teachable Machine Keras model.")
    parser.add_argument(
        "--model-dir",
        default="converted_keras",
        help="Folder containing the .h5 model and labels.txt (default: converted_keras)",
    )
    parser.add_argument(
        "--model-name",
        default="3_keras_model.h5",
        help="Model filename inside --model-dir (default: 3_keras_model.h5)",
    )
    parser.add_argument(
        "--suite",
        choices=["original", "tuning", "first_n_second", "combined", "all"],
        default="combined",
        help="Which test set to evaluate (default: combined)",
    )
    args = parser.parse_args()

    model_dir = BASE_DIR / args.model_dir
    model_path = model_dir / args.model_name
    labels_path = model_dir / "labels.txt"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels not found: {labels_path}")

    class_names = load_labels(labels_path)
    model = load_tm_model(model_path)
    print(f"Loaded model: {model_path}")

    suites_to_run = (
        ["first_n_second", "tuning"] if args.suite == "all" else [args.suite]
    )
    grand_correct = 0
    grand_total = 0
    for suite_name in suites_to_run:
        c, t = evaluate_suite(model, class_names, suite_name, DATASET_SUITES[suite_name])
        grand_correct += c
        grand_total += t

    if len(suites_to_run) > 1 and grand_total > 0:
        print(f"\n=== Combined Overall: {grand_correct}/{grand_total} ({grand_correct / grand_total:.2%}) ===")


if __name__ == "__main__":
    main()
