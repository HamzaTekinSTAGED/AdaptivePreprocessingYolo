from __future__ import annotations

import argparse
import csv
import math
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results" / "csv"
DEFAULT_MODEL = "yolov8n.pt"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EXPECTED_SPLIT_COUNTS = {"train": 240, "valid": 48, "test": 32}
DATASET_CONFIGS = {
    "raw": {
        "data": PROJECT_ROOT / "data" / "raw" / "data.yaml",
        "project": PROJECT_ROOT / "models" / "raw",
        "run_name": "yolov8n_raw_e50",
        "method": "Raw YOLO",
        "metrics_file": "raw_baseline_metrics.csv",
    },
    "clahe": {
        "data": PROJECT_ROOT / "data" / "clahe" / "data.yaml",
        "project": PROJECT_ROOT / "models" / "clahe",
        "run_name": "yolov8n_clahe_e50",
        "method": "YOLO + CLAHE",
        "metrics_file": "fixed_preprocessing_metrics.csv",
    },
    "denoise": {
        "data": PROJECT_ROOT / "data" / "denoise" / "data.yaml",
        "project": PROJECT_ROOT / "models" / "denoise",
        "run_name": "yolov8n_denoise_e50",
        "method": "YOLO + Denoise",
        "metrics_file": "fixed_preprocessing_metrics.csv",
    },
    "sharpen": {
        "data": PROJECT_ROOT / "data" / "sharpen" / "data.yaml",
        "project": PROJECT_ROOT / "models" / "sharpen",
        "run_name": "yolov8n_sharpen_e50",
        "method": "YOLO + Sharpen",
        "metrics_file": "fixed_preprocessing_metrics.csv",
    },
    "gamma": {
        "data": PROJECT_ROOT / "data" / "gamma" / "data.yaml",
        "project": PROJECT_ROOT / "models" / "gamma",
        "run_name": "yolov8n_gamma_e50",
        "method": "YOLO + Gamma",
        "metrics_file": "fixed_preprocessing_metrics.csv",
    },
    "augmentation": {
        "data": PROJECT_ROOT / "data" / "raw" / "data.yaml",
        "project": PROJECT_ROOT / "models" / "augmentation",
        "run_name": "yolov8n_augmentation_e50",
        "method": "YOLO + Augmentation",
        "metrics_file": "augmentation_metrics.csv",
    },
    "adaptive": {
        "data": PROJECT_ROOT / "data" / "adaptive" / "data.yaml",
        "project": PROJECT_ROOT / "models" / "adaptive",
        "run_name": "yolov8n_adaptive_rule_e50",
        "method": "YOLO + Rule-Based Adaptive",
        "metrics_file": "adaptive_metrics.csv",
    },
    "adaptive_learning": {
        "data": PROJECT_ROOT / "data" / "adaptive_learning" / "data.yaml",
        "project": PROJECT_ROOT / "models" / "adaptive_learning",
        "run_name": "yolov8n_adaptive_learning_e50",
        "method": "YOLO + Learning-Based Adaptive",
        "metrics_file": "adaptive_learning_metrics.csv",
    },
}
FIXED_DATASETS = ("clahe", "denoise", "sharpen", "gamma")
STRONG_AUGMENTATION_ARGS = {
    "hsv_h": 0.03,
    "hsv_s": 0.8,
    "hsv_v": 0.55,
    "degrees": 12.0,
    "translate": 0.15,
    "scale": 0.7,
    "shear": 4.0,
    "perspective": 0.0005,
    "fliplr": 0.5,
    "flipud": 0.0,
    "mosaic": 1.0,
    "mixup": 0.15,
    "cutmix": 0.05,
    "close_mosaic": 10,
}


@dataclass(frozen=True)
class BaselineMetrics:
    method: str
    model: str
    dataset: str
    run_dir: Path
    weights_best: Path
    weights_last: Path
    precision: float
    recall: float
    map50: float
    map50_95: float
    inference_time_ms: float
    imgsz: int
    batch: int
    epochs: int
    device: str


class StrongPixelAugmentation:
    """Photometric, blur, and noise augmentation for YOLO train-time pipelines."""

    def __init__(self, p: float = 1.0, transforms: list | None = None) -> None:
        self.p = p

    def __call__(self, labels: dict[str, Any]) -> dict[str, Any]:
        import cv2
        import numpy as np

        image = labels.get("img")
        if image is None or np.random.random() > self.p:
            return labels

        output = image.copy()
        if np.random.random() < 0.35:
            alpha = float(np.random.uniform(0.75, 1.25))
            beta = float(np.random.uniform(-25, 25))
            output = cv2.convertScaleAbs(output, alpha=alpha, beta=beta)

        if np.random.random() < 0.2:
            gamma = float(np.random.uniform(0.65, 1.45))
            inv_gamma = 1.0 / gamma
            table = ((np.arange(256) / 255.0) ** inv_gamma * 255).astype(np.uint8)
            output = cv2.LUT(output, table)

        if np.random.random() < 0.15:
            kernel = int(np.random.choice([3, 5]))
            output = cv2.GaussianBlur(output, (kernel, kernel), 0)

        if np.random.random() < 0.1:
            output = cv2.medianBlur(output, 3)

        if np.random.random() < 0.2:
            sigma = float(np.random.uniform(3.0, 12.0))
            noise = np.random.normal(0.0, sigma, output.shape).astype(np.float32)
            output = np.clip(output.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        labels["img"] = output
        return labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO baselines for Stages 8-10.")
    parser.add_argument(
        "--dataset",
        choices=tuple(DATASET_CONFIGS),
        default="raw",
        help="Dataset branch to train. Stages 11/12 use adaptive and adaptive_learning.",
    )
    parser.add_argument("--data", type=Path, default=None, help="Override YOLO data.yaml path.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ultralytics model name or .pt path.")
    parser.add_argument("--project", type=Path, default=None, help="Override Ultralytics project directory.")
    parser.add_argument("--name", default=None, help="Override Ultralytics run name.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=16, help="Training batch size.")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs.")
    parser.add_argument("--device", default="0", help="CUDA device id. Stages 8/9 expect GPU device 0.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--workers", type=int, default=4, help="Data loader workers.")
    parser.add_argument("--check-only", action="store_true", help="Run environment and dataset checks without training.")
    parser.add_argument("--exist-ok", action="store_true", default=True, help="Reuse the run directory if it exists.")
    return parser.parse_args()


def parse_data_yaml(data_yaml: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in data_yaml.read_text(encoding="utf-8").splitlines():
        stripped = line.strip().lstrip("\ufeff")
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        values[key.strip()] = value.strip().strip("\"'")
    return values


def resolve_dataset_path(data_yaml: Path, path_value: str) -> Path:
    path = Path(path_value)
    if not path.is_absolute():
        path = data_yaml.parent / path
    return path.resolve()


def count_images(path: Path) -> int:
    if not path.exists():
        raise FileNotFoundError(f"Missing image directory: {path}")
    return sum(1 for item in path.iterdir() if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS)


def count_labels_for_images(images_path: Path) -> int:
    labels_path = images_path.parent / "labels"
    if not labels_path.exists():
        raise FileNotFoundError(f"Missing label directory: {labels_path}")
    image_stems = {item.stem for item in images_path.iterdir() if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS}
    label_stems = {item.stem for item in labels_path.glob("*.txt")}
    if image_stems != label_stems:
        missing_labels = sorted(image_stems - label_stems)[:5]
        missing_images = sorted(label_stems - image_stems)[:5]
        raise AssertionError(f"Image/label mismatch in {images_path.parent.name}: {missing_labels=}, {missing_images=}")
    return len(label_stems)


def validate_dataset(data_yaml: Path) -> dict[str, int]:
    if not data_yaml.exists():
        raise FileNotFoundError(f"Missing data.yaml: {data_yaml}")
    parsed = parse_data_yaml(data_yaml)
    required_keys = {"train": "train", "val": "valid", "test": "test"}
    counts: dict[str, int] = {}
    for yaml_key, split_name in required_keys.items():
        if yaml_key not in parsed:
            raise KeyError(f"Missing '{yaml_key}' in {data_yaml}")
        images_path = resolve_dataset_path(data_yaml, parsed[yaml_key])
        image_count = count_images(images_path)
        label_count = count_labels_for_images(images_path)
        expected = EXPECTED_SPLIT_COUNTS[split_name]
        if image_count != expected or label_count != expected:
            raise AssertionError(
                f"{split_name} count mismatch: images={image_count}, labels={label_count}, expected={expected}"
            )
        counts[split_name] = image_count
    return counts


def import_training_dependencies() -> tuple[Any, Any, str]:
    try:
        import torch
        from ultralytics import YOLO
        import ultralytics
    except ImportError as exc:
        raise RuntimeError(
            "YOLO training requires torch and ultralytics in the active environment. "
            "Activate the project venv first, then run: python scripts/train.py"
        ) from exc
    return torch, YOLO, ultralytics.__version__


def validate_environment(device: str) -> tuple[Any, Any, str]:
    torch, yolo_cls, ultralytics_version = import_training_dependencies()
    if device not in {"cpu", "-1"} and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. YOLO baseline training is configured for GPU device 0 and will not CPU-fallback.")
    if device not in {"cpu", "-1"}:
        device_index = int(str(device).split(",")[0])
        gpu_name = torch.cuda.get_device_name(device_index)
        print(f"CUDA device {device_index}: {gpu_name}")
    print(f"torch: {torch.__version__}")
    print(f"ultralytics: {ultralytics_version}")
    return torch, yolo_cls, ultralytics_version


def safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def extract_metrics(metrics: Any) -> tuple[float, float, float, float, float]:
    box = getattr(metrics, "box", None)
    if box is None:
        raise RuntimeError("Ultralytics validation result did not expose detection box metrics.")

    precision = safe_float(getattr(box, "mp", math.nan))
    recall = safe_float(getattr(box, "mr", math.nan))
    map50 = safe_float(getattr(box, "map50", math.nan))
    map50_95 = safe_float(getattr(box, "map", math.nan))
    speed = getattr(metrics, "speed", {}) or {}
    inference_time = safe_float(speed.get("inference", math.nan) if isinstance(speed, dict) else math.nan)
    return precision, recall, map50, map50_95, inference_time


def install_strong_pixel_augmentation() -> None:
    """Patch Ultralytics' optional pixel augmentation hook without adding a new dependency."""
    try:
        import cv2
        import numpy as np
        from ultralytics.data import augment as yolo_augment
    except ImportError as exc:
        raise RuntimeError("Strong augmentation requires OpenCV and NumPy in the active environment.") from exc

    _ = cv2, np
    yolo_augment.Albumentations = StrongPixelAugmentation
    print("Strong pixel augmentation enabled: photometric jitter, gamma, blur, and noise.")


def training_overrides(dataset: str) -> dict[str, Any]:
    if dataset != "augmentation":
        return {}
    install_strong_pixel_augmentation()
    return dict(STRONG_AUGMENTATION_ARGS)


def copy_weights(run_dir: Path, project: Path) -> tuple[Path, Path]:
    weights_dir = run_dir / "weights"
    best_source = weights_dir / "best.pt"
    last_source = weights_dir / "last.pt"
    if not best_source.exists() or not last_source.exists():
        raise FileNotFoundError(f"Expected weights were not found in {weights_dir}")
    best_target = project / "best.pt"
    last_target = project / "last.pt"
    shutil.copy2(best_source, best_target)
    shutil.copy2(last_source, last_target)
    return best_target, last_target


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def metric_row(metrics: BaselineMetrics) -> dict[str, Any]:
    return {
        "method": metrics.method,
        "model": metrics.model,
        "dataset": metrics.dataset,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "mAP50": metrics.map50,
        "mAP50-95": metrics.map50_95,
        "inference_time_ms": metrics.inference_time_ms,
        "imgsz": metrics.imgsz,
        "batch": metrics.batch,
        "epochs": metrics.epochs,
        "device": metrics.device,
        "run_dir": str(metrics.run_dir),
        "best_pt": str(metrics.weights_best),
        "last_pt": str(metrics.weights_last),
    }


def update_experiment_results(row: dict[str, Any], output_path: Path) -> None:
    fieldnames = list(row)
    rows: list[dict[str, Any]] = []
    if output_path.exists():
        with output_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            existing_fieldnames = reader.fieldnames or []
            for item in reader:
                if item.get("method") != row["method"]:
                    rows.append(item)
            fieldnames = list(dict.fromkeys([*existing_fieldnames, *fieldnames]))
    normalized_rows = []
    for item in [*rows, row]:
        normalized_rows.append({field: item.get(field, "") for field in fieldnames})
    write_csv(output_path, normalized_rows, fieldnames)


def update_dataset_metrics(row: dict[str, Any], output_path: Path) -> None:
    fieldnames = list(row)
    rows: list[dict[str, Any]] = []
    if output_path.exists():
        with output_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            existing_fieldnames = reader.fieldnames or []
            for item in reader:
                if item.get("dataset") != row["dataset"]:
                    rows.append(item)
            fieldnames = list(dict.fromkeys([*existing_fieldnames, *fieldnames]))
    normalized_rows = [{field: item.get(field, "") for field in fieldnames} for item in [*rows, row]]
    write_csv(output_path, normalized_rows, fieldnames)


def run_training(args: argparse.Namespace) -> BaselineMetrics:
    validate_dataset(args.data)
    _, yolo_cls, _ = validate_environment(args.device)

    args.project.mkdir(parents=True, exist_ok=True)
    config = DATASET_CONFIGS[args.dataset]
    print(f"Starting YOLO baseline training for dataset={args.dataset}...")
    print(f"data={args.data}")
    print(f"model={args.model}, imgsz={args.imgsz}, batch={args.batch}, epochs={args.epochs}, device={args.device}")

    model = yolo_cls(args.model)
    extra_train_args = training_overrides(args.dataset)
    if extra_train_args:
        print(f"augmentation_args={extra_train_args}")
    model.train(
        task="detect",
        data=str(args.data),
        imgsz=args.imgsz,
        batch=args.batch,
        epochs=args.epochs,
        device=args.device,
        seed=args.seed,
        workers=args.workers,
        project=str(args.project),
        name=args.name,
        exist_ok=args.exist_ok,
        plots=True,
        **extra_train_args,
    )

    run_dir = args.project / args.name
    best_target, last_target = copy_weights(run_dir, args.project)

    validation_model = yolo_cls(str(best_target))
    validation_metrics = validation_model.val(
        task="detect",
        data=str(args.data),
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(run_dir),
        name="validation",
        exist_ok=True,
        plots=True,
    )
    precision, recall, map50, map50_95, inference_time = extract_metrics(validation_metrics)

    return BaselineMetrics(
        method=str(config["method"]),
        model=args.model,
        dataset=args.dataset,
        run_dir=run_dir,
        weights_best=best_target,
        weights_last=last_target,
        precision=precision,
        recall=recall,
        map50=map50,
        map50_95=map50_95,
        inference_time_ms=inference_time,
        imgsz=args.imgsz,
        batch=args.batch,
        epochs=args.epochs,
        device=args.device,
    )


def assert_no_stage13_outputs() -> None:
    forbidden_dirs = [
        PROJECT_ROOT / "results" / "roboflow",
        PROJECT_ROOT / "results" / "workflow",
    ]
    forbidden_files = [
        DEFAULT_RESULTS_DIR / "roboflow_workflow_predictions.csv",
        DEFAULT_RESULTS_DIR / "roboflow_prediction_summary.csv",
        PROJECT_ROOT / "results" / "figures" / "roboflow_workflow_prediction.png",
        PROJECT_ROOT / "results" / "json" / "roboflow_workflow_prediction.json",
    ]
    for directory in forbidden_dirs:
        if directory.exists() and any(item.is_file() for item in directory.rglob("*")):
            raise AssertionError(f"Stages 11/12 must not create Stage 13 outputs, but files exist in {directory}")
    for path in forbidden_files:
        if path.exists():
            raise AssertionError(f"Stages 11/12 must not create Stage 13 output file: {path}")


def configure_defaults(args: argparse.Namespace) -> argparse.Namespace:
    config = DATASET_CONFIGS[args.dataset]
    if args.data is None:
        args.data = Path(config["data"])
    if args.project is None:
        args.project = Path(config["project"])
    if args.name is None:
        args.name = str(config["run_name"])
    return args


def main() -> int:
    args = parse_args()
    args = configure_defaults(args)
    args.data = args.data.resolve()
    args.project = args.project.resolve()

    split_counts = validate_dataset(args.data)
    print(f"Dataset check passed: {split_counts}")
    validate_environment(args.device)
    if args.check_only:
        assert_no_stage13_outputs()
        print("Preflight checks passed. No training was run.")
        return 0

    metrics = run_training(args)
    row = metric_row(metrics)
    dataset_metrics_path = DEFAULT_RESULTS_DIR / str(DATASET_CONFIGS[args.dataset]["metrics_file"])
    experiment_results_path = DEFAULT_RESULTS_DIR / "experiment_results.csv"
    if args.dataset == "raw":
        write_csv(dataset_metrics_path, [row], list(row))
    else:
        update_dataset_metrics(row, dataset_metrics_path)
    update_experiment_results(row, experiment_results_path)

    results_csv = metrics.run_dir / "results.csv"
    if not results_csv.exists():
        raise FileNotFoundError(f"Ultralytics results.csv was not found: {results_csv}")
    assert_no_stage13_outputs()

    print(f"YOLO baseline completed for dataset={args.dataset}.")
    print(f"run_dir: {metrics.run_dir}")
    print(f"best_pt: {metrics.weights_best}")
    print(f"last_pt: {metrics.weights_last}")
    print(f"dataset metrics: {dataset_metrics_path}")
    print(f"experiment results: {experiment_results_path}")
    print(
        "metrics: "
        f"precision={metrics.precision:.6f}, recall={metrics.recall:.6f}, "
        f"mAP50={metrics.map50:.6f}, mAP50-95={metrics.map50_95:.6f}, "
        f"inference_time_ms={metrics.inference_time_ms:.6f}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        message = str(exc)
        if "out of memory" in message.lower():
            print("CUDA out of memory during YOLO baseline training. Batch fallback is intentionally disabled.", file=sys.stderr)
        print(message, file=sys.stderr)
        raise SystemExit(1) from exc
