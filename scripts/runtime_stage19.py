from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from preprocess import apply_preprocessing


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
RAW_DATASET = DATA_ROOT / "raw"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
CSV_DIR = RESULTS_DIR / "csv"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
JSON_DIR = RESULTS_DIR / "json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FEATURE_COLUMNS = (
    "brightness_mean",
    "contrast_std",
    "blur_laplacian_var",
    "noise_estimate",
    "saturation_mean",
    "sharpness_mean",
    "annotation_count",
)


@dataclass(frozen=True)
class MethodSpec:
    method_id: str
    method: str
    dataset: str
    model_path: Path
    mode: str
    branch: str


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing CSV: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return [{(key or "").lstrip("\ufeff").strip('"'): value for key, value in row.items()} for row in csv.DictReader(handle)]


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_images() -> list[Path]:
    image_dir = RAW_DATASET / "test" / "images"
    images = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
    if len(images) != 32:
        raise AssertionError(f"Expected 32 test images, found {len(images)}")
    return images


def label_count(image_path: Path) -> int:
    label_path = RAW_DATASET / "test" / "labels" / f"{image_path.stem}.txt"
    if not label_path.exists():
        raise FileNotFoundError(f"Missing label file: {label_path}")
    return sum(1 for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip())


def load_controller() -> dict[str, Any]:
    path = MODELS_DIR / "adaptive_learning_controller.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing learning controller model: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def method_specs() -> list[MethodSpec]:
    return [
        MethodSpec("raw", "Raw YOLO", "raw", MODELS_DIR / "raw" / "best.pt", "raw", "raw"),
        MethodSpec("clahe", "YOLO + CLAHE", "clahe", MODELS_DIR / "clahe" / "best.pt", "fixed", "clahe"),
        MethodSpec("denoise", "YOLO + Denoise", "denoise", MODELS_DIR / "denoise" / "best.pt", "fixed", "denoise"),
        MethodSpec("sharpen", "YOLO + Sharpen", "sharpen", MODELS_DIR / "sharpen" / "best.pt", "fixed", "sharpen"),
        MethodSpec("gamma", "YOLO + Gamma", "gamma", MODELS_DIR / "gamma" / "best.pt", "fixed", "gamma"),
        MethodSpec(
            "augmentation",
            "YOLO + Augmentation",
            "augmentation",
            MODELS_DIR / "augmentation" / "best.pt",
            "raw",
            "raw",
        ),
        MethodSpec(
            "adaptive_rule",
            "YOLO + Rule-Based Adaptive",
            "adaptive",
            MODELS_DIR / "adaptive" / "best.pt",
            "adaptive_rule",
            "adaptive_rule",
        ),
        MethodSpec(
            "adaptive_learning",
            "YOLO + Learning-Based Adaptive",
            "adaptive_learning",
            MODELS_DIR / "adaptive_learning" / "best.pt",
            "adaptive_learning",
            "adaptive_learning",
        ),
    ]


def compute_features(image: Any, annotation_count: int, max_side: int = 256) -> dict[str, float]:
    import cv2
    import numpy as np

    height, width = image.shape[:2]
    scale = min(max_side / width, max_side / height, 1.0)
    resized = cv2.resize(image, (max(3, round(width * scale)), max(3, round(height * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float64)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    blur = float(laplacian.var())
    local_mean = cv2.blur(gray, (3, 3))
    noise = float(np.mean(np.abs(gray - local_mean)))
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    saturation = float((hsv[:, :, 1].astype(np.float64) / 255.0).mean())
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sharpness = float(np.sqrt(sobel_x * sobel_x + sobel_y * sobel_y).mean())
    return {
        "brightness_mean": brightness,
        "contrast_std": contrast,
        "blur_laplacian_var": blur,
        "noise_estimate": noise,
        "saturation_mean": saturation,
        "sharpness_mean": sharpness,
        "annotation_count": float(annotation_count),
    }


def rule_branch(features: dict[str, float]) -> str:
    if features["brightness_mean"] < 80.0:
        return "gamma"
    if features["contrast_std"] < 20.0:
        return "clahe"
    if features["noise_estimate"] > 2.85:
        return "denoise"
    if features["blur_laplacian_var"] < 150.0:
        return "sharpen"
    return "raw"


def learning_branch(features: dict[str, float], controller: dict[str, Any]) -> str:
    import numpy as np

    constant = controller.get("constant_branch")
    if constant:
        return str(constant)
    x = np.array([features[column] for column in controller["feature_columns"]], dtype=np.float64)
    mean = np.array(controller["mean"], dtype=np.float64)
    std = np.array(controller["std"], dtype=np.float64)
    weights = np.array(controller["weights"], dtype=np.float64)
    x_design = np.r_[((x - mean) / std), 1.0]
    logits = x_design @ weights
    return str(controller["classes"][int(logits.argmax())])


def apply_branch(image: Any, branch: str) -> Any:
    if branch == "raw":
        return image
    return apply_preprocessing(image, branch)


def synchronize_device(device: str) -> None:
    try:
        import torch

        if device != "cpu" and torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        return


def read_image(path: Path) -> Any:
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def process_image_for_method(
    spec: MethodSpec,
    raw_image: Any,
    annotation_count: int,
    controller: dict[str, Any],
) -> tuple[Any, str, float, float]:
    controller_time_ms = 0.0
    preprocessing_time_ms = 0.0

    if spec.mode == "raw":
        return raw_image, "raw", controller_time_ms, preprocessing_time_ms

    if spec.mode == "fixed":
        start = time.perf_counter()
        processed = apply_branch(raw_image, spec.branch)
        preprocessing_time_ms = (time.perf_counter() - start) * 1000.0
        return processed, spec.branch, controller_time_ms, preprocessing_time_ms

    start = time.perf_counter()
    features = compute_features(raw_image, annotation_count)
    selected_branch = rule_branch(features) if spec.mode == "adaptive_rule" else learning_branch(features, controller)
    controller_time_ms = (time.perf_counter() - start) * 1000.0

    start = time.perf_counter()
    processed = apply_branch(raw_image, selected_branch)
    preprocessing_time_ms = (time.perf_counter() - start) * 1000.0
    return processed, selected_branch, controller_time_ms, preprocessing_time_ms


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def std(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    avg = mean(values)
    return math.sqrt(sum((value - avg) ** 2 for value in values) / (len(values) - 1))


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * pct / 100.0)))
    return ordered[index]


def run_runtime_measurement(imgsz: int, conf: float, device: str, warmup: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from ultralytics import YOLO

    images = test_images()
    controller = load_controller()
    rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for spec in method_specs():
        if not spec.model_path.exists():
            raise FileNotFoundError(f"Missing model weights: {spec.model_path}")
        model = YOLO(str(spec.model_path))

        for image_path in images[:warmup]:
            raw_image = read_image(image_path)
            processed, _branch, _controller_ms, _preprocess_ms = process_image_for_method(
                spec, raw_image, label_count(image_path), controller
            )
            _ = model.predict(source=processed, imgsz=imgsz, conf=conf, device=device, verbose=False)
            synchronize_device(device)

        for image_path in images:
            raw_image = read_image(image_path)
            annotations = label_count(image_path)
            processed, selected_branch, controller_ms, preprocessing_ms = process_image_for_method(
                spec, raw_image, annotations, controller
            )

            synchronize_device(device)
            wall_start = time.perf_counter()
            result = model.predict(source=processed, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
            synchronize_device(device)
            wall_time_ms = (time.perf_counter() - wall_start) * 1000.0
            speed = getattr(result, "speed", {}) or {}
            yolo_preprocess_ms = float(speed.get("preprocess", 0.0))
            yolo_inference_ms = float(speed.get("inference", 0.0))
            yolo_postprocess_ms = float(speed.get("postprocess", 0.0))
            detection_time_ms = yolo_preprocess_ms + yolo_inference_ms + yolo_postprocess_ms
            total_pipeline_time_ms = controller_ms + preprocessing_ms + detection_time_ms

            boxes = getattr(result, "boxes", None)
            detection_count = int(len(boxes)) if boxes is not None else 0
            rows.append(
                {
                    "method": spec.method,
                    "method_id": spec.method_id,
                    "dataset": spec.dataset,
                    "image": image_path.name,
                    "selected_branch": selected_branch,
                    "annotation_count": annotations,
                    "controller_time_ms": controller_ms,
                    "preprocessing_time_ms": preprocessing_ms,
                    "yolo_model_preprocess_ms": yolo_preprocess_ms,
                    "yolo_inference_ms": yolo_inference_ms,
                    "yolo_postprocess_ms": yolo_postprocess_ms,
                    "detection_time_ms": detection_time_ms,
                    "total_pipeline_time_ms": total_pipeline_time_ms,
                    "wall_time_ms": wall_time_ms,
                    "detection_count": detection_count,
                    "model_path": str(spec.model_path),
                }
            )
        print(f"{spec.method}: measured {len(images)} images")

    for spec in method_specs():
        method_rows = [row for row in rows if row["method_id"] == spec.method_id]
        branch_counts = Counter(str(row["selected_branch"]) for row in method_rows)
        summary_rows.append(
            {
                "method": spec.method,
                "method_id": spec.method_id,
                "dataset": spec.dataset,
                "image_count": len(method_rows),
                "mean_controller_time_ms": mean([float(row["controller_time_ms"]) for row in method_rows]),
                "mean_preprocessing_time_ms": mean([float(row["preprocessing_time_ms"]) for row in method_rows]),
                "mean_yolo_model_preprocess_ms": mean([float(row["yolo_model_preprocess_ms"]) for row in method_rows]),
                "mean_yolo_inference_ms": mean([float(row["yolo_inference_ms"]) for row in method_rows]),
                "mean_yolo_postprocess_ms": mean([float(row["yolo_postprocess_ms"]) for row in method_rows]),
                "mean_detection_time_ms": mean([float(row["detection_time_ms"]) for row in method_rows]),
                "mean_total_pipeline_time_ms": mean([float(row["total_pipeline_time_ms"]) for row in method_rows]),
                "std_total_pipeline_time_ms": std([float(row["total_pipeline_time_ms"]) for row in method_rows]),
                "p95_total_pipeline_time_ms": percentile([float(row["total_pipeline_time_ms"]) for row in method_rows], 95.0),
                "mean_wall_time_ms": mean([float(row["wall_time_ms"]) for row in method_rows]),
                "fps_from_pipeline_components": 1000.0
                / mean([float(row["total_pipeline_time_ms"]) for row in method_rows]),
                "realtime_30fps": mean([float(row["total_pipeline_time_ms"]) for row in method_rows]) <= 33.333,
                "selected_branch_counts": "; ".join(f"{branch}:{count}" for branch, count in sorted(branch_counts.items())),
            }
        )
    return rows, summary_rows


def plot_runtime_stacked(summary_rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    labels = [
        row["method"].replace("YOLO + ", "").replace("Rule-Based Adaptive", "Rule Adaptive").replace(
            "Learning-Based Adaptive", "Learn Adaptive"
        )
        for row in summary_rows
    ]
    controller = [float(row["mean_controller_time_ms"]) for row in summary_rows]
    preprocessing = [float(row["mean_preprocessing_time_ms"]) for row in summary_rows]
    detection = [float(row["mean_detection_time_ms"]) for row in summary_rows]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x, preprocessing, label="Preprocessing", color="#38bdf8")
    ax.bar(x, controller, bottom=preprocessing, label="Controller", color="#f59e0b")
    ax.bar(
        x,
        detection,
        bottom=[preprocessing[index] + controller[index] for index in range(len(labels))],
        label="YOLO detection",
        color="#6366f1",
    )
    ax.axhline(33.333, color="#ef4444", linestyle="--", linewidth=1.2, label="30 FPS threshold")
    ax.set_xticks(x, labels, rotation=25, ha="right")
    ax.set_ylabel("Mean time per image (ms)")
    ax.set_title("Pipeline Runtime Breakdown")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "runtime_stacked_bar.png", dpi=180)
    plt.close(fig)


def plot_adaptive_runtime(summary_rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    adaptive_rows = [row for row in summary_rows if row["method_id"] in {"adaptive_rule", "adaptive_learning"}]
    labels = [row["method"].replace("YOLO + ", "") for row in adaptive_rows]
    components = [
        ("Controller", "mean_controller_time_ms", "#f59e0b"),
        ("Preprocessing", "mean_preprocessing_time_ms", "#38bdf8"),
        ("YOLO detection", "mean_detection_time_ms", "#6366f1"),
    ]

    fig, ax = plt.subplots(figsize=(8, 5.4))
    bottoms = [0.0 for _ in labels]
    for label, key, color in components:
        values = [float(row[key]) for row in adaptive_rows]
        ax.bar(labels, values, bottom=bottoms, label=label, color=color)
        bottoms = [bottoms[index] + values[index] for index in range(len(values))]
    ax.axhline(33.333, color="#ef4444", linestyle="--", linewidth=1.2, label="30 FPS threshold")
    ax.set_ylabel("Mean time per image (ms)")
    ax.set_title("Adaptive Pipeline Runtime")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "adaptive_runtime_breakdown.png", dpi=180)
    plt.close(fig)


def plot_fps(summary_rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [
        row["method"].replace("YOLO + ", "").replace("Rule-Based Adaptive", "Rule Adaptive").replace(
            "Learning-Based Adaptive", "Learn Adaptive"
        )
        for row in summary_rows
    ]
    values = [float(row["fps_from_pipeline_components"]) for row in summary_rows]
    fig, ax = plt.subplots(figsize=(12, 5.6))
    ax.bar(labels, values, color="#10b981")
    ax.axhline(30.0, color="#ef4444", linestyle="--", linewidth=1.2, label="30 FPS")
    ax.set_ylabel("FPS from measured components")
    ax.set_title("Pipeline Throughput Estimate")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "runtime_fps_comparison.png", dpi=180)
    plt.close(fig)


def assert_no_stage21_outputs() -> None:
    forbidden = [
        RESULTS_DIR / "tables" / "experimental_setup.csv",
        RESULTS_DIR / "tables" / "robustness_test_results.csv",
        RESULTS_DIR / "figures" / "proposed_pipeline.png",
        RESULTS_DIR / "figures" / "report_ready_figure_index.png",
        RESULTS_DIR / "json" / "report_ready_outputs.json",
    ]
    for path in forbidden:
        if path.exists():
            raise AssertionError(f"Stages 19/20 must not create Stage 21 output: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 19 pipeline runtime analysis.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="0")
    parser.add_argument("--warmup", type=int, default=1)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows, summary_rows = run_runtime_measurement(
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        warmup=args.warmup,
    )
    detail_fields = [
        "method",
        "method_id",
        "dataset",
        "image",
        "selected_branch",
        "annotation_count",
        "controller_time_ms",
        "preprocessing_time_ms",
        "yolo_model_preprocess_ms",
        "yolo_inference_ms",
        "yolo_postprocess_ms",
        "detection_time_ms",
        "total_pipeline_time_ms",
        "wall_time_ms",
        "detection_count",
        "model_path",
    ]
    summary_fields = [
        "method",
        "method_id",
        "dataset",
        "image_count",
        "mean_controller_time_ms",
        "mean_preprocessing_time_ms",
        "mean_yolo_model_preprocess_ms",
        "mean_yolo_inference_ms",
        "mean_yolo_postprocess_ms",
        "mean_detection_time_ms",
        "mean_total_pipeline_time_ms",
        "std_total_pipeline_time_ms",
        "p95_total_pipeline_time_ms",
        "mean_wall_time_ms",
        "fps_from_pipeline_components",
        "realtime_30fps",
        "selected_branch_counts",
    ]
    write_csv(CSV_DIR / "runtime_image_measurements.csv", rows, detail_fields)
    write_csv(CSV_DIR / "runtime_analysis.csv", summary_rows, summary_fields)
    write_csv(TABLES_DIR / "runtime_comparison.csv", summary_rows, summary_fields)
    plot_runtime_stacked(summary_rows)
    plot_adaptive_runtime(summary_rows)
    plot_fps(summary_rows)
    assert_no_stage21_outputs()
    print(f"Stage 19 runtime analysis completed: {CSV_DIR / 'runtime_analysis.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
