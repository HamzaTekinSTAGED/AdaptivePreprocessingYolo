from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import shutil
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from preprocess import apply_preprocessing


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
RAW_DATASET = DATA_ROOT / "raw"
ROBUSTNESS_ROOT = DATA_ROOT / "robustness"
RESULTS_ROOT = PROJECT_ROOT / "results"
CSV_DIR = RESULTS_ROOT / "csv"
FIGURES_DIR = RESULTS_ROOT / "figures"
ROBUSTNESS_RUN_DIR = RESULTS_ROOT / "robustness" / "val_runs"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FIXED_DATASETS = ("clahe", "denoise", "sharpen", "gamma")
CONDITIONS = ("clean", "gaussian_noise", "blur", "low_contrast", "low_light", "color_shift", "combined")
METHODS = ("raw", "best_fixed", "augmentation", "adaptive_rule", "adaptive_learning")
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
    method_name: str
    model_path: Path
    preprocessing_mode: str


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing CSV: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows: list[dict[str, str]] = []
        for row in csv.DictReader(handle):
            rows.append({(key or "").lstrip("\ufeff").strip('"'): value for key, value in row.items()})
        return rows


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_class_names(data_yaml: Path) -> list[str]:
    for line in data_yaml.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("names:"):
            _, value = line.split(":", 1)
            parsed = ast.literal_eval(value.strip())
            return [str(item) for item in parsed]
    raise KeyError(f"Could not find class names in {data_yaml}")


def best_fixed_dataset() -> str:
    rows = read_csv(CSV_DIR / "experiment_results.csv")
    fixed_rows = [row for row in rows if row.get("dataset") in FIXED_DATASETS]
    if not fixed_rows:
        raise RuntimeError("No fixed preprocessing rows found in experiment_results.csv")
    return str(max(fixed_rows, key=lambda row: float(row["mAP50-95"]))["dataset"])


def load_controller() -> dict[str, Any]:
    path = PROJECT_ROOT / "models" / "adaptive_learning_controller.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing learning controller model: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def clean_generated_root(root: Path) -> None:
    resolved = root.resolve()
    project = PROJECT_ROOT.resolve()
    if not resolved.is_relative_to(project):
        raise ValueError(f"Refusing to clear directory outside project root: {resolved}")
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)


def label_count(label_path: Path) -> int:
    return sum(1 for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip())


def degrade_image(image: Any, condition: str, rng: Any) -> Any:
    import cv2
    import numpy as np

    if condition == "clean":
        return image.copy()
    if condition == "gaussian_noise":
        noise = rng.normal(0.0, 24.0, image.shape).astype(np.float32)
        return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if condition == "blur":
        return cv2.GaussianBlur(image, (9, 9), 0)
    if condition == "low_contrast":
        return np.clip(image.astype(np.float32) * 0.55 + 57.0, 0, 255).astype(np.uint8)
    if condition == "low_light":
        return np.clip(image.astype(np.float32) * 0.42, 0, 255).astype(np.uint8)
    if condition == "color_shift":
        shifted = image.astype(np.float32)
        shifted[:, :, 0] += 28.0
        shifted[:, :, 1] -= 18.0
        shifted[:, :, 2] += 14.0
        return np.clip(shifted, 0, 255).astype(np.uint8)
    if condition == "combined":
        output = np.clip(image.astype(np.float32) * 0.58 + 20.0, 0, 255).astype(np.uint8)
        output = cv2.GaussianBlur(output, (7, 7), 0)
        noise = rng.normal(0.0, 18.0, output.shape).astype(np.float32)
        output = np.clip(output.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        output[:, :, 0] = np.clip(output[:, :, 0].astype(np.float32) + 18.0, 0, 255).astype(np.uint8)
        output[:, :, 2] = np.clip(output[:, :, 2].astype(np.float32) - 12.0, 0, 255).astype(np.uint8)
        return output
    raise ValueError(f"Unknown robustness condition: {condition}")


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
    columns = controller["feature_columns"]
    x = np.array([features[column] for column in columns], dtype=np.float64)
    mean = np.array(controller["mean"], dtype=np.float64)
    std = np.array(controller["std"], dtype=np.float64)
    weights = np.array(controller["weights"], dtype=np.float64)
    x_design = np.r_[((x - mean) / std), 1.0]
    logits = x_design @ weights
    return str(controller["classes"][int(logits.argmax())])


def apply_branch(image: Any, branch: str) -> Any:
    if branch == "raw":
        return image.copy()
    return apply_preprocessing(image, branch)


def method_specs(best_fixed: str) -> list[MethodSpec]:
    return [
        MethodSpec("raw", "Raw YOLO", PROJECT_ROOT / "models" / "raw" / "best.pt", "raw"),
        MethodSpec(
            "best_fixed",
            f"Best Fixed ({best_fixed})",
            PROJECT_ROOT / "models" / best_fixed / "best.pt",
            best_fixed,
        ),
        MethodSpec(
            "augmentation",
            "YOLO + Augmentation",
            PROJECT_ROOT / "models" / "augmentation" / "best.pt",
            "raw",
        ),
        MethodSpec(
            "adaptive_rule",
            "Rule-Based Adaptive",
            PROJECT_ROOT / "models" / "adaptive" / "best.pt",
            "adaptive_rule",
        ),
        MethodSpec(
            "adaptive_learning",
            "Learning-Based Adaptive",
            PROJECT_ROOT / "models" / "adaptive_learning" / "best.pt",
            "adaptive_learning",
        ),
    ]


def write_data_yaml(root: Path, class_names: list[str]) -> None:
    names = "[" + ", ".join(repr(name) for name in class_names) + "]"
    (root / "data.yaml").write_text(
        f"train: images\nval: images\ntest: images\n\nnc: {len(class_names)}\nnames: {names}\n",
        encoding="utf-8",
    )


def build_robustness_datasets(seed: int, class_names: list[str]) -> tuple[str, list[dict[str, Any]]]:
    import cv2
    import numpy as np

    best_fixed = best_fixed_dataset()
    specs = method_specs(best_fixed)
    controller = load_controller()
    clean_generated_root(ROBUSTNESS_ROOT)

    image_paths = sorted(path for path in (RAW_DATASET / "test" / "images").iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
    if len(image_paths) != 32:
        raise AssertionError(f"Expected 32 raw test images, found {len(image_paths)}")

    branch_rows: list[dict[str, Any]] = []
    for condition_index, condition in enumerate(CONDITIONS):
        for spec in specs:
            dataset_root = ROBUSTNESS_ROOT / condition / spec.method_id
            (dataset_root / "images").mkdir(parents=True, exist_ok=True)
            (dataset_root / "labels").mkdir(parents=True, exist_ok=True)
            write_data_yaml(dataset_root, class_names)

        for image_index, image_path in enumerate(image_paths):
            label_path = RAW_DATASET / "test" / "labels" / f"{image_path.stem}.txt"
            annotation_count = label_count(label_path)
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(f"Could not read image: {image_path}")
            rng = np.random.default_rng(seed + condition_index * 1000 + image_index)
            degraded = degrade_image(image, condition, rng)
            features = compute_features(degraded, annotation_count)

            for spec in specs:
                start = time.perf_counter()
                if spec.preprocessing_mode == "adaptive_rule":
                    selected_branch = rule_branch(features)
                    processed = apply_branch(degraded, selected_branch)
                elif spec.preprocessing_mode == "adaptive_learning":
                    selected_branch = learning_branch(features, controller)
                    processed = apply_branch(degraded, selected_branch)
                else:
                    selected_branch = spec.preprocessing_mode
                    processed = apply_branch(degraded, selected_branch)
                preprocess_time_ms = (time.perf_counter() - start) * 1000.0

                dataset_root = ROBUSTNESS_ROOT / condition / spec.method_id
                target_image = dataset_root / "images" / image_path.name
                target_label = dataset_root / "labels" / label_path.name
                ok = cv2.imwrite(str(target_image), processed)
                if not ok:
                    raise IOError(f"Could not write robustness image: {target_image}")
                shutil.copy2(label_path, target_label)
                branch_rows.append(
                    {
                        "condition": condition,
                        "method": spec.method_name,
                        "method_id": spec.method_id,
                        "image": image_path.name,
                        "selected_branch": selected_branch,
                        "preprocess_time_ms": preprocess_time_ms,
                        **{column: features[column] for column in FEATURE_COLUMNS},
                    }
                )

    write_csv(
        CSV_DIR / "robustness_branch_selections.csv",
        branch_rows,
        [
            "condition",
            "method",
            "method_id",
            "image",
            "selected_branch",
            "preprocess_time_ms",
            *FEATURE_COLUMNS,
        ],
    )
    return best_fixed, branch_rows


def safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def extract_metrics(metrics: Any) -> tuple[float, float, float, float, float]:
    box = getattr(metrics, "box", None)
    if box is None:
        raise RuntimeError("Ultralytics validation result did not expose detection box metrics.")
    speed = getattr(metrics, "speed", {}) or {}
    inference_time = safe_float(speed.get("inference", math.nan) if isinstance(speed, dict) else math.nan)
    return (
        safe_float(getattr(box, "mp", math.nan)),
        safe_float(getattr(box, "mr", math.nan)),
        safe_float(getattr(box, "map50", math.nan)),
        safe_float(getattr(box, "map", math.nan)),
        inference_time,
    )


def evaluate_robustness(best_fixed: str, branch_rows: list[dict[str, Any]], imgsz: int, batch: int, device: str) -> list[dict[str, Any]]:
    from ultralytics import YOLO

    specs = method_specs(best_fixed)
    preprocess_times: dict[tuple[str, str], list[float]] = {}
    for row in branch_rows:
        key = (str(row["condition"]), str(row["method_id"]))
        preprocess_times.setdefault(key, []).append(float(row["preprocess_time_ms"]))

    rows: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        for spec in specs:
            if not spec.model_path.exists():
                raise FileNotFoundError(f"Missing model weights: {spec.model_path}")
            data_yaml = ROBUSTNESS_ROOT / condition / spec.method_id / "data.yaml"
            model = YOLO(str(spec.model_path))
            metrics = model.val(
                data=str(data_yaml),
                imgsz=imgsz,
                batch=batch,
                device=device,
                project=str(ROBUSTNESS_RUN_DIR / condition),
                name=spec.method_id,
                exist_ok=True,
                plots=False,
                verbose=False,
            )
            precision, recall, map50, map50_95, inference_time = extract_metrics(metrics)
            key = (condition, spec.method_id)
            mean_preprocess = sum(preprocess_times[key]) / len(preprocess_times[key])
            rows.append(
                {
                    "condition": condition,
                    "method": spec.method_name,
                    "method_id": spec.method_id,
                    "best_fixed_dataset": best_fixed,
                    "precision": precision,
                    "recall": recall,
                    "mAP50": map50,
                    "mAP50-95": map50_95,
                    "preprocess_time_ms": mean_preprocess,
                    "inference_time_ms": inference_time,
                    "total_pipeline_time_ms": mean_preprocess + inference_time,
                    "data_yaml": str(data_yaml),
                    "model_path": str(spec.model_path),
                }
            )
            print(
                f"{condition}/{spec.method_id}: "
                f"P={precision:.4f} R={recall:.4f} mAP50={map50:.4f} mAP50-95={map50_95:.4f}"
            )
    write_csv(
        CSV_DIR / "robustness_results.csv",
        rows,
        [
            "condition",
            "method",
            "method_id",
            "best_fixed_dataset",
            "precision",
            "recall",
            "mAP50",
            "mAP50-95",
            "preprocess_time_ms",
            "inference_time_ms",
            "total_pipeline_time_ms",
            "data_yaml",
            "model_path",
        ],
    )
    return rows


def plot_metric(rows: list[dict[str, Any]], metric: str, output_name: str, ylabel: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 6))
    for method_id in METHODS:
        method_rows = [row for row in rows if row["method_id"] == method_id]
        if not method_rows:
            continue
        label = str(method_rows[0]["method"])
        values = [float(next(row for row in method_rows if row["condition"] == condition)[metric]) for condition in CONDITIONS]
        ax.plot(CONDITIONS, values, marker="o", linewidth=2, label=label)
    ax.set_title(ylabel + " by Degradation")
    ax.set_xlabel("Degradation condition")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=25)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / output_name, dpi=180)
    plt.close(fig)


def plot_runtime(rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    method_labels: list[str] = []
    preprocess_values: list[float] = []
    inference_values: list[float] = []
    for method_id in METHODS:
        method_rows = [row for row in rows if row["method_id"] == method_id]
        method_labels.append(str(method_rows[0]["method"]))
        preprocess_values.append(sum(float(row["preprocess_time_ms"]) for row in method_rows) / len(method_rows))
        inference_values.append(sum(float(row["inference_time_ms"]) for row in method_rows) / len(method_rows))

    x = np.arange(len(method_labels))
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.bar(x, preprocess_values, label="Preprocessing", color="#38bdf8")
    ax.bar(x, inference_values, bottom=preprocess_values, label="YOLO inference", color="#6366f1")
    ax.set_xticks(x, method_labels, rotation=25, ha="right")
    ax.set_ylabel("Mean time per image (ms)")
    ax.set_title("Robustness Runtime by Method")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "robustness_runtime_by_method.png", dpi=180)
    plt.close(fig)


def write_branch_summary(branch_rows: list[dict[str, Any]]) -> None:
    grouped: dict[tuple[str, str], Counter[str]] = {}
    for row in branch_rows:
        key = (str(row["condition"]), str(row["method"]))
        grouped.setdefault(key, Counter())[str(row["selected_branch"])] += 1
    summary_rows: list[dict[str, Any]] = []
    for (condition, method), counts in sorted(grouped.items()):
        for branch, count in sorted(counts.items()):
            summary_rows.append({"condition": condition, "method": method, "selected_branch": branch, "image_count": count})
    write_csv(CSV_DIR / "robustness_branch_summary.csv", summary_rows, ["condition", "method", "selected_branch", "image_count"])


def assert_no_stage15_outputs() -> None:
    forbidden = [
        CSV_DIR / "main_detection_results.csv",
        RESULTS_ROOT / "tables" / "main_detection_results.csv",
        FIGURES_DIR / "main_map_comparison.png",
        FIGURES_DIR / "quantitative_map50_comparison.png",
        FIGURES_DIR / "quantitative_recall_comparison.png",
        FIGURES_DIR / "runtime_comparison_bar.png",
    ]
    for path in forbidden:
        if path.exists():
            raise AssertionError(f"Stage 14 must not create Stage 15 output: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 14 robustness testing on the local test set.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    class_names = parse_class_names(RAW_DATASET / "data.yaml")
    best_fixed, branch_rows = build_robustness_datasets(seed=args.seed, class_names=class_names)
    write_branch_summary(branch_rows)
    rows = evaluate_robustness(best_fixed, branch_rows, imgsz=args.imgsz, batch=args.batch, device=args.device)
    plot_metric(rows, "mAP50", "robustness_map_by_degradation.png", "mAP50")
    plot_metric(rows, "recall", "robustness_recall_by_degradation.png", "Recall")
    plot_metric(rows, "precision", "robustness_precision_by_degradation.png", "Precision")
    plot_runtime(rows)
    assert_no_stage15_outputs()
    print(f"Stage 14 robustness testing completed. best_fixed_dataset={best_fixed}")
    print(f"results={CSV_DIR / 'robustness_results.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
