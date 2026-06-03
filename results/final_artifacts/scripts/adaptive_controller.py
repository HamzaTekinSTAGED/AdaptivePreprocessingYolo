from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV_DIR = PROJECT_ROOT / "results" / "csv"
RESULTS_FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
RESULTS_TABLES_DIR = PROJECT_ROOT / "results" / "tables"
RAW_DATASET = PROJECT_ROOT / "data" / "raw"
RULE_ADAPTIVE_DATASET = PROJECT_ROOT / "data" / "adaptive"
LEARNING_ADAPTIVE_DATASET = PROJECT_ROOT / "data" / "adaptive_learning"
EXPECTED_SPLIT_COUNTS = {"train": 240, "valid": 48, "test": 32}
BRANCHES = ("raw", "clahe", "denoise", "sharpen", "gamma")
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
class ControllerModel:
    classes: list[str]
    feature_columns: list[str]
    mean: list[float]
    std: list[float]
    weights: list[list[float]]
    constant_branch: str | None = None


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


def to_float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    if value == "":
        return math.nan
    return float(value)


def validate_yolo_dataset(data_root: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for split, expected in EXPECTED_SPLIT_COUNTS.items():
        image_dir = data_root / split / "images"
        label_dir = data_root / split / "labels"
        if not image_dir.exists() or not label_dir.exists():
            raise FileNotFoundError(f"Missing YOLO split directories under {data_root / split}")
        image_stems = {item.stem for item in image_dir.iterdir() if item.is_file()}
        label_stems = {item.stem for item in label_dir.glob("*.txt")}
        if image_stems != label_stems:
            raise AssertionError(f"Image/label mismatch in {data_root / split}")
        if len(image_stems) != expected:
            raise AssertionError(f"{data_root.name}/{split} count={len(image_stems)}, expected={expected}")
        counts[split] = len(image_stems)
    if not (data_root / "data.yaml").exists():
        raise FileNotFoundError(f"Missing data.yaml: {data_root / 'data.yaml'}")
    return counts


def setup_matplotlib() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def run_rule_based_outputs() -> None:
    selection_path = RESULTS_CSV_DIR / "adaptive_preprocessing_selection.csv"
    feature_path = RESULTS_CSV_DIR / "image_condition_features.csv"
    selection_rows = read_csv(selection_path)
    _ = read_csv(feature_path)
    counts = validate_yolo_dataset(RULE_ADAPTIVE_DATASET)

    branch_counts = Counter(row["selected_branch"] for row in selection_rows)
    summary_rows = [
        {"item": "dataset", "name": RULE_ADAPTIVE_DATASET.name, "value": str(sum(counts.values()))},
        *[
            {"item": "split_count", "name": split, "value": count}
            for split, count in counts.items()
        ],
        *[
            {"item": "branch_count", "name": branch, "value": branch_counts.get(branch, 0)}
            for branch in BRANCHES
        ],
    ]
    write_csv(RESULTS_TABLES_DIR / "adaptive_rule_based_summary.csv", summary_rows, ["item", "name", "value"])

    plt = setup_matplotlib()
    RESULTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    ordered_branches = [branch for branch in BRANCHES if branch_counts.get(branch, 0) > 0]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(ordered_branches, [branch_counts[branch] for branch in ordered_branches], color="#3b82f6")
    ax.set_title("Rule-Based Adaptive Branch Counts")
    ax.set_xlabel("Selected branch")
    ax.set_ylabel("Image count")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULTS_FIGURES_DIR / "adaptive_rule_branch_counts.png", dpi=180)
    plt.close(fig)

    colors = {
        "raw": "#4b5563",
        "clahe": "#2563eb",
        "denoise": "#16a34a",
        "sharpen": "#dc2626",
        "gamma": "#ca8a04",
    }
    fig, ax = plt.subplots(figsize=(8, 5.6))
    for branch in BRANCHES:
        xs = [to_float(row, "brightness_mean") for row in selection_rows if row["selected_branch"] == branch]
        ys = [to_float(row, "contrast_std") for row in selection_rows if row["selected_branch"] == branch]
        if xs:
            ax.scatter(xs, ys, s=28, alpha=0.72, label=branch, color=colors[branch], edgecolors="none")
    ax.set_title("Image Condition vs Rule-Based Branch")
    ax.set_xlabel("Brightness mean")
    ax.set_ylabel("Contrast std")
    ax.grid(alpha=0.22)
    ax.legend(title="Branch", frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS_FIGURES_DIR / "adaptive_rule_condition_by_branch.png", dpi=180)
    plt.close(fig)

    print(f"Rule-based adaptive dataset validated: {counts}")
    print(f"Rule-based branch counts: {dict(branch_counts)}")


def import_yolo() -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Learning-based controller label generation requires ultralytics in the active environment.") from exc
    return YOLO


def label_count(image_name: str, split: str) -> int:
    label_path = RAW_DATASET / split / "labels" / f"{Path(image_name).stem}.txt"
    if not label_path.exists():
        raise FileNotFoundError(f"Missing label for {image_name}: {label_path}")
    return sum(1 for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip())


def prediction_score(result: Any, expected_count: int) -> tuple[float, int, float]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or boxes.conf is None or len(boxes.conf) == 0:
        return 0.0, 0, 0.0
    confidences = sorted((float(value) for value in boxes.conf.detach().cpu().tolist()), reverse=True)
    detection_count = len(confidences)
    top_count = max(1, min(expected_count, detection_count))
    mean_conf = sum(confidences[:top_count]) / top_count
    count_penalty = 1.0 - min(abs(detection_count - expected_count) / max(expected_count, 1), 1.0) * 0.15
    return mean_conf * count_penalty, detection_count, mean_conf


def generate_learning_branch_labels(device: str, imgsz: int) -> list[dict[str, Any]]:
    YOLO = import_yolo()
    feature_rows = [row for row in read_csv(RESULTS_CSV_DIR / "image_condition_features.csv") if row["split"] == "valid"]
    if len(feature_rows) != EXPECTED_SPLIT_COUNTS["valid"]:
        raise AssertionError(f"Expected 48 validation feature rows, found {len(feature_rows)}")

    output_rows: list[dict[str, Any]] = []
    score_table: dict[str, dict[str, tuple[float, int, float]]] = defaultdict(dict)
    image_names = [row["image"] for row in feature_rows]

    for branch in BRANCHES:
        weights = PROJECT_ROOT / "models" / branch / "best.pt"
        if not weights.exists():
            raise FileNotFoundError(f"Missing trained branch model: {weights}")
        image_paths = [PROJECT_ROOT / "data" / branch / "valid" / "images" / name for name in image_names]
        missing = [path for path in image_paths if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing {branch} validation image: {missing[0]}")

        model = YOLO(str(weights))
        results = model.predict(
            source=[str(path) for path in image_paths],
            imgsz=imgsz,
            device=device,
            verbose=False,
            batch=16,
            conf=0.001,
        )
        for image_name, result in zip(image_names, results):
            expected = label_count(image_name, "valid")
            score_table[image_name][branch] = prediction_score(result, expected)

    for feature_row in feature_rows:
        image_name = feature_row["image"]
        branch_scores = score_table[image_name]
        target_branch = max(BRANCHES, key=lambda branch: (branch_scores[branch][0], branch_scores[branch][2]))
        row: dict[str, Any] = {
            "split": "valid",
            "image": image_name,
            "target_branch": target_branch,
            "target_score": branch_scores[target_branch][0],
        }
        for branch in BRANCHES:
            score, detections, mean_conf = branch_scores[branch]
            row[f"{branch}_score"] = score
            row[f"{branch}_detections"] = detections
            row[f"{branch}_mean_conf"] = mean_conf
        output_rows.append(row)

    fieldnames = [
        "split",
        "image",
        "target_branch",
        "target_score",
        *[f"{branch}_score" for branch in BRANCHES],
        *[f"{branch}_detections" for branch in BRANCHES],
        *[f"{branch}_mean_conf" for branch in BRANCHES],
    ]
    write_csv(RESULTS_CSV_DIR / "learning_controller_branch_labels.csv", output_rows, fieldnames)
    print(f"Learning target labels generated for {len(output_rows)} validation images.")
    return output_rows


def feature_matrix(rows: list[dict[str, str]], feature_columns: list[str]) -> list[list[float]]:
    matrix: list[list[float]] = []
    for row in rows:
        matrix.append([to_float(row, column) for column in feature_columns])
    return matrix


def train_softmax_controller(label_rows: list[dict[str, Any]], seed: int) -> tuple[ControllerModel, dict[str, Any]]:
    import numpy as np

    feature_rows_by_image = {row["image"]: row for row in read_csv(RESULTS_CSV_DIR / "image_condition_features.csv")}
    rows = [feature_rows_by_image[row["image"]] for row in label_rows]
    labels = [str(row["target_branch"]) for row in label_rows]
    classes = sorted(set(labels), key=lambda item: BRANCHES.index(item))

    x = np.array(feature_matrix(rows, list(FEATURE_COLUMNS)), dtype=np.float64)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std == 0] = 1.0
    x_scaled = (x - mean) / std
    x_design = np.c_[x_scaled, np.ones(len(x_scaled))]

    if len(classes) == 1:
        predictions = [classes[0] for _ in labels]
        model = ControllerModel(
            classes=classes,
            feature_columns=list(FEATURE_COLUMNS),
            mean=mean.tolist(),
            std=std.tolist(),
            weights=np.zeros((x_design.shape[1], 1)).tolist(),
            constant_branch=classes[0],
        )
        metrics = build_controller_metrics(labels, predictions, classes, [0.0 for _ in FEATURE_COLUMNS])
        return model, metrics

    class_to_index = {name: index for index, name in enumerate(classes)}
    y = np.array([class_to_index[label] for label in labels], dtype=np.int64)
    rng = np.random.default_rng(seed)
    weights = rng.normal(0.0, 0.01, size=(x_design.shape[1], len(classes)))
    learning_rate = 0.08
    l2 = 0.001
    epochs = 2500

    for _ in range(epochs):
        logits = x_design @ weights
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y)), y] -= 1.0
        gradient = (x_design.T @ probs) / len(y)
        gradient[:-1] += l2 * weights[:-1]
        weights -= learning_rate * gradient

    logits = x_design @ weights
    predictions = [classes[index] for index in logits.argmax(axis=1)]
    importance = np.abs(weights[:-1]).mean(axis=1).tolist()
    model = ControllerModel(
        classes=classes,
        feature_columns=list(FEATURE_COLUMNS),
        mean=mean.tolist(),
        std=std.tolist(),
        weights=weights.tolist(),
    )
    metrics = build_controller_metrics(labels, predictions, classes, importance)
    return model, metrics


def build_controller_metrics(
    labels: list[str],
    predictions: list[str],
    classes: list[str],
    feature_importance: list[float],
) -> dict[str, Any]:
    confusion = {actual: {predicted: 0 for predicted in classes} for actual in classes}
    correct = 0
    for actual, predicted in zip(labels, predictions):
        confusion[actual][predicted] += 1
        correct += int(actual == predicted)
    accuracy = correct / len(labels) if labels else 0.0
    return {
        "accuracy": accuracy,
        "confusion": confusion,
        "feature_importance": {
            column: feature_importance[index] for index, column in enumerate(FEATURE_COLUMNS)
        },
    }


def predict_branch(model: ControllerModel, row: dict[str, str]) -> tuple[str, dict[str, float]]:
    import numpy as np

    if model.constant_branch:
        return model.constant_branch, {model.constant_branch: 1.0}

    x = np.array([to_float(row, column) for column in model.feature_columns], dtype=np.float64)
    mean = np.array(model.mean, dtype=np.float64)
    std = np.array(model.std, dtype=np.float64)
    weights = np.array(model.weights, dtype=np.float64)
    x_design = np.r_[((x - mean) / std), 1.0]
    logits = x_design @ weights
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()
    probabilities = {branch: float(probs[index]) for index, branch in enumerate(model.classes)}
    return max(probabilities, key=probabilities.get), probabilities


def save_controller_model(model: ControllerModel, metrics: dict[str, Any]) -> None:
    output = {
        "model_type": "softmax_logistic_regression" if not model.constant_branch else "constant",
        "classes": model.classes,
        "feature_columns": model.feature_columns,
        "mean": model.mean,
        "std": model.std,
        "weights": model.weights,
        "constant_branch": model.constant_branch,
        "metrics": metrics,
    }
    path = PROJECT_ROOT / "models" / "adaptive_learning_controller.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")


def write_controller_metrics(model: ControllerModel, metrics: dict[str, Any]) -> None:
    metric_rows = [{"metric": "accuracy", "name": "validation_training_set", "value": metrics["accuracy"]}]
    for actual, predictions in metrics["confusion"].items():
        for predicted, count in predictions.items():
            metric_rows.append({"metric": "confusion", "name": f"{actual}->{predicted}", "value": count})
    for feature, importance in metrics["feature_importance"].items():
        metric_rows.append({"metric": "feature_importance", "name": feature, "value": importance})
    metric_rows.append({"metric": "classes", "name": "count", "value": len(model.classes)})
    write_csv(RESULTS_CSV_DIR / "learning_controller_metrics.csv", metric_rows, ["metric", "name", "value"])


def safe_reset_generated_dataset(root: Path) -> None:
    resolved = root.resolve()
    if not resolved.is_relative_to(PROJECT_ROOT.resolve()):
        raise ValueError(f"Refusing to reset directory outside project root: {resolved}")
    for split in EXPECTED_SPLIT_COUNTS:
        for child in (root / split / "images", root / split / "labels"):
            child.mkdir(parents=True, exist_ok=True)
            for item in child.iterdir():
                if item.is_file():
                    item.unlink()


def create_learning_adaptive_dataset(prediction_rows: list[dict[str, Any]]) -> None:
    safe_reset_generated_dataset(LEARNING_ADAPTIVE_DATASET)
    for row in prediction_rows:
        split = str(row["split"])
        image_name = str(row["image"])
        branch = str(row["predicted_branch"])
        source_image = PROJECT_ROOT / "data" / branch / split / "images" / image_name
        source_label = RAW_DATASET / split / "labels" / f"{Path(image_name).stem}.txt"
        target_image = LEARNING_ADAPTIVE_DATASET / split / "images" / image_name
        target_label = LEARNING_ADAPTIVE_DATASET / split / "labels" / source_label.name
        if not source_image.exists():
            raise FileNotFoundError(f"Missing selected branch image: {source_image}")
        if not source_label.exists():
            raise FileNotFoundError(f"Missing raw label: {source_label}")
        shutil.copy2(source_image, target_image)
        shutil.copy2(source_label, target_label)

    data_yaml = RAW_DATASET / "data.yaml"
    (LEARNING_ADAPTIVE_DATASET / "data.yaml").write_text(data_yaml.read_text(encoding="utf-8"), encoding="utf-8")
    counts = validate_yolo_dataset(LEARNING_ADAPTIVE_DATASET)
    print(f"Learning-based adaptive dataset written: {counts}")


def predict_all_splits(model: ControllerModel) -> list[dict[str, Any]]:
    all_feature_rows = read_csv(RESULTS_CSV_DIR / "image_condition_features.csv")
    prediction_rows: list[dict[str, Any]] = []
    for row in all_feature_rows:
        branch, probabilities = predict_branch(model, row)
        output_row: dict[str, Any] = {
            "split": row["split"],
            "image": row["image"],
            "predicted_branch": branch,
        }
        for feature in FEATURE_COLUMNS:
            output_row[feature] = row[feature]
        for branch_name in model.classes:
            output_row[f"prob_{branch_name}"] = probabilities.get(branch_name, 0.0)
        prediction_rows.append(output_row)

    fieldnames = [
        "split",
        "image",
        "predicted_branch",
        *FEATURE_COLUMNS,
        *[f"prob_{branch}" for branch in model.classes],
    ]
    write_csv(RESULTS_CSV_DIR / "learning_controller_predictions.csv", prediction_rows, fieldnames)
    return prediction_rows


def plot_learning_outputs(model: ControllerModel, metrics: dict[str, Any], prediction_rows: list[dict[str, Any]]) -> None:
    import numpy as np

    plt = setup_matplotlib()
    RESULTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    classes = model.classes
    confusion = np.array(
        [[metrics["confusion"].get(actual, {}).get(predicted, 0) for predicted in classes] for actual in classes],
        dtype=int,
    )
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    im = ax.imshow(confusion, cmap="Blues")
    ax.set_xticks(range(len(classes)), labels=classes, rotation=35, ha="right")
    ax.set_yticks(range(len(classes)), labels=classes)
    ax.set_xlabel("Predicted branch")
    ax.set_ylabel("Target branch")
    ax.set_title("Controller Confusion Matrix")
    for row_index in range(len(classes)):
        for col_index in range(len(classes)):
            ax.text(col_index, row_index, str(confusion[row_index, col_index]), ha="center", va="center", color="#111827")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(RESULTS_FIGURES_DIR / "controller_confusion_matrix.png", dpi=180)
    plt.close(fig)

    importance = metrics["feature_importance"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ordered = sorted(importance, key=importance.get, reverse=True)
    ax.bar(ordered, [importance[key] for key in ordered], color="#10b981")
    ax.set_title("Controller Feature Importance")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Mean absolute weight")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULTS_FIGURES_DIR / "controller_feature_importance.png", dpi=180)
    plt.close(fig)

    counts = Counter(row["predicted_branch"] for row in prediction_rows)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ordered_branches = [branch for branch in BRANCHES if counts.get(branch, 0) > 0]
    ax.bar(ordered_branches, [counts[branch] for branch in ordered_branches], color="#6366f1")
    ax.set_title("Controller Branch Prediction Distribution")
    ax.set_xlabel("Predicted branch")
    ax.set_ylabel("Image count")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULTS_FIGURES_DIR / "controller_branch_prediction_distribution.png", dpi=180)
    plt.close(fig)


def run_learning_based_outputs(device: str, imgsz: int, seed: int) -> None:
    label_rows = generate_learning_branch_labels(device=device, imgsz=imgsz)
    model, metrics = train_softmax_controller(label_rows, seed=seed)
    save_controller_model(model, metrics)
    write_controller_metrics(model, metrics)
    prediction_rows = predict_all_splits(model)
    create_learning_adaptive_dataset(prediction_rows)
    plot_learning_outputs(model, metrics, prediction_rows)
    print(f"Learning controller classes: {model.classes}")
    print(f"Learning controller accuracy on validation-derived labels: {metrics['accuracy']:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build adaptive preprocessing artifacts for Stages 11/12.")
    parser.add_argument("--stage", choices=("rule", "learning", "all"), default="all")
    parser.add_argument("--device", default="0", help="CUDA device for YOLO prediction during Stage 12 label generation.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.stage in {"rule", "all"}:
        run_rule_based_outputs()
    if args.stage in {"learning", "all"}:
        run_learning_based_outputs(device=args.device, imgsz=args.imgsz, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
