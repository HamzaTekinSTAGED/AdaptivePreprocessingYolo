from __future__ import annotations

import argparse
import ast
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
RAW_DATASET = DATA_ROOT / "raw"
RESULTS_DIR = PROJECT_ROOT / "results"
CSV_DIR = RESULTS_DIR / "csv"
FIGURES_DIR = RESULTS_DIR / "figures"
JSON_DIR = RESULTS_DIR / "json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FIXED_DATASETS = ("clahe", "denoise", "sharpen", "gamma")


@dataclass(frozen=True)
class MethodSpec:
    method: str
    dataset: str
    model_path: Path
    input_dataset: str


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


def parse_class_names(data_yaml: Path) -> list[str]:
    for line in data_yaml.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("names:"):
            _, value = line.split(":", 1)
            return [str(item) for item in ast.literal_eval(value.strip())]
    raise KeyError(f"Could not find class names in {data_yaml}")


def best_fixed_dataset() -> str:
    rows = read_csv(CSV_DIR / "experiment_results.csv")
    fixed_rows = [row for row in rows if row.get("dataset") in FIXED_DATASETS]
    if not fixed_rows:
        raise RuntimeError("No fixed preprocessing rows found in experiment_results.csv")
    return str(max(fixed_rows, key=lambda row: float(row["mAP50-95"]))["dataset"])


def method_specs(best_fixed: str) -> list[MethodSpec]:
    return [
        MethodSpec("Raw YOLO", "raw", PROJECT_ROOT / "models" / "raw" / "best.pt", "raw"),
        MethodSpec("YOLO + CLAHE", "clahe", PROJECT_ROOT / "models" / "clahe" / "best.pt", "clahe"),
        MethodSpec("YOLO + Denoise", "denoise", PROJECT_ROOT / "models" / "denoise" / "best.pt", "denoise"),
        MethodSpec("YOLO + Sharpen", "sharpen", PROJECT_ROOT / "models" / "sharpen" / "best.pt", "sharpen"),
        MethodSpec("YOLO + Gamma", "gamma", PROJECT_ROOT / "models" / "gamma" / "best.pt", "gamma"),
        MethodSpec("YOLO + Augmentation", "augmentation", PROJECT_ROOT / "models" / "augmentation" / "best.pt", "raw"),
        MethodSpec(
            "YOLO + Rule-Based Adaptive",
            "adaptive",
            PROJECT_ROOT / "models" / "adaptive" / "best.pt",
            "adaptive",
        ),
        MethodSpec(
            "YOLO + Learning-Based Adaptive",
            "adaptive_learning",
            PROJECT_ROOT / "models" / "adaptive_learning" / "best.pt",
            "adaptive_learning",
        ),
    ]


def yolo_to_xyxy(values: list[float], width: int, height: int) -> list[float]:
    x_center, y_center, box_width, box_height = values
    x1 = (x_center - box_width / 2.0) * width
    y1 = (y_center - box_height / 2.0) * height
    x2 = (x_center + box_width / 2.0) * width
    y2 = (y_center + box_height / 2.0) * height
    return [max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2)]


def box_area(box: list[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def box_iou(first: list[float], second: list[float]) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = box_area(first) + box_area(second) - intersection
    return intersection / union if union > 0.0 else 0.0


def test_images() -> list[Path]:
    image_dir = RAW_DATASET / "test" / "images"
    images = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise FileNotFoundError(f"No test images found in {image_dir}")
    return images


def load_ground_truths(class_names: list[str]) -> dict[str, list[dict[str, Any]]]:
    import cv2

    ground_truths: dict[str, list[dict[str, Any]]] = {}
    for image_path in test_images():
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        height, width = image.shape[:2]
        label_path = RAW_DATASET / "test" / "labels" / f"{image_path.stem}.txt"
        boxes: list[dict[str, Any]] = []
        for index, line in enumerate(label_path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            parts = line.split()
            class_id = int(parts[0])
            xyxy = yolo_to_xyxy([float(value) for value in parts[1:5]], width, height)
            boxes.append(
                {
                    "gt_id": index,
                    "class_id": class_id,
                    "class_name": class_names[class_id],
                    "xyxy": xyxy,
                    "area_norm": box_area(xyxy) / float(width * height),
                    "image_width": width,
                    "image_height": height,
                }
            )
        ground_truths[image_path.name] = boxes
    return ground_truths


def prediction_boxes(result: Any, class_names: list[str]) -> list[dict[str, Any]]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or boxes.xyxy is None:
        return []
    xyxy_values = boxes.xyxy.detach().cpu().tolist()
    class_values = boxes.cls.detach().cpu().tolist() if boxes.cls is not None else []
    conf_values = boxes.conf.detach().cpu().tolist() if boxes.conf is not None else []
    output: list[dict[str, Any]] = []
    for index, xyxy in enumerate(xyxy_values):
        class_id = int(class_values[index]) if index < len(class_values) else -1
        confidence = float(conf_values[index]) if index < len(conf_values) else math.nan
        output.append(
            {
                "prediction_id": index,
                "class_id": class_id,
                "class_name": class_names[class_id] if 0 <= class_id < len(class_names) else "unknown",
                "confidence": confidence,
                "xyxy": [float(value) for value in xyxy],
            }
        )
    return output


def run_predictions(
    specs: list[MethodSpec], class_names: list[str], imgsz: int, conf: float, device: str
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    from ultralytics import YOLO

    image_names = [path.name for path in test_images()]
    predictions: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for spec in specs:
        if not spec.model_path.exists():
            raise FileNotFoundError(f"Missing model weights: {spec.model_path}")
        sources = [DATA_ROOT / spec.input_dataset / "test" / "images" / image_name for image_name in image_names]
        missing = [str(path) for path in sources if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing inference images for {spec.method}: {missing[:3]}")
        model = YOLO(str(spec.model_path))
        results = model.predict(
            source=[str(path) for path in sources],
            imgsz=imgsz,
            conf=conf,
            device=device,
            verbose=False,
            stream=False,
        )
        predictions[spec.method] = {
            image_name: prediction_boxes(result, class_names) for image_name, result in zip(image_names, results)
        }
        print(f"{spec.method}: predicted {sum(len(items) for items in predictions[spec.method].values())} boxes")
    return predictions


def area_percentile(ground_truths: dict[str, list[dict[str, Any]]], percentile: float = 25.0) -> float:
    values = sorted(gt["area_norm"] for boxes in ground_truths.values() for gt in boxes)
    if not values:
        return 0.0
    index = round((len(values) - 1) * percentile / 100.0)
    return float(values[index])


def match_image(
    gt_boxes: list[dict[str, Any]],
    pred_boxes: list[dict[str, Any]],
    iou_threshold: float,
    low_confidence_threshold: float,
    small_area_threshold: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[tuple[int, int], int]]:
    matched_gt: set[int] = set()
    prediction_rows: list[dict[str, Any]] = []
    false_positive_rows: list[dict[str, Any]] = []
    confusion_counts: dict[tuple[int, int], int] = defaultdict(int)

    sorted_predictions = sorted(pred_boxes, key=lambda box: float(box["confidence"]), reverse=True)
    for pred in sorted_predictions:
        same_class_candidates = [
            (index, box_iou(pred["xyxy"], gt["xyxy"]))
            for index, gt in enumerate(gt_boxes)
            if index not in matched_gt and gt["class_id"] == pred["class_id"]
        ]
        best_same = max(same_class_candidates, key=lambda item: item[1], default=(-1, 0.0))
        all_candidates = [(index, box_iou(pred["xyxy"], gt["xyxy"])) for index, gt in enumerate(gt_boxes)]
        best_any = max(all_candidates, key=lambda item: item[1], default=(-1, 0.0))
        best_gt = gt_boxes[best_any[0]] if best_any[0] >= 0 else None

        if best_same[0] >= 0 and best_same[1] >= iou_threshold:
            matched_gt.add(best_same[0])
            match_status = "true_positive"
            matched = gt_boxes[best_same[0]]
            best_iou = best_same[1]
            confusion_counts[(matched["class_id"], pred["class_id"])] += 1
        elif best_gt is not None and best_any[1] >= iou_threshold and best_gt["class_id"] != pred["class_id"]:
            match_status = "class_confusion"
            matched = best_gt
            best_iou = best_any[1]
            confusion_counts[(matched["class_id"], pred["class_id"])] += 1
        else:
            match_status = "false_positive"
            matched = best_gt
            best_iou = best_any[1]

        small_related = bool(matched and matched["area_norm"] <= small_area_threshold)
        row = {
            "prediction_id": pred["prediction_id"],
            "predicted_class_id": pred["class_id"],
            "predicted_class_name": pred["class_name"],
            "confidence": pred["confidence"],
            "x1": pred["xyxy"][0],
            "y1": pred["xyxy"][1],
            "x2": pred["xyxy"][2],
            "y2": pred["xyxy"][3],
            "match_status": match_status,
            "best_iou": best_iou,
            "matched_gt_id": matched["gt_id"] if matched else "",
            "matched_gt_class_id": matched["class_id"] if matched else "",
            "matched_gt_class_name": matched["class_name"] if matched else "",
            "matched_gt_area_norm": matched["area_norm"] if matched else "",
            "is_low_confidence": float(pred["confidence"]) < low_confidence_threshold,
            "is_small_object_related": small_related,
        }
        prediction_rows.append(row)
        if match_status != "true_positive":
            false_positive_rows.append(row)

    false_negative_rows: list[dict[str, Any]] = []
    for index, gt in enumerate(gt_boxes):
        if index in matched_gt:
            continue
        false_negative_rows.append(
            {
                "gt_id": gt["gt_id"],
                "class_id": gt["class_id"],
                "class_name": gt["class_name"],
                "x1": gt["xyxy"][0],
                "y1": gt["xyxy"][1],
                "x2": gt["xyxy"][2],
                "y2": gt["xyxy"][3],
                "area_norm": gt["area_norm"],
                "is_small_object": gt["area_norm"] <= small_area_threshold,
            }
        )
    return prediction_rows, false_positive_rows, false_negative_rows, confusion_counts


def with_method_context(row: dict[str, Any], spec: MethodSpec, image_name: str) -> dict[str, Any]:
    input_path = DATA_ROOT / spec.input_dataset / "test" / "images" / image_name
    return {
        "method": spec.method,
        "dataset": spec.dataset,
        "input_dataset": spec.input_dataset,
        "image": image_name,
        "input_image": str(input_path),
        **row,
    }


def analyze_errors(
    specs: list[MethodSpec],
    ground_truths: dict[str, list[dict[str, Any]]],
    predictions: dict[str, dict[str, list[dict[str, Any]]]],
    class_names: list[str],
    iou_threshold: float,
    low_confidence_threshold: float,
) -> dict[str, Any]:
    small_area_threshold = area_percentile(ground_truths)
    prediction_rows: list[dict[str, Any]] = []
    fp_rows: list[dict[str, Any]] = []
    fn_rows: list[dict[str, Any]] = []
    image_summary_rows: list[dict[str, Any]] = []
    method_summary_rows: list[dict[str, Any]] = []
    confusion_matrix = [[0 for _ in class_names] for _ in class_names]
    per_method: dict[str, Counter[str]] = defaultdict(Counter)

    for spec in specs:
        confidence_values: list[float] = []
        for image_name, gt_boxes in ground_truths.items():
            pred_boxes = predictions[spec.method][image_name]
            image_prediction_rows, image_fp_rows, image_fn_rows, image_confusion = match_image(
                gt_boxes,
                pred_boxes,
                iou_threshold=iou_threshold,
                low_confidence_threshold=low_confidence_threshold,
                small_area_threshold=small_area_threshold,
            )
            for (true_class, predicted_class), count in image_confusion.items():
                confusion_matrix[true_class][predicted_class] += count
                if true_class != predicted_class:
                    per_method[spec.method][f"{class_names[true_class]} -> {class_names[predicted_class]}"] += count

            contextual_predictions = [with_method_context(row, spec, image_name) for row in image_prediction_rows]
            contextual_fp = [with_method_context(row, spec, image_name) for row in image_fp_rows]
            contextual_fn = [with_method_context(row, spec, image_name) for row in image_fn_rows]
            prediction_rows.extend(contextual_predictions)
            fp_rows.extend(contextual_fp)
            fn_rows.extend(contextual_fn)
            confidence_values.extend(float(row["confidence"]) for row in image_prediction_rows)

            true_positive_count = sum(1 for row in image_prediction_rows if row["match_status"] == "true_positive")
            class_confusion_count = sum(1 for row in image_prediction_rows if row["match_status"] == "class_confusion")
            small_error_count = sum(1 for row in image_fp_rows if row["is_small_object_related"]) + sum(
                1 for row in image_fn_rows if row["is_small_object"]
            )
            image_summary_rows.append(
                {
                    "method": spec.method,
                    "dataset": spec.dataset,
                    "image": image_name,
                    "ground_truth_count": len(gt_boxes),
                    "prediction_count": len(pred_boxes),
                    "true_positive": true_positive_count,
                    "false_positive": len(image_fp_rows),
                    "false_negative": len(image_fn_rows),
                    "class_confusion": class_confusion_count,
                    "low_confidence_count": sum(1 for row in image_prediction_rows if row["is_low_confidence"]),
                    "small_object_error_count": small_error_count,
                    "mean_confidence": sum(float(row["confidence"]) for row in image_prediction_rows) / len(image_prediction_rows)
                    if image_prediction_rows
                    else 0.0,
                    "min_confidence": min((float(row["confidence"]) for row in image_prediction_rows), default=0.0),
                    "max_confidence": max((float(row["confidence"]) for row in image_prediction_rows), default=0.0),
                }
            )

        method_prediction_rows = [row for row in prediction_rows if row["method"] == spec.method]
        method_fp_rows = [row for row in fp_rows if row["method"] == spec.method]
        method_fn_rows = [row for row in fn_rows if row["method"] == spec.method]
        true_positive = sum(1 for row in method_prediction_rows if row["match_status"] == "true_positive")
        false_positive = len(method_fp_rows)
        false_negative = len(method_fn_rows)
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive > 0 else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative > 0 else 0.0
        method_summary_rows.append(
            {
                "method": spec.method,
                "dataset": spec.dataset,
                "image_count": len(ground_truths),
                "ground_truth_count": sum(len(items) for items in ground_truths.values()),
                "prediction_count": len(method_prediction_rows),
                "true_positive": true_positive,
                "false_positive": false_positive,
                "false_negative": false_negative,
                "precision_iou50": precision,
                "recall_iou50": recall,
                "mean_confidence": sum(confidence_values) / len(confidence_values) if confidence_values else 0.0,
                "low_confidence_count": sum(1 for row in method_prediction_rows if row["is_low_confidence"]),
                "class_confusion_count": sum(1 for row in method_prediction_rows if row["match_status"] == "class_confusion"),
                "small_object_error_count": sum(1 for row in method_fp_rows if row["is_small_object_related"])
                + sum(1 for row in method_fn_rows if row["is_small_object"]),
                "small_object_area_threshold": small_area_threshold,
            }
        )

    class_confusion_rows: list[dict[str, Any]] = []
    for true_class, row in enumerate(confusion_matrix):
        for predicted_class, count in enumerate(row):
            if count <= 0:
                continue
            class_confusion_rows.append(
                {
                    "true_class_id": true_class,
                    "true_class_name": class_names[true_class],
                    "predicted_class_id": predicted_class,
                    "predicted_class_name": class_names[predicted_class],
                    "count": count,
                    "is_confusion": true_class != predicted_class,
                }
            )

    return {
        "small_area_threshold": small_area_threshold,
        "prediction_rows": prediction_rows,
        "fp_rows": fp_rows,
        "fn_rows": fn_rows,
        "image_summary_rows": image_summary_rows,
        "method_summary_rows": method_summary_rows,
        "class_confusion_rows": class_confusion_rows,
        "confusion_matrix": confusion_matrix,
    }


def write_degradation_failure_summary() -> list[dict[str, Any]]:
    rows = read_csv(CSV_DIR / "robustness_results.csv")
    selected_conditions = {"gaussian_noise", "blur", "combined"}
    sorted_rows = sorted(rows, key=lambda row: (float(row["mAP50-95"]), float(row["recall"])))
    output: list[dict[str, Any]] = []
    for rank, row in enumerate(sorted_rows, start=1):
        output.append(
            {
                "rank": rank,
                "condition": row["condition"],
                "is_noise_or_blur_related": row["condition"] in selected_conditions,
                "method": row["method"],
                "method_id": row["method_id"],
                "precision": row["precision"],
                "recall": row["recall"],
                "mAP50": row["mAP50"],
                "mAP50-95": row["mAP50-95"],
            }
        )
    write_csv(
        CSV_DIR / "degradation_failure_summary.csv",
        output,
        [
            "rank",
            "condition",
            "is_noise_or_blur_related",
            "method",
            "method_id",
            "precision",
            "recall",
            "mAP50",
            "mAP50-95",
        ],
    )
    return output


def plot_confusion_matrix(matrix: list[list[int]], class_names: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    data = np.array(matrix, dtype=np.int64)
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(data, cmap="Blues")
    ax.set_title("Class Confusion Matrix")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    for y in range(data.shape[0]):
        for x in range(data.shape[1]):
            if data[y, x] > 0:
                ax.text(x, y, str(data[y, x]), ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "class_confusion_matrix.png", dpi=180)
    plt.close(fig)


def plot_confidence_histogram(prediction_rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grouped: dict[str, list[float]] = defaultdict(list)
    for row in prediction_rows:
        grouped[str(row["method"])].append(float(row["confidence"]))

    fig, ax = plt.subplots(figsize=(11, 6))
    for method, values in grouped.items():
        ax.hist(values, bins=20, range=(0.25, 1.0), alpha=0.35, label=method)
    ax.set_title("Detection Confidence Distribution")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Detection count")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "confidence_distribution_histogram.png", dpi=180)
    plt.close(fig)


def parse_float_box(row: dict[str, Any]) -> list[float]:
    return [float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]


def draw_error_panel(axis: Any, row: dict[str, Any], title: str, color: tuple[int, int, int]) -> None:
    import cv2

    image = cv2.imread(str(row["input_image"]), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {row['input_image']}")
    box = parse_float_box(row)
    x1, y1, x2, y2 = [int(round(value)) for value in box]
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
    label = row.get("predicted_class_name") or row.get("class_name") or ""
    if row.get("confidence") not in {"", None}:
        label = f"{label} {float(row['confidence']):.2f}"
    cv2.putText(image, label, (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
    axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axis.set_title(title, fontsize=9)
    axis.axis("off")


def plot_fp_fn_examples(fp_rows: list[dict[str, Any]], fn_rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fp_examples = sorted(fp_rows, key=lambda row: float(row["confidence"]))[:4]
    fn_examples = sorted(fn_rows, key=lambda row: float(row["area_norm"]))[:4]
    panels: list[tuple[dict[str, Any], str, tuple[int, int, int]]] = []
    panels.extend((row, f"FP: {row['method']}", (220, 38, 38)) for row in fp_examples)
    panels.extend((row, f"FN: {row['method']}", (245, 158, 11)) for row in fn_examples)
    if not panels:
        return

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for axis, item in zip(axes.ravel(), panels):
        draw_error_panel(axis, item[0], item[1], item[2])
    for axis in axes.ravel()[len(panels) :]:
        axis.axis("off")
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "fp_fn_example_grid.png", dpi=180)
    plt.close(fig)


def write_outputs(analysis: dict[str, Any], class_names: list[str]) -> None:
    prediction_fields = [
        "method",
        "dataset",
        "input_dataset",
        "image",
        "input_image",
        "prediction_id",
        "predicted_class_id",
        "predicted_class_name",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
        "match_status",
        "best_iou",
        "matched_gt_id",
        "matched_gt_class_id",
        "matched_gt_class_name",
        "matched_gt_area_norm",
        "is_low_confidence",
        "is_small_object_related",
    ]
    fn_fields = [
        "method",
        "dataset",
        "input_dataset",
        "image",
        "input_image",
        "gt_id",
        "class_id",
        "class_name",
        "x1",
        "y1",
        "x2",
        "y2",
        "area_norm",
        "is_small_object",
    ]

    write_csv(CSV_DIR / "error_analysis_predictions.csv", analysis["prediction_rows"], prediction_fields)
    write_csv(CSV_DIR / "false_positive_examples.csv", analysis["fp_rows"], prediction_fields)
    write_csv(CSV_DIR / "false_negative_examples.csv", analysis["fn_rows"], fn_fields)
    write_csv(
        CSV_DIR / "low_confidence_detections.csv",
        [row for row in analysis["prediction_rows"] if row["is_low_confidence"]],
        prediction_fields,
    )
    write_csv(
        CSV_DIR / "small_object_errors.csv",
        [row for row in analysis["fp_rows"] if row["is_small_object_related"]]
        + [row for row in analysis["fn_rows"] if row["is_small_object"]],
        sorted(set(prediction_fields + fn_fields)),
    )
    write_csv(
        CSV_DIR / "error_analysis_image_summary.csv",
        analysis["image_summary_rows"],
        [
            "method",
            "dataset",
            "image",
            "ground_truth_count",
            "prediction_count",
            "true_positive",
            "false_positive",
            "false_negative",
            "class_confusion",
            "low_confidence_count",
            "small_object_error_count",
            "mean_confidence",
            "min_confidence",
            "max_confidence",
        ],
    )
    write_csv(
        CSV_DIR / "error_analysis_summary.csv",
        analysis["method_summary_rows"],
        [
            "method",
            "dataset",
            "image_count",
            "ground_truth_count",
            "prediction_count",
            "true_positive",
            "false_positive",
            "false_negative",
            "precision_iou50",
            "recall_iou50",
            "mean_confidence",
            "low_confidence_count",
            "class_confusion_count",
            "small_object_error_count",
            "small_object_area_threshold",
        ],
    )
    write_csv(
        CSV_DIR / "class_confusion_pairs.csv",
        analysis["class_confusion_rows"],
        ["true_class_id", "true_class_name", "predicted_class_id", "predicted_class_name", "count", "is_confusion"],
    )
    degradation_rows = write_degradation_failure_summary()

    JSON_DIR.mkdir(parents=True, exist_ok=True)
    (JSON_DIR / "error_analysis_overview.json").write_text(
        json.dumps(
            {
                "class_names": class_names,
                "small_object_area_threshold": analysis["small_area_threshold"],
                "method_summary": analysis["method_summary_rows"],
                "top_degradation_failures": degradation_rows[:10],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    plot_confusion_matrix(analysis["confusion_matrix"], class_names)
    plot_confidence_histogram(analysis["prediction_rows"])
    plot_fp_fn_examples(analysis["fp_rows"], analysis["fn_rows"])


def assert_no_stage19_outputs() -> None:
    forbidden = [
        CSV_DIR / "runtime_analysis.csv",
        CSV_DIR / "pipeline_runtime_breakdown.csv",
        CSV_DIR / "runtime_breakdown.csv",
        FIGURES_DIR / "runtime_stacked_bar.png",
        FIGURES_DIR / "pipeline_runtime_stacked_bar.png",
        FIGURES_DIR / "runtime_analysis_stacked_bar.png",
    ]
    for path in forbidden:
        if path.exists():
            raise AssertionError(f"Stage 17 must not create Stage 19 output: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 17 detection error analysis.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="0")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--low-conf", type=float, default=0.6)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    class_names = parse_class_names(RAW_DATASET / "data.yaml")
    best_fixed = best_fixed_dataset()
    specs = method_specs(best_fixed)
    ground_truths = load_ground_truths(class_names)
    predictions = run_predictions(specs, class_names, imgsz=args.imgsz, conf=args.conf, device=args.device)
    analysis = analyze_errors(
        specs,
        ground_truths,
        predictions,
        class_names,
        iou_threshold=args.iou,
        low_confidence_threshold=args.low_conf,
    )
    write_outputs(analysis, class_names)
    assert_no_stage19_outputs()
    print(f"Stage 17 error analysis completed. best_fixed_dataset={best_fixed}")
    print(f"summary={CSV_DIR / 'error_analysis_summary.csv'}")
    print(f"fp={CSV_DIR / 'false_positive_examples.csv'}")
    print(f"fn={CSV_DIR / 'false_negative_examples.csv'}")
    print(f"figures={FIGURES_DIR / 'class_confusion_matrix.png'}, {FIGURES_DIR / 'fp_fn_example_grid.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
