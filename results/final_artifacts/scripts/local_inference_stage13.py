from __future__ import annotations

import argparse
import ast
import csv
import json
import math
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


def label_count(image_path: Path) -> int:
    label_path = image_path.parents[1] / "labels" / f"{image_path.stem}.txt"
    if not label_path.exists():
        raise FileNotFoundError(f"Missing label for {image_path.name}: {label_path}")
    return sum(1 for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip())


def select_sample_image(explicit_name: str | None) -> Path:
    image_dir = RAW_DATASET / "test" / "images"
    if explicit_name:
        selected = image_dir / explicit_name
        if not selected.exists():
            raise FileNotFoundError(f"Requested sample image was not found: {selected}")
        return selected
    candidates = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
    if not candidates:
        raise FileNotFoundError(f"No test images found in {image_dir}")
    return max(candidates, key=lambda path: (label_count(path), path.name))


def best_fixed_dataset() -> str:
    rows = read_csv(CSV_DIR / "experiment_results.csv")
    fixed_rows = [row for row in rows if row.get("dataset") in FIXED_DATASETS]
    if not fixed_rows:
        raise RuntimeError("No fixed preprocessing rows found in experiment_results.csv")
    return max(fixed_rows, key=lambda row: float(row["mAP50-95"]))["dataset"]


def lookup_branch(csv_path: Path, image_name: str, branch_key: str) -> str:
    for row in read_csv(csv_path):
        if row.get("split") == "test" and row.get("image") == image_name:
            return row[branch_key]
    raise KeyError(f"Could not find {image_name} in {csv_path}")


def yolo_to_xyxy(values: list[float], width: int, height: int) -> list[float]:
    x_center, y_center, box_width, box_height = values
    x1 = (x_center - box_width / 2.0) * width
    y1 = (y_center - box_height / 2.0) * height
    x2 = (x_center + box_width / 2.0) * width
    y2 = (y_center + box_height / 2.0) * height
    return [max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2)]


def load_ground_truth(image_path: Path, class_names: list[str]) -> tuple[list[dict[str, Any]], tuple[int, int]]:
    import cv2

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    height, width = image.shape[:2]
    label_path = RAW_DATASET / "test" / "labels" / f"{image_path.stem}.txt"
    boxes: list[dict[str, Any]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        class_id = int(parts[0])
        xyxy = yolo_to_xyxy([float(value) for value in parts[1:5]], width, height)
        boxes.append(
            {
                "class_id": class_id,
                "class_name": class_names[class_id],
                "confidence": None,
                "xyxy": xyxy,
            }
        )
    return boxes, (width, height)


def model_specs(sample_name: str, best_fixed: str) -> list[dict[str, Any]]:
    rule_branch = lookup_branch(CSV_DIR / "adaptive_preprocessing_selection.csv", sample_name, "selected_branch")
    learning_branch = lookup_branch(CSV_DIR / "learning_controller_predictions.csv", sample_name, "predicted_branch")
    return [
        {
            "method": "Raw YOLO",
            "dataset": "raw",
            "model_path": PROJECT_ROOT / "models" / "raw" / "best.pt",
            "input_image": DATA_ROOT / "raw" / "test" / "images" / sample_name,
            "selected_branch": "raw",
        },
        {
            "method": f"Best Fixed ({best_fixed})",
            "dataset": best_fixed,
            "model_path": PROJECT_ROOT / "models" / best_fixed / "best.pt",
            "input_image": DATA_ROOT / best_fixed / "test" / "images" / sample_name,
            "selected_branch": best_fixed,
        },
        {
            "method": "YOLO + Augmentation",
            "dataset": "augmentation",
            "model_path": PROJECT_ROOT / "models" / "augmentation" / "best.pt",
            "input_image": DATA_ROOT / "raw" / "test" / "images" / sample_name,
            "selected_branch": "raw",
        },
        {
            "method": "Rule-Based Adaptive",
            "dataset": "adaptive",
            "model_path": PROJECT_ROOT / "models" / "adaptive" / "best.pt",
            "input_image": DATA_ROOT / "adaptive" / "test" / "images" / sample_name,
            "selected_branch": rule_branch,
        },
        {
            "method": "Learning-Based Adaptive",
            "dataset": "adaptive_learning",
            "model_path": PROJECT_ROOT / "models" / "adaptive_learning" / "best.pt",
            "input_image": DATA_ROOT / "adaptive_learning" / "test" / "images" / sample_name,
            "selected_branch": learning_branch,
        },
    ]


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
                "class_id": class_id,
                "class_name": class_names[class_id] if 0 <= class_id < len(class_names) else "unknown",
                "confidence": confidence,
                "xyxy": [float(value) for value in xyxy],
            }
        )
    return output


def run_predictions(specs: list[dict[str, Any]], class_names: list[str], imgsz: int, conf: float, device: str) -> list[dict[str, Any]]:
    from ultralytics import YOLO

    outputs: list[dict[str, Any]] = []
    for spec in specs:
        model_path = Path(spec["model_path"])
        input_image = Path(spec["input_image"])
        if not model_path.exists():
            raise FileNotFoundError(f"Missing model weights: {model_path}")
        if not input_image.exists():
            raise FileNotFoundError(f"Missing inference image: {input_image}")

        model = YOLO(str(model_path))
        result = model.predict(source=str(input_image), imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
        boxes = prediction_boxes(result, class_names)
        speed = getattr(result, "speed", {}) or {}
        mean_confidence = (
            sum(float(box["confidence"]) for box in boxes if box["confidence"] is not None) / len(boxes)
            if boxes
            else 0.0
        )
        outputs.append(
            {
                **spec,
                "detections": len(boxes),
                "mean_confidence": mean_confidence,
                "speed": {
                    "preprocess_ms": float(speed.get("preprocess", 0.0)),
                    "inference_ms": float(speed.get("inference", 0.0)),
                    "postprocess_ms": float(speed.get("postprocess", 0.0)),
                },
                "predictions": boxes,
            }
        )
    return outputs


def draw_boxes(image_path: Path, boxes: list[dict[str, Any]], class_names: list[str], color: tuple[int, int, int]) -> Any:
    import cv2

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    for box in boxes:
        x1, y1, x2, y2 = [int(round(value)) for value in box["xyxy"]]
        label = box["class_name"]
        confidence = box.get("confidence")
        if confidence is not None:
            label = f"{label} {float(confidence):.2f}"
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, label, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def write_outputs(
    sample_image: Path,
    image_size: tuple[int, int],
    ground_truth: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    best_fixed: str,
    class_names: list[str],
) -> None:
    payload = {
        "sample_image": sample_image.name,
        "sample_image_path": str(sample_image),
        "image_width": image_size[0],
        "image_height": image_size[1],
        "best_fixed_dataset": best_fixed,
        "ground_truth": ground_truth,
        "methods": [
            {
                "method": item["method"],
                "dataset": item["dataset"],
                "model_path": str(item["model_path"]),
                "input_image": str(item["input_image"]),
                "selected_branch": item["selected_branch"],
                "detections": item["detections"],
                "mean_confidence": item["mean_confidence"],
                "speed": item["speed"],
                "predictions": item["predictions"],
            }
            for item in predictions
        ],
    }
    JSON_DIR.mkdir(parents=True, exist_ok=True)
    (JSON_DIR / "local_inference_predictions.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    summary_rows = [
        {
            "sample_image": sample_image.name,
            "method": "Ground Truth",
            "dataset": "raw",
            "selected_branch": "",
            "model_path": "",
            "input_image": str(sample_image),
            "detections": len(ground_truth),
            "mean_confidence": "",
            "preprocess_ms": "",
            "inference_ms": "",
            "postprocess_ms": "",
        }
    ]
    for item in predictions:
        summary_rows.append(
            {
                "sample_image": sample_image.name,
                "method": item["method"],
                "dataset": item["dataset"],
                "selected_branch": item["selected_branch"],
                "model_path": str(item["model_path"]),
                "input_image": str(item["input_image"]),
                "detections": item["detections"],
                "mean_confidence": item["mean_confidence"],
                "preprocess_ms": item["speed"]["preprocess_ms"],
                "inference_ms": item["speed"]["inference_ms"],
                "postprocess_ms": item["speed"]["postprocess_ms"],
            }
        )
    write_csv(
        CSV_DIR / "local_inference_summary.csv",
        summary_rows,
        [
            "sample_image",
            "method",
            "dataset",
            "selected_branch",
            "model_path",
            "input_image",
            "detections",
            "mean_confidence",
            "preprocess_ms",
            "inference_ms",
            "postprocess_ms",
        ],
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("Ground Truth", sample_image, ground_truth, (30, 144, 255))]
    panels.extend((item["method"], Path(item["input_image"]), item["predictions"], (34, 197, 94)) for item in predictions)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for axis, (title, image_path, boxes, color) in zip(axes.ravel(), panels):
        axis.imshow(draw_boxes(image_path, boxes, class_names, color))
        axis.set_title(f"{title}\n{len(boxes)} boxes", fontsize=10)
        axis.axis("off")
    for axis in axes.ravel()[len(panels) :]:
        axis.axis("off")
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "local_inference_comparison.png", dpi=180)
    plt.close(fig)


def assert_no_stage14_outputs() -> None:
    forbidden = [
        CSV_DIR / "robustness_results.csv",
        CSV_DIR / "degradation_metrics.csv",
        FIGURES_DIR / "robustness_map_by_degradation.png",
        FIGURES_DIR / "robustness_recall_by_degradation.png",
        FIGURES_DIR / "robustness_precision_by_degradation.png",
        FIGURES_DIR / "robustness_runtime_by_method.png",
    ]
    for path in forbidden:
        if path.exists():
            raise AssertionError(f"Stage 13 must not create Stage 14 output: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 13 local inference comparison.")
    parser.add_argument("--image", default=None, help="Optional test image filename. Defaults to the most annotated test image.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="0")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    class_names = parse_class_names(RAW_DATASET / "data.yaml")
    sample_image = select_sample_image(args.image)
    best_fixed = best_fixed_dataset()
    ground_truth, image_size = load_ground_truth(sample_image, class_names)
    specs = model_specs(sample_image.name, best_fixed)
    predictions = run_predictions(specs, class_names, imgsz=args.imgsz, conf=args.conf, device=args.device)
    write_outputs(sample_image, image_size, ground_truth, predictions, best_fixed, class_names)
    assert_no_stage14_outputs()
    print(f"Stage 13 local inference completed for {sample_image.name}")
    print(f"best_fixed_dataset={best_fixed}")
    print(f"json={JSON_DIR / 'local_inference_predictions.json'}")
    print(f"csv={CSV_DIR / 'local_inference_summary.csv'}")
    print(f"figure={FIGURES_DIR / 'local_inference_comparison.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
