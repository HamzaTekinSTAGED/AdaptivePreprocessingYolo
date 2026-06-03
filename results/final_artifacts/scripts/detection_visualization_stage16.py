from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from local_inference_stage13 import (
    CSV_DIR,
    FIGURES_DIR,
    JSON_DIR,
    RAW_DATASET,
    best_fixed_dataset,
    draw_boxes,
    load_ground_truth,
    model_specs,
    parse_class_names,
    run_predictions,
    select_sample_image,
    write_csv,
)


def stage16_specs(sample_name: str, best_fixed: str) -> list[dict[str, Any]]:
    return [
        spec
        for spec in model_specs(sample_name, best_fixed)
        if spec["dataset"] in {"raw", best_fixed, "adaptive", "adaptive_learning"}
    ]


def write_stage16_outputs(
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
    (JSON_DIR / "detection_visualization_predictions.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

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
        CSV_DIR / "detection_visualization_summary.csv",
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

    fig, axes = plt.subplots(1, 5, figsize=(22, 4.8))
    for axis, (title, image_path, boxes, color) in zip(axes, panels):
        axis.imshow(draw_boxes(image_path, boxes, class_names, color))
        axis.set_title(f"{title}\n{len(boxes)} boxes", fontsize=10)
        axis.axis("off")
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "qualitative_detection_comparison_grid.png", dpi=180)
    plt.close(fig)


def assert_no_stage17_outputs() -> None:
    forbidden = [
        CSV_DIR / "error_analysis.csv",
        CSV_DIR / "false_positive_examples.csv",
        CSV_DIR / "false_negative_examples.csv",
        FIGURES_DIR / "error_analysis_examples.png",
        FIGURES_DIR / "fp_fn_example_grid.png",
        FIGURES_DIR / "confidence_distribution_histogram.png",
        FIGURES_DIR / "class_confusion_matrix.png",
    ]
    for path in forbidden:
        if path.exists():
            raise AssertionError(f"Stage 16 must not create Stage 17 output: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create Stage 16 qualitative detection comparison grid.")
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
    specs = stage16_specs(sample_image.name, best_fixed)
    predictions = run_predictions(specs, class_names, imgsz=args.imgsz, conf=args.conf, device=args.device)
    write_stage16_outputs(sample_image, image_size, ground_truth, predictions, best_fixed, class_names)
    assert_no_stage17_outputs()
    print(f"Stage 16 detection visualization completed for {sample_image.name}")
    print(f"best_fixed_dataset={best_fixed}")
    print(f"json={JSON_DIR / 'detection_visualization_predictions.json'}")
    print(f"csv={CSV_DIR / 'detection_visualization_summary.csv'}")
    print(f"figure={FIGURES_DIR / 'qualitative_detection_comparison_grid.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
