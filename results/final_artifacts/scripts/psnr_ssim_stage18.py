from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
RAW_DATASET = DATA_ROOT / "raw"
RESULTS_DIR = PROJECT_ROOT / "results"
CSV_DIR = RESULTS_DIR / "csv"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PSNR_PLOT_CAP_DB = 60.0
METRIC_MAX_SIDE = 768

QUALITY_METHODS = [
    ("YOLO + CLAHE", "clahe"),
    ("YOLO + Denoise", "denoise"),
    ("YOLO + Sharpen", "sharpen"),
    ("YOLO + Gamma", "gamma"),
    ("YOLO + Rule-Based Adaptive", "adaptive"),
    ("YOLO + Learning-Based Adaptive", "adaptive_learning"),
]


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
    if not images:
        raise FileNotFoundError(f"No test images found in {image_dir}")
    return images


def load_image(path: Path) -> Any:
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def ensure_same_size(reference: Any, candidate: Any) -> Any:
    import cv2

    if reference.shape[:2] == candidate.shape[:2]:
        return candidate
    height, width = reference.shape[:2]
    return cv2.resize(candidate, (width, height), interpolation=cv2.INTER_AREA)


def resize_pair_for_metrics(reference: Any, candidate: Any) -> tuple[Any, Any]:
    import cv2

    height, width = reference.shape[:2]
    scale = min(METRIC_MAX_SIDE / max(width, height), 1.0)
    if scale >= 1.0:
        return reference, candidate
    target_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return (
        cv2.resize(reference, target_size, interpolation=cv2.INTER_AREA),
        cv2.resize(candidate, target_size, interpolation=cv2.INTER_AREA),
    )


def psnr(reference: Any, candidate: Any) -> float:
    import numpy as np

    diff = reference.astype(np.float64) - candidate.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return math.inf
    return 20.0 * math.log10(255.0 / math.sqrt(mse))


def ssim_grayscale(reference: Any, candidate: Any) -> float:
    import cv2
    import numpy as np

    gray_reference = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gray_candidate = cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY).astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu1 = cv2.GaussianBlur(gray_reference, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(gray_candidate, (11, 11), 1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.GaussianBlur(gray_reference * gray_reference, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(gray_candidate * gray_candidate, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(gray_reference * gray_candidate, (11, 11), 1.5) - mu1_mu2
    numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    score = numerator / denominator
    return float(np.clip(score.mean(), -1.0, 1.0))


def confidence_lookup() -> dict[tuple[str, str], dict[str, str]]:
    rows = read_csv(CSV_DIR / "error_analysis_image_summary.csv")
    return {(row["method"], row["image"]): row for row in rows}


def detection_metrics_lookup() -> dict[str, dict[str, str]]:
    rows = read_csv(CSV_DIR / "main_detection_results.csv")
    return {row["method"]: row for row in rows}


def branch_lookup() -> dict[tuple[str, str], str]:
    lookup: dict[tuple[str, str], str] = {}
    for row in read_csv(CSV_DIR / "adaptive_preprocessing_selection.csv"):
        if row.get("split") == "test":
            lookup[("adaptive", row["image"])] = row["selected_branch"]
    for row in read_csv(CSV_DIR / "learning_controller_predictions.csv"):
        if row.get("split") == "test":
            lookup[("adaptive_learning", row["image"])] = row["predicted_branch"]
    return lookup


def finite_mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return sum(finite) / len(finite) if finite else math.inf


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def std(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    avg = mean(values)
    return math.sqrt(sum((value - avg) ** 2 for value in values) / (len(values) - 1))


def pearson(x_values: list[float], y_values: list[float]) -> float:
    pairs = [(x, y) for x, y in zip(x_values, y_values) if math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 2:
        return 0.0
    xs, ys = zip(*pairs)
    mean_x = mean(list(xs))
    mean_y = mean(list(ys))
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in pairs)
    denom_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    denom_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    denominator = denom_x * denom_y
    return numerator / denominator if denominator else 0.0


def collect_quality_rows() -> list[dict[str, Any]]:
    confidence = confidence_lookup()
    detection_metrics = detection_metrics_lookup()
    branches = branch_lookup()
    rows: list[dict[str, Any]] = []
    for raw_image_path in test_images():
        raw_image = load_image(raw_image_path)
        for method, dataset in QUALITY_METHODS:
            processed_path = DATA_ROOT / dataset / "test" / "images" / raw_image_path.name
            processed_image = ensure_same_size(raw_image, load_image(processed_path))
            metric_raw, metric_processed = resize_pair_for_metrics(raw_image, processed_image)
            psnr_value = psnr(metric_raw, metric_processed)
            ssim_value = ssim_grayscale(metric_raw, metric_processed)
            confidence_row = confidence.get((method, raw_image_path.name), {})
            detection_row = detection_metrics.get(method, {})
            rows.append(
                {
                    "image": raw_image_path.name,
                    "method": method,
                    "dataset": dataset,
                    "selected_branch": branches.get((dataset, raw_image_path.name), dataset),
                    "psnr_db": psnr_value,
                    "psnr_db_capped_60": min(psnr_value, PSNR_PLOT_CAP_DB) if math.isfinite(psnr_value) else PSNR_PLOT_CAP_DB,
                    "psnr_is_infinite": not math.isfinite(psnr_value),
                    "ssim": ssim_value,
                    "mean_confidence": confidence_row.get("mean_confidence", ""),
                    "prediction_count": confidence_row.get("prediction_count", ""),
                    "false_positive": confidence_row.get("false_positive", ""),
                    "false_negative": confidence_row.get("false_negative", ""),
                    "mAP50": detection_row.get("mAP50", ""),
                    "mAP50-95": detection_row.get("mAP50-95", ""),
                }
            )
    return rows


def summarize_quality(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["method"])].append(row)

    summary: list[dict[str, Any]] = []
    for method, items in grouped.items():
        psnr_values = [float(row["psnr_db"]) for row in items if math.isfinite(float(row["psnr_db"]))]
        psnr_capped = [float(row["psnr_db_capped_60"]) for row in items]
        ssim_values = [float(row["ssim"]) for row in items]
        confidence_values = [
            float(row["mean_confidence"])
            for row in items
            if row["mean_confidence"] not in {"", None} and math.isfinite(float(row["mean_confidence"]))
        ]
        summary.append(
            {
                "method": method,
                "dataset": items[0]["dataset"],
                "image_count": len(items),
                "identity_image_count": sum(1 for row in items if str(row["psnr_is_infinite"]) == "True"),
                "mean_psnr_db_finite_only": finite_mean(psnr_values),
                "mean_psnr_db_capped_60": mean(psnr_capped),
                "std_psnr_db_capped_60": std(psnr_capped),
                "mean_ssim": mean(ssim_values),
                "std_ssim": std(ssim_values),
                "mean_confidence": mean(confidence_values),
                "ssim_confidence_correlation": pearson(ssim_values, confidence_values)
                if len(ssim_values) == len(confidence_values)
                else "",
                "mAP50": items[0]["mAP50"],
                "mAP50-95": items[0]["mAP50-95"],
            }
        )
    return summary


def setup_matplotlib() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def short_label(method: str) -> str:
    return (
        method.replace("YOLO + ", "")
        .replace("Rule-Based Adaptive", "Rule Adaptive")
        .replace("Learning-Based Adaptive", "Learn Adaptive")
    )


def plot_metric_bar(summary: list[dict[str, Any]], metric: str, std_metric: str, output_name: str, ylabel: str) -> None:
    plt = setup_matplotlib()
    labels = [short_label(row["method"]) for row in summary]
    values = [float(row[metric]) for row in summary]
    errors = [float(row[std_metric]) for row in summary]

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.bar(labels, values, yerr=errors, capsize=4, color="#2563eb")
    ax.set_title(ylabel + " by Preprocessing Method")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / output_name, dpi=180)
    plt.close(fig)


def plot_ssim_vs_confidence(rows: list[dict[str, Any]]) -> None:
    plt = setup_matplotlib()
    x_values: list[float] = []
    y_values: list[float] = []
    fig, ax = plt.subplots(figsize=(9, 6))
    for method, _dataset in QUALITY_METHODS:
        items = [row for row in rows if row["method"] == method and row["mean_confidence"] not in {"", None}]
        xs = [float(row["ssim"]) for row in items]
        ys = [float(row["mean_confidence"]) for row in items]
        x_values.extend(xs)
        y_values.extend(ys)
        ax.scatter(xs, ys, s=34, alpha=0.75, label=short_label(method))
    correlation = pearson(x_values, y_values)
    ax.set_title(f"SSIM vs Detection Confidence (r={correlation:.3f})")
    ax.set_xlabel("SSIM against raw image")
    ax.set_ylabel("Mean detection confidence")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "ssim_vs_confidence_scatter.png", dpi=180)
    plt.close(fig)


def plot_quality_vs_map(summary: list[dict[str, Any]]) -> None:
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.3))
    map_values = [float(row["mAP50-95"]) for row in summary]
    ssim_values = [float(row["mean_ssim"]) for row in summary]
    psnr_values = [float(row["mean_psnr_db_capped_60"]) for row in summary]
    labels = [short_label(row["method"]) for row in summary]

    axes[0].scatter(ssim_values, map_values, color="#0891b2", s=48)
    axes[0].set_xlabel("Mean SSIM")
    axes[0].set_ylabel("mAP50-95")
    axes[0].set_title("SSIM vs Detection mAP")
    axes[0].grid(alpha=0.25)

    axes[1].scatter(psnr_values, map_values, color="#16a34a", s=48)
    axes[1].set_xlabel("Mean PSNR, capped at 60 dB")
    axes[1].set_ylabel("mAP50-95")
    axes[1].set_title("PSNR vs Detection mAP")
    axes[1].grid(alpha=0.25)

    for axis, xs in zip(axes, [ssim_values, psnr_values]):
        for x, y, label in zip(xs, map_values, labels):
            axis.annotate(label, (x, y), fontsize=7, xytext=(4, 4), textcoords="offset points")
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "psnr_ssim_vs_map50_95.png", dpi=180)
    plt.close(fig)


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
            raise AssertionError(f"Stage 18 must not create Stage 19 output: {path}")


def main() -> int:
    rows = collect_quality_rows()
    summary = summarize_quality(rows)
    row_fields = [
        "image",
        "method",
        "dataset",
        "selected_branch",
        "psnr_db",
        "psnr_db_capped_60",
        "psnr_is_infinite",
        "ssim",
        "mean_confidence",
        "prediction_count",
        "false_positive",
        "false_negative",
        "mAP50",
        "mAP50-95",
    ]
    summary_fields = [
        "method",
        "dataset",
        "image_count",
        "identity_image_count",
        "mean_psnr_db_finite_only",
        "mean_psnr_db_capped_60",
        "std_psnr_db_capped_60",
        "mean_ssim",
        "std_ssim",
        "mean_confidence",
        "ssim_confidence_correlation",
        "mAP50",
        "mAP50-95",
    ]
    write_csv(CSV_DIR / "psnr_ssim_metrics.csv", rows, row_fields)
    write_csv(CSV_DIR / "psnr_ssim_summary.csv", summary, summary_fields)
    write_csv(TABLES_DIR / "psnr_ssim_summary.csv", summary, summary_fields)
    plot_metric_bar(summary, "mean_psnr_db_capped_60", "std_psnr_db_capped_60", "psnr_by_preprocessing_method.png", "PSNR (dB, capped at 60)")
    plot_metric_bar(summary, "mean_ssim", "std_ssim", "ssim_by_preprocessing_method.png", "SSIM")
    plot_ssim_vs_confidence(rows)
    plot_quality_vs_map(summary)
    assert_no_stage19_outputs()
    print(f"Stage 18 PSNR/SSIM analysis completed: {CSV_DIR / 'psnr_ssim_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
