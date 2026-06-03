from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = PROJECT_ROOT / "results" / "csv"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

METHOD_ORDER = [
    "Raw YOLO",
    "YOLO + CLAHE",
    "YOLO + Denoise",
    "YOLO + Sharpen",
    "YOLO + Gamma",
    "YOLO + Augmentation",
    "YOLO + Rule-Based Adaptive",
    "YOLO + Learning-Based Adaptive",
]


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


def to_float(value: str) -> float:
    return float(value) if value not in {"", None} else 0.0


def robustness_averages() -> dict[str, dict[str, float]]:
    rows = read_csv(CSV_DIR / "robustness_results.csv")
    buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        method = row["method"]
        if method.startswith("Best Fixed"):
            method = "YOLO + Denoise"
        buckets[method].append(row)

    averages: dict[str, dict[str, float]] = {}
    for method, items in buckets.items():
        averages[method] = {
            "robustness_mean_mAP50": sum(to_float(row["mAP50"]) for row in items) / len(items),
            "robustness_mean_mAP50-95": sum(to_float(row["mAP50-95"]) for row in items) / len(items),
            "robustness_mean_recall": sum(to_float(row["recall"]) for row in items) / len(items),
            "robustness_mean_total_pipeline_time_ms": (
                sum(to_float(row["total_pipeline_time_ms"]) for row in items) / len(items)
            ),
        }
    return averages


def build_main_table() -> list[dict[str, Any]]:
    experiment_rows = {row["method"]: row for row in read_csv(CSV_DIR / "experiment_results.csv")}
    robustness = robustness_averages()
    table_rows: list[dict[str, Any]] = []
    for method in METHOD_ORDER:
        if method not in experiment_rows:
            raise KeyError(f"Missing method in experiment_results.csv: {method}")
        row = experiment_rows[method]
        robustness_row = robustness.get(method, {})
        table_rows.append(
            {
                "method": method,
                "dataset": row["dataset"],
                "precision": row["precision"],
                "recall": row["recall"],
                "mAP50": row["mAP50"],
                "mAP50-95": row["mAP50-95"],
                "inference_time_ms": row["inference_time_ms"],
                "robustness_mean_mAP50": robustness_row.get("robustness_mean_mAP50", ""),
                "robustness_mean_mAP50-95": robustness_row.get("robustness_mean_mAP50-95", ""),
                "robustness_mean_recall": robustness_row.get("robustness_mean_recall", ""),
                "robustness_mean_total_pipeline_time_ms": robustness_row.get(
                    "robustness_mean_total_pipeline_time_ms", ""
                ),
                "run_dir": row["run_dir"],
                "best_pt": row["best_pt"],
            }
        )
    fieldnames = list(table_rows[0])
    write_csv(CSV_DIR / "main_detection_results.csv", table_rows, fieldnames)
    write_csv(TABLES_DIR / "main_detection_results.csv", table_rows, fieldnames)
    return table_rows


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


def plot_bar(rows: list[dict[str, Any]], metric: str, output_name: str, ylabel: str) -> None:
    plt = setup_matplotlib()
    labels = [short_label(row["method"]) for row in rows]
    values = [to_float(str(row[metric])) for row in rows]
    colors = ["#2563eb", "#0891b2", "#16a34a", "#dc2626", "#ca8a04", "#7c3aed", "#0f766e", "#9333ea"]

    fig, ax = plt.subplots(figsize=(12, 5.8))
    ax.bar(labels, values, color=colors)
    ax.set_title(f"{ylabel} Comparison")
    ax.set_ylabel(ylabel)
    ax.set_ylim(max(0.0, min(values) - 0.02), min(1.0, max(values) + 0.01))
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / output_name, dpi=180)
    plt.close(fig)


def plot_runtime(rows: list[dict[str, Any]]) -> None:
    plt = setup_matplotlib()
    labels = [short_label(row["method"]) for row in rows]
    values = [to_float(str(row["inference_time_ms"])) for row in rows]

    fig, ax = plt.subplots(figsize=(12, 5.8))
    ax.bar(labels, values, color="#64748b")
    ax.set_title("Inference Runtime Comparison")
    ax.set_ylabel("Inference time (ms/image)")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "runtime_comparison_bar.png", dpi=180)
    plt.close(fig)


def plot_degradation_robustness() -> None:
    plt = setup_matplotlib()
    rows = read_csv(CSV_DIR / "robustness_results.csv")
    conditions = ["clean", "gaussian_noise", "blur", "low_contrast", "low_light", "color_shift", "combined"]
    method_order = ["Raw YOLO", "Best Fixed (denoise)", "YOLO + Augmentation", "Rule-Based Adaptive", "Learning-Based Adaptive"]

    fig, ax = plt.subplots(figsize=(12, 6))
    for method in method_order:
        values = [
            to_float(next(row for row in rows if row["condition"] == condition and row["method"] == method)["mAP50-95"])
            for condition in conditions
        ]
        ax.plot(conditions, values, marker="o", linewidth=2, label=method)
    ax.set_title("Degradation Robustness (mAP50-95)")
    ax.set_xlabel("Degradation condition")
    ax.set_ylabel("mAP50-95")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "degradation_robustness_map50_95.png", dpi=180)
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
            raise AssertionError(f"Stages 15/16 must not create Stage 17 output: {path}")


def main() -> int:
    rows = build_main_table()
    plot_bar(rows, "mAP50", "quantitative_map50_comparison.png", "mAP50")
    plot_bar(rows, "recall", "quantitative_recall_comparison.png", "Recall")
    plot_degradation_robustness()
    plot_runtime(rows)
    assert_no_stage17_outputs()
    print(f"Stage 15 quantitative evaluation completed: {CSV_DIR / 'main_detection_results.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
