from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
CSV_DIR = RESULTS_DIR / "csv"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
SAMPLES_DIR = RESULTS_DIR / "samples"
JSON_DIR = RESULTS_DIR / "json"
REPORT_DIR = RESULTS_DIR / "report_ready"
REPORT_TABLES_DIR = REPORT_DIR / "tables"
REPORT_FIGURES_DIR = REPORT_DIR / "figures"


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


def project_relative(path: Path) -> str:
    return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")


def copy_csv_table(source: Path, root_name: str) -> tuple[Path, Path]:
    rows = read_csv(source)
    if not rows:
        raise ValueError(f"Table has no rows: {source}")
    fieldnames = list(rows[0])
    root_target = TABLES_DIR / f"report_{root_name}.csv"
    report_target = REPORT_TABLES_DIR / f"{root_name}.csv"
    write_csv(root_target, rows, fieldnames)
    write_csv(report_target, rows, fieldnames)
    return root_target, report_target


def experimental_setup_rows() -> list[dict[str, Any]]:
    return [
        {"section": "dataset", "parameter": "total_images", "value": "320", "source": "results/tables/dataset_statistics.csv"},
        {"section": "dataset", "parameter": "train_images", "value": "240", "source": "data/raw/train/images"},
        {"section": "dataset", "parameter": "valid_images", "value": "48", "source": "data/raw/valid/images"},
        {"section": "dataset", "parameter": "test_images", "value": "32", "source": "data/raw/test/images"},
        {"section": "dataset", "parameter": "classes", "value": "10", "source": "data/raw/data.yaml"},
        {"section": "training", "parameter": "detector", "value": "YOLOv8n", "source": "scripts/train.py"},
        {"section": "training", "parameter": "image_size", "value": "640", "source": "scripts/train.py"},
        {"section": "training", "parameter": "batch_size", "value": "16", "source": "scripts/train.py"},
        {"section": "training", "parameter": "epochs", "value": "50", "source": "scripts/train.py"},
        {"section": "training", "parameter": "seed", "value": "42", "source": "scripts/train.py"},
        {"section": "inference", "parameter": "confidence_threshold", "value": "0.25", "source": "scripts/*stage*.py"},
        {"section": "error_analysis", "parameter": "iou_threshold", "value": "0.50", "source": "scripts/error_analysis_stage17.py"},
        {
            "section": "methods",
            "parameter": "compared_methods",
            "value": "raw, clahe, denoise, sharpen, gamma, augmentation, rule adaptive, learning adaptive",
            "source": "results/csv/main_detection_results.csv",
        },
        {
            "section": "robustness",
            "parameter": "conditions",
            "value": "clean, gaussian_noise, blur, low_contrast, low_light, color_shift, combined",
            "source": "results/csv/robustness_results.csv",
        },
    ]


def write_experimental_setup() -> tuple[Path, Path]:
    rows = experimental_setup_rows()
    fieldnames = ["section", "parameter", "value", "source"]
    root_target = TABLES_DIR / "report_table_2_experimental_setup.csv"
    report_target = REPORT_TABLES_DIR / "table_2_experimental_setup.csv"
    write_csv(root_target, rows, fieldnames)
    write_csv(report_target, rows, fieldnames)
    return root_target, report_target


def write_robustness_summary() -> tuple[Path, Path]:
    rows = read_csv(CSV_DIR / "robustness_results.csv")
    fieldnames = [
        "condition",
        "method",
        "precision",
        "recall",
        "mAP50",
        "mAP50-95",
        "total_pipeline_time_ms",
    ]
    filtered = [{key: row[key] for key in fieldnames} for row in rows]
    root_target = TABLES_DIR / "report_table_4_robustness_test_results.csv"
    report_target = REPORT_TABLES_DIR / "table_4_robustness_test_results.csv"
    write_csv(root_target, filtered, fieldnames)
    write_csv(report_target, filtered, fieldnames)
    return root_target, report_target


def write_runtime_table() -> tuple[Path, Path]:
    rows = read_csv(CSV_DIR / "runtime_analysis.csv")
    fieldnames = [
        "method",
        "mean_controller_time_ms",
        "mean_preprocessing_time_ms",
        "mean_detection_time_ms",
        "mean_total_pipeline_time_ms",
        "fps_from_pipeline_components",
        "realtime_30fps",
    ]
    filtered = [{key: row[key] for key in fieldnames} for row in rows]
    root_target = TABLES_DIR / "report_table_5_runtime_comparison.csv"
    report_target = REPORT_TABLES_DIR / "table_5_runtime_comparison.csv"
    write_csv(root_target, filtered, fieldnames)
    write_csv(report_target, filtered, fieldnames)
    return root_target, report_target


def generate_pipeline_figure() -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5)
    ax.axis("off")
    nodes = [
        ("Raw image", 0.4, 2.0, 1.6),
        ("Condition features", 2.5, 2.0, 1.9),
        ("Controller\nrule or learning", 4.9, 2.0, 2.0),
        ("Selected\npreprocessing", 7.4, 2.0, 1.9),
        ("YOLOv8n\ndetector", 9.8, 2.0, 1.7),
        ("Detections\nand metrics", 11.8, 2.0, 1.6),
    ]
    colors = ["#dbeafe", "#dcfce7", "#fef3c7", "#e0f2fe", "#ede9fe", "#fee2e2"]
    for index, (label, x, y, width) in enumerate(nodes):
        patch = FancyBboxPatch(
            (x, y),
            width,
            1.0,
            boxstyle="round,pad=0.08,rounding_size=0.05",
            linewidth=1.2,
            edgecolor="#334155",
            facecolor=colors[index],
        )
        ax.add_patch(patch)
        ax.text(x + width / 2, y + 0.5, label, ha="center", va="center", fontsize=10)
    for index in range(len(nodes) - 1):
        _, x1, y1, w1 = nodes[index]
        _, x2, y2, _w2 = nodes[index + 1]
        arrow = FancyArrowPatch(
            (x1 + w1 + 0.08, y1 + 0.5),
            (x2 - 0.08, y2 + 0.5),
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.4,
            color="#475569",
        )
        ax.add_patch(arrow)
    ax.text(
        6.5,
        0.7,
        "Fixed branches: CLAHE, denoise, sharpen, gamma. Adaptive branches choose one branch per image.",
        ha="center",
        va="center",
        fontsize=9,
        color="#475569",
    )
    ax.set_title("Proposed Adaptive Preprocessing YOLO Pipeline", fontsize=14)
    fig.tight_layout()
    output = FIGURES_DIR / "proposed_pipeline.png"
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def copy_figure(source: Path, root_name: str) -> tuple[Path, Path]:
    if not source.exists():
        raise FileNotFoundError(f"Missing figure: {source}")
    REPORT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    root_target = FIGURES_DIR / f"report_{root_name}.png"
    report_target = REPORT_FIGURES_DIR / f"{root_name}.png"
    shutil.copy2(source, root_target)
    shutil.copy2(source, report_target)
    return root_target, report_target


def write_index_png(figure_rows: list[dict[str, Any]]) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = FIGURES_DIR / "report_ready_figure_index.png"
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.axis("off")
    lines = [f"{row['figure']}: {row['caption']}" for row in figure_rows]
    ax.text(0.02, 0.98, "\n".join(lines), ha="left", va="top", fontsize=10, family="monospace")
    ax.set_title("Report-Ready Figure Index", fontsize=13)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def build_report_ready_outputs() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    REPORT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    JSON_DIR.mkdir(parents=True, exist_ok=True)

    table_specs = [
        ("Table 1", "Dataset statistics", *copy_csv_table(TABLES_DIR / "dataset_statistics.csv", "table_1_dataset_statistics")),
        ("Table 2", "Experimental setup", *write_experimental_setup()),
        ("Table 3", "Main detection results", *copy_csv_table(CSV_DIR / "main_detection_results.csv", "table_3_main_detection_results")),
        ("Table 4", "Robustness test results", *write_robustness_summary()),
        ("Table 5", "Runtime comparison", *write_runtime_table()),
    ]
    table_rows = [
        {
            "table": table_id,
            "caption": caption,
            "root_path": project_relative(root_path),
            "report_ready_path": project_relative(report_path),
        }
        for table_id, caption, root_path, report_path in table_specs
    ]

    pipeline_figure = generate_pipeline_figure()
    figure_specs = [
        ("Fig. 1", "Proposed pipeline", *copy_figure(pipeline_figure, "fig_1_proposed_pipeline")),
        ("Fig. 2", "Dataset samples", *copy_figure(SAMPLES_DIR / "annotated_sample_grid.png", "fig_2_dataset_samples")),
        (
            "Fig. 3",
            "Preprocessing comparison",
            *copy_figure(FIGURES_DIR / "preprocessing_comparison_grid.png", "fig_3_preprocessing_comparison"),
        ),
        ("Fig. 4", "Class distribution", *copy_figure(FIGURES_DIR / "class_distribution.png", "fig_4_class_distribution")),
        ("Fig. 5", "mAP comparison", *copy_figure(FIGURES_DIR / "quantitative_map50_comparison.png", "fig_5_map_comparison")),
        (
            "Fig. 6",
            "Robustness under degradation",
            *copy_figure(FIGURES_DIR / "degradation_robustness_map50_95.png", "fig_6_robustness_under_degradation"),
        ),
        (
            "Fig. 7",
            "Qualitative detection results",
            *copy_figure(FIGURES_DIR / "qualitative_detection_comparison_grid.png", "fig_7_qualitative_detection_results"),
        ),
        ("Fig. 8", "Error analysis examples", *copy_figure(FIGURES_DIR / "fp_fn_example_grid.png", "fig_8_error_analysis_examples")),
    ]
    figure_rows = [
        {
            "figure": figure_id,
            "caption": caption,
            "root_path": project_relative(root_path),
            "report_ready_path": project_relative(report_path),
        }
        for figure_id, caption, root_path, report_path in figure_specs
    ]

    write_csv(TABLES_DIR / "report_ready_table_index.csv", table_rows, ["table", "caption", "root_path", "report_ready_path"])
    write_csv(REPORT_TABLES_DIR / "table_index.csv", table_rows, ["table", "caption", "root_path", "report_ready_path"])
    write_csv(TABLES_DIR / "report_ready_figure_index.csv", figure_rows, ["figure", "caption", "root_path", "report_ready_path"])
    write_csv(REPORT_TABLES_DIR / "figure_index.csv", figure_rows, ["figure", "caption", "root_path", "report_ready_path"])
    index_png = write_index_png(figure_rows)
    shutil.copy2(index_png, REPORT_FIGURES_DIR / "figure_index.png")

    payload = {
        "tables": table_rows,
        "figures": figure_rows,
        "report_ready_dir": project_relative(REPORT_DIR),
    }
    (JSON_DIR / "report_ready_outputs.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (REPORT_DIR / "report_ready_outputs.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return table_rows, figure_rows


def main() -> int:
    table_rows, figure_rows = build_report_ready_outputs()
    print(f"Stage 21 report-ready outputs completed: {REPORT_DIR}")
    print(f"tables={len(table_rows)}")
    print(f"figures={len(figure_rows)}")
    print(f"json={JSON_DIR / 'report_ready_outputs.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
