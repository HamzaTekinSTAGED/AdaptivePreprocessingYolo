from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
CSV_DIR = RESULTS_DIR / "csv"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
JSON_DIR = RESULTS_DIR / "json"
SAMPLES_DIR = RESULTS_DIR / "samples"
MODELS_DIR = PROJECT_ROOT / "models"
FINAL_DIR = RESULTS_DIR / "final_artifacts"

MODEL_IDS = (
    "raw",
    "clahe",
    "denoise",
    "sharpen",
    "gamma",
    "augmentation",
    "adaptive",
    "adaptive_learning",
)

REQUIRED_ARTIFACTS = (
    CSV_DIR / "experiment_results.csv",
    CSV_DIR / "image_condition_features.csv",
    CSV_DIR / "adaptive_preprocessing_selection.csv",
    CSV_DIR / "learning_controller_predictions.csv",
    CSV_DIR / "main_detection_results.csv",
    CSV_DIR / "runtime_analysis.csv",
    JSON_DIR / "local_inference_predictions.json",
    FIGURES_DIR / "qualitative_detection_comparison_grid.png",
    FIGURES_DIR / "runtime_stacked_bar.png",
    SAMPLES_DIR / "annotated_sample_grid.png",
)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def project_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def copy_artifact(source: Path, category: str, destination_relative: Path, notes: str = "") -> dict[str, Any]:
    if not source.exists():
        raise FileNotFoundError(f"Missing artifact: {source}")
    destination = FINAL_DIR / destination_relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return {
        "category": category,
        "source_path": project_relative(source),
        "saved_path": project_relative(destination),
        "file_name": source.name,
        "size_bytes": source.stat().st_size,
        "sha256": sha256_file(source),
        "notes": notes,
    }


def collect_result_files() -> list[tuple[Path, str, Path, str]]:
    files: list[tuple[Path, str, Path, str]] = []
    for path in sorted(CSV_DIR.glob("*.csv")):
        files.append((path, "csv", Path("csv") / path.name, "results/csv artifact"))
    for path in sorted(TABLES_DIR.glob("*.csv")):
        files.append((path, "table", Path("tables") / path.name, "results/tables artifact"))
    for path in sorted(FIGURES_DIR.glob("*.png")):
        files.append((path, "figure", Path("figures") / path.name, "results/figures artifact"))
    for path in sorted(JSON_DIR.glob("*.json")):
        files.append((path, "json", Path("json") / path.name, "results/json artifact"))
    for path in sorted(SAMPLES_DIR.glob("*")):
        if path.is_file():
            files.append((path, "sample", Path("samples") / path.name, "results/samples artifact"))
    return files


def collect_weight_files() -> list[tuple[Path, str, Path, str]]:
    files: list[tuple[Path, str, Path, str]] = []
    for model_id in MODEL_IDS:
        for weight_name in ("best.pt", "last.pt"):
            path = MODELS_DIR / model_id / weight_name
            files.append(
                (
                    path,
                    "trained_weight",
                    Path("trained_weights") / model_id / weight_name,
                    f"{model_id} {weight_name}",
                )
            )
    files.append(
        (
            MODELS_DIR / "adaptive_learning_controller.json",
            "controller_model",
            Path("trained_weights") / "adaptive_learning_controller.json",
            "learning-based adaptive controller",
        )
    )
    return files


def collect_report_ready_files() -> list[tuple[Path, str, Path, str]]:
    report_ready_root = RESULTS_DIR / "report_ready"
    if not report_ready_root.exists():
        return []
    files: list[tuple[Path, str, Path, str]] = []
    for path in sorted(item for item in report_ready_root.rglob("*") if item.is_file()):
        relative = path.relative_to(report_ready_root)
        files.append((path, "report_ready", Path("report_ready") / relative, "stage 21 report-ready artifact"))
    return files


def collect_reproducibility_files() -> list[tuple[Path, str, Path, str]]:
    files: list[tuple[Path, str, Path, str]] = [
        (
            PROJECT_ROOT / "README.md",
            "documentation",
            Path("README.md"),
            "project README",
        ),
        (
            PROJECT_ROOT / "notebooks" / "final_notebook.ipynb",
            "notebook",
            Path("notebooks") / "final_notebook.ipynb",
            "final notebook with stage cells",
        ),
        (
            PROJECT_ROOT / "plan" / "INITIAL.md",
            "plan",
            Path("plan") / "INITIAL.md",
            "project stage plan",
        ),
    ]
    for path in sorted((PROJECT_ROOT / "scripts").glob("*.py")):
        files.append((path, "script", Path("scripts") / path.name, "project script"))
    for path in sorted((PROJECT_ROOT / "scripts").glob("*.ps1")):
        files.append((path, "script", Path("scripts") / path.name, "project script"))
    return files


def validate_required_artifacts() -> None:
    missing = [path for path in REQUIRED_ARTIFACTS if not path.exists()]
    for model_id in MODEL_IDS:
        for weight_name in ("best.pt", "last.pt"):
            path = MODELS_DIR / model_id / weight_name
            if not path.exists():
                missing.append(path)
    if not (MODELS_DIR / "adaptive_learning_controller.json").exists():
        missing.append(MODELS_DIR / "adaptive_learning_controller.json")
    if missing:
        rendered = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing required Stage 20 artifacts:\n{rendered}")


def summarize_manifest(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["category"])].append(row)
    summary_rows: list[dict[str, Any]] = []
    for category in sorted(grouped):
        items = grouped[category]
        summary_rows.append(
            {
                "category": category,
                "artifact_count": len(items),
                "total_size_bytes": sum(int(row["size_bytes"]) for row in items),
            }
        )
    summary_rows.append(
        {
            "category": "all",
            "artifact_count": len(rows),
            "total_size_bytes": sum(int(row["size_bytes"]) for row in rows),
        }
    )
    return summary_rows


def write_manifests(rows: list[dict[str, Any]], summary_rows: list[dict[str, Any]]) -> None:
    manifest_fields = ["category", "source_path", "saved_path", "file_name", "size_bytes", "sha256", "notes"]
    summary_fields = ["category", "artifact_count", "total_size_bytes"]
    write_csv(CSV_DIR / "stage20_saved_results_manifest.csv", rows, manifest_fields)
    write_csv(TABLES_DIR / "stage20_saved_results_manifest.csv", rows, manifest_fields)
    write_csv(CSV_DIR / "stage20_saved_results_summary.csv", summary_rows, summary_fields)
    write_csv(TABLES_DIR / "stage20_saved_results_summary.csv", summary_rows, summary_fields)

    JSON_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"artifacts": rows, "summary": summary_rows}
    (JSON_DIR / "stage20_saved_results_manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(FINAL_DIR / "manifest.csv", rows, manifest_fields)
    (FINAL_DIR / "manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def assert_no_stage21_outputs() -> None:
    forbidden = [
        TABLES_DIR / "experimental_setup.csv",
        TABLES_DIR / "robustness_test_results.csv",
        FIGURES_DIR / "proposed_pipeline.png",
        FIGURES_DIR / "report_ready_figure_index.png",
        JSON_DIR / "report_ready_outputs.json",
    ]
    for path in forbidden:
        if path.exists():
            raise AssertionError(f"Stage 20 must not create Stage 21 output: {path}")


def main() -> int:
    validate_required_artifacts()
    artifact_specs = (
        collect_result_files()
        + collect_report_ready_files()
        + collect_weight_files()
        + collect_reproducibility_files()
    )
    rows: list[dict[str, Any]] = []
    for source, category, destination, notes in artifact_specs:
        rows.append(copy_artifact(source, category, destination, notes))
    summary_rows = summarize_manifest(rows)
    write_manifests(rows, summary_rows)
    total_size = sum(int(row["size_bytes"]) for row in rows)
    print(f"Stage 20 saved {len(rows)} artifacts to {FINAL_DIR}")
    print(f"total_size_bytes={total_size}")
    print(f"manifest={CSV_DIR / 'stage20_saved_results_manifest.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
