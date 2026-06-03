# Adaptive Preprocessing YOLO
These project is created for Digital Image Processing Project and to make a baseline model for The TEKNOFEST Unmanned Aerial Vehicle (UAV) competition. 
you can download raw dataset from here : https://universe.roboflow.com/hamzas-workspace-6ugte/dataset-rectangle-square-final-mpz3b
then use the pyhton files under scripts folder to create other datasets.

This project evaluates whether fixed and adaptive image preprocessing improves
YOLOv8 object detection under visual degradations such as blur, noise, low
contrast, low light, and color shift.

The final workflow is fully local. Roboflow is not required for inference or
evaluation after the dataset is available under `data/`.

## Project Status

The pipeline currently contains 21 completed stages:

1. Dataset download or local dataset placement
2. Dataset split and inspection
3. Visual sample check
4. Image condition analysis
5. Preprocessing functions
6. Preprocessing visualization
7. Preprocessed dataset copies
8. Raw YOLO baseline training
9. Fixed preprocessing training
10. Strong augmentation baseline
11. Rule-based adaptive preprocessing
12. Learning-based adaptive preprocessing
13. Local inference pipeline test
14. Robustness testing
15. Quantitative evaluation
16. Detection visualization
17. Error analysis
18. PSNR / SSIM analysis
19. Runtime analysis
20. Save all results
21. Report-ready outputs

## Repository Layout

```text
data/
  raw/
  clahe/
  denoise/
  sharpen/
  gamma/
  adaptive/
  adaptive_learning/
models/
  raw/
  clahe/
  denoise/
  sharpen/
  gamma/
  augmentation/
  adaptive/
  adaptive_learning/
notebooks/
  final_notebook.ipynb
plan/
  INITIAL.md
results/
  csv/
  figures/
  json/
  samples/
  tables/
  report_ready/
scripts/
  *.py
  *.ps1
```

## Environment Setup

Run all commands from the repository root.

```powershell
py -3.11 -m venv venv
.\venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install ultralytics roboflow opencv-python scikit-image pandas matplotlib seaborn numpy
```

CUDA is expected for the training stages. The default device is `0`.

## Dataset

The expected YOLO directory structure is:

```text
data/raw/
  train/images
  train/labels
  valid/images
  valid/labels
  test/images
  test/labels
  data.yaml
```

The prepared dataset used in this project has:

- 320 images
- 10 classes
- 1,723 annotations
- train/valid/test split: 240 / 48 / 32

If you publish this repository, check the dataset license first. The local
`data.yaml` currently comes from a private Roboflow workspace, so do not push the
dataset publicly unless you have permission.

## Run the Pipeline

The notebook `notebooks/final_notebook.ipynb` contains runnable cells for the
full workflow. The same workflow can be run from the command line as shown
below.

### Stages 2 to 7: Dataset and Preprocessing

```powershell
python scripts\dataset_stage2.py
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\dataset_stage3.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\dataset_stage4.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\dataset_stage6_7.ps1
```

These stages create dataset statistics, visual checks, image condition features,
preprocessing figures, and preprocessed dataset copies.

### Stage 8: Raw YOLO Baseline

```powershell
python scripts\train.py --dataset raw --model yolov8n.pt --imgsz 640 --batch 16 --epochs 50 --device 0 --seed 42
```

### Stage 9: Fixed Preprocessing Models

```powershell
python scripts\train.py --dataset clahe --model yolov8n.pt --imgsz 640 --batch 16 --epochs 50 --device 0 --seed 42
python scripts\train.py --dataset denoise --model yolov8n.pt --imgsz 640 --batch 16 --epochs 50 --device 0 --seed 42
python scripts\train.py --dataset sharpen --model yolov8n.pt --imgsz 640 --batch 16 --epochs 50 --device 0 --seed 42
python scripts\train.py --dataset gamma --model yolov8n.pt --imgsz 640 --batch 16 --epochs 50 --device 0 --seed 42
```

### Stage 10: Strong Augmentation Baseline

```powershell
python scripts\train.py --dataset augmentation --model yolov8n.pt --imgsz 640 --batch 16 --epochs 50 --device 0 --seed 42
```

### Stage 11: Rule-Based Adaptive Model

```powershell
python scripts\adaptive_controller.py --stage rule
python scripts\train.py --dataset adaptive --model yolov8n.pt --imgsz 640 --batch 16 --epochs 50 --device 0 --seed 42
```

### Stage 12: Learning-Based Adaptive Model

```powershell
python scripts\adaptive_controller.py --stage learning --device 0 --imgsz 640 --seed 42
python scripts\train.py --dataset adaptive_learning --model yolov8n.pt --imgsz 640 --batch 16 --epochs 50 --device 0 --seed 42
```

### Stages 13 to 21: Evaluation and Reporting

These stages use the trained `best.pt` weights and do not retrain models.

```powershell
python scripts\local_inference_stage13.py --imgsz 640 --conf 0.25 --device 0
python scripts\robustness_stage14.py --imgsz 640 --batch 16 --device 0 --seed 42
python scripts\quantitative_stage15.py
python scripts\detection_visualization_stage16.py --imgsz 640 --conf 0.25 --device 0
python scripts\error_analysis_stage17.py --imgsz 640 --conf 0.25 --device 0 --iou 0.5 --low-conf 0.6
python scripts\psnr_ssim_stage18.py
python scripts\runtime_stage19.py --imgsz 640 --conf 0.25 --device 0 --warmup 1
python scripts\save_results_stage20.py
python scripts\report_ready_stage21.py
```

## Important Outputs

Main comparison table:

```text
results/csv/main_detection_results.csv
results/tables/main_detection_results.csv
```

Runtime analysis:

```text
results/csv/runtime_analysis.csv
results/tables/runtime_comparison.csv
results/figures/runtime_stacked_bar.png
```

Report-ready outputs:

```text
results/report_ready/
results/json/report_ready_outputs.json
results/tables/report_ready_table_index.csv
results/tables/report_ready_figure_index.csv
```

Final artifact bundle:

```text
results/final_artifacts/
results/csv/stage20_saved_results_manifest.csv
results/json/stage20_saved_results_manifest.json
```

## Current Key Results

Best validation `mAP50-95`:

- `YOLO + Rule-Based Adaptive`: 0.9508
- `YOLO + Denoise`: 0.9506
- `Raw YOLO`: 0.9487

Runtime feasibility on the local test set:

- `Raw YOLO`: 22.56 ms/image, about 44.34 FPS
- `YOLO + Augmentation`: 20.40 ms/image, about 49.02 FPS
- `Rule-Based Adaptive`: 121.23 ms/image, about 8.25 FPS
- `Learning-Based Adaptive`: 98.38 ms/image, about 10.16 FPS

The adaptive approaches improve or match detection metrics, but the current
preprocessing implementations are not real-time at 30 FPS.

## GitHub Notes

Before pushing to GitHub:

- Do not publish private datasets unless you have permission.
- Avoid committing large model weights directly unless the repository uses Git
  LFS.
- Consider excluding `venv/`, `data/`, `models/`, and large generated
  `results/` folders from normal Git history if the repository is meant to be
  lightweight.
- Keep the small CSV tables and selected report-ready figures if the goal is to
  share results without shipping the full dataset and model artifacts.

## Reproducibility

The main deterministic settings are:

- YOLO model: `yolov8n.pt`
- image size: `640`
- batch size: `16`
- epochs: `50`
- seed: `42`
- inference confidence threshold: `0.25`
- error analysis IoU threshold: `0.50`

All generated artifacts are referenced from CSV or JSON manifests under
`results/csv/`, `results/json/`, and `results/report_ready/`.
