# Dataset and Experimental Setup

## Role in Final Report

This section should make the experiment reproducible and explain the evaluation
protocol. It should include Table I and optionally dataset sample or class
distribution figures if the final PDF needs more visual evidence.

Target length in final paper: about 1.0 page.

## Figures To Use

Optional but useful:

- Fig. 2: `results/report_ready/figures/fig_2_dataset_samples.png`
  - Shows annotated dataset samples.
- Fig. 4: `results/report_ready/figures/fig_4_class_distribution.png`
  - Shows class distribution.

## Main Table To Use

- Table I: `results/tables/report_table_1_dataset_statistics.csv`

Compact version for final paper:

| Split | Images | Annotations | Avg ann./img | Unique resolutions |
|---|---:|---:|---:|---:|
| Train | 240 | 1292 | 5.38 | 4 |
| Valid | 48 | 262 | 5.46 | 4 |
| Test | 32 | 169 | 5.28 | 4 |
| Total | 320 | 1723 | 5.38 | 4 |

## Dataset Details

Dataset format:

- YOLO directory format.
- Image folders and label folders exist for train, validation, and test splits.
- Dataset root: `data/raw`.

Dataset size:

- Total images: 320.
- Total annotations: 1,723.
- Train images: 240.
- Validation images: 48.
- Test images: 32.

Class count:

- 10 classes.

Class names:

1. `blue_circle`
2. `blue_rectangle`
3. `blue_square`
4. `green_circle`
5. `green_rectangle`
6. `green_square`
7. `red_circle`
8. `red_rectangle`
9. `red_square`
10. `reference_point`

Total annotation counts by class:

| Class | Count |
|---|---:|
| blue_circle | 113 |
| blue_rectangle | 106 |
| blue_square | 235 |
| green_circle | 113 |
| green_rectangle | 55 |
| green_square | 102 |
| red_circle | 126 |
| red_rectangle | 65 |
| red_square | 108 |
| reference_point | 700 |

Interpretation:

- The `reference_point` class is dominant with 700 annotations.
- Among colored shape classes, blue square has the largest count with 235.
- Green rectangle and red rectangle have lower counts, which may affect class
  balance.

## Training Setup

Common detector setup:

| Parameter | Value |
|---|---|
| Detector | YOLOv8n |
| Image size | 640 |
| Batch size | 16 |
| Epochs | 50 |
| Seed | 42 |
| Default device | GPU device 0 |

Source:

- `scripts/train.py`
- `results/tables/report_table_2_experimental_setup.csv`

## Compared Methods

| Method | Dataset | Purpose |
|---|---|---|
| Raw YOLO | `data/raw` | Baseline without inference-time preprocessing. |
| YOLO + CLAHE | `data/clahe` | Fixed local contrast enhancement. |
| YOLO + Denoise | `data/denoise` | Fixed Gaussian denoising. |
| YOLO + Sharpen | `data/sharpen` | Fixed edge enhancement. |
| YOLO + Gamma | `data/gamma` | Fixed exposure adjustment. |
| YOLO + Augmentation | `data/raw` | Strong training-time augmentation baseline. |
| YOLO + Rule-Based Adaptive | `data/adaptive` | Per-image branch selected by rules. |
| YOLO + Learning-Based Adaptive | `data/adaptive_learning` | Per-image branch predicted by learned controller. |

## Strong Augmentation Baseline

Training-time augmentation settings from `scripts/train.py`:

- `hsv_h`: 0.03
- `hsv_s`: 0.8
- `hsv_v`: 0.55
- `degrees`: 12.0
- `translate`: 0.15
- `scale`: 0.7
- `shear`: 4.0
- `perspective`: 0.0005
- `fliplr`: 0.5
- `flipud`: 0.0
- `mosaic`: 1.0
- `mixup`: 0.15
- `cutmix`: 0.05
- `close_mosaic`: 10

Interpretation:

- This baseline tests whether training-time robustness is enough without
  inference-time preprocessing.
- It is important because it meets the real-time runtime target while adaptive
  methods do not.

## Robustness Protocol

Robustness conditions:

1. Clean.
2. Gaussian noise.
3. Blur.
4. Low contrast.
5. Low light.
6. Color shift.
7. Combined degradation.

Methods compared in robustness:

- Raw YOLO.
- Best fixed preprocessing, which is denoise.
- YOLO + Augmentation.
- Rule-Based Adaptive.
- Learning-Based Adaptive.

Source:

- `scripts/robustness_stage14.py`
- `results/tables/report_table_4_robustness_test_results.csv`

## Evaluation Metrics

Main detection metrics:

- Precision.
- Recall.
- mAP50.
- mAP50-95.
- Inference time.

Additional analyses:

- Robustness mAP50 and mAP50-95 under degradations.
- Runtime breakdown: controller time, preprocessing time, detection time, total
  pipeline time, FPS.
- Error analysis at IoU 0.50.
- PSNR/SSIM between raw and preprocessed images.
- Qualitative detection visualization.

## Draft Section Text

The experiments use a YOLO-format dataset containing 320 images and 1,723
annotations. The data are split into 240 training images, 48 validation images,
and 32 test images. The dataset contains 10 classes corresponding to colored
geometric shapes and a reference point class. The reference point class has the
largest number of annotations, while several rectangle classes have lower
counts, making class balance an important consideration when interpreting
per-class behavior.

All methods are trained using YOLOv8n with a common configuration: image size
640, batch size 16, 50 epochs, and seed 42. This keeps the comparison focused on
the effect of preprocessing and adaptive routing rather than changes in detector
capacity or training schedule. For fixed preprocessing methods, a separate
dataset copy is generated for each transform and the YOLO labels are reused
without modification.

The evaluation compares eight methods: raw YOLO, four fixed preprocessing
models, a strong augmentation model, a rule-based adaptive model, and a
learning-based adaptive model. Robustness is tested by applying controlled
visual degradations to the test set, including Gaussian noise, blur, low
contrast, low light, color shift, and a combined corruption. Runtime is measured
separately for controller decision, preprocessing, detection, total pipeline
time, and FPS.

