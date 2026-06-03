# Methodology

## Role in Final Report

This section should be one of the longest parts of the final 7-page paper. It
must describe the full pipeline clearly enough that the reader understands what
was implemented and why. It should include the proposed pipeline figure and the
preprocessing comparison figure.

Target length in final paper: about 1.55 pages.

## Figures To Use

- Fig. 1: `results/report_ready/figures/fig_1_proposed_pipeline.png`
  - Caption idea: "Proposed adaptive preprocessing and YOLOv8 detection
    pipeline."
  - Prefer full-width placement.
- Fig. 3: `results/report_ready/figures/fig_3_preprocessing_comparison.png`
  - Caption idea: "Visual comparison of representative preprocessing branches."

## Pipeline Overview

The final implemented workflow has 21 completed stages:

1. Dataset download or local dataset placement.
2. Dataset split and inspection.
3. Visual sample check.
4. Image condition analysis.
5. Preprocessing functions.
6. Preprocessing visualization.
7. Preprocessed dataset copies.
8. Raw YOLO baseline training.
9. Fixed preprocessing training.
10. Strong augmentation baseline.
11. Rule-based adaptive preprocessing.
12. Learning-based adaptive preprocessing.
13. Local inference pipeline test.
14. Robustness testing.
15. Quantitative evaluation.
16. Detection visualization.
17. Error analysis.
18. PSNR/SSIM analysis.
19. Runtime analysis.
20. Save all results.
21. Report-ready outputs.

In the final report, do not list all 21 stages as a long list unless space
needs to be expanded. Instead, summarize them as data preparation,
preprocessing generation, detector training, adaptive routing, robustness
evaluation, and reporting.

## Image Condition Features

Each image is represented by a compact set of condition features:

- `brightness_mean`: mean grayscale intensity.
- `contrast_std`: standard deviation of grayscale intensity.
- `blur_laplacian_var`: variance of the Laplacian response.
- `noise_estimate`: mean absolute difference between grayscale image and local
  3x3 mean.
- `saturation_mean`: mean HSV saturation.
- `sharpness_mean`: mean Sobel gradient magnitude.
- `annotation_count`: number of YOLO labels for the image.

These features are stored in:

- `results/csv/image_condition_features.csv`

These features are used by:

- Rule-based preprocessing selection.
- Learning-based preprocessing selection.
- Robustness-time branch selection.
- Runtime analysis.

## Preprocessing Branches

Implemented in `scripts/preprocess.py`:

| Branch | Purpose | Main implementation idea |
|---|---|---|
| Raw | Preserve original image | Return image with dtype/channel normalization. |
| CLAHE | Improve local contrast | Apply CLAHE to LAB luminance channel. |
| Gaussian denoise | Reduce fine noise | Apply Gaussian blur with odd kernel. |
| Median denoise | Reduce impulse noise | Apply median blur. |
| Bilateral filter | Denoise while preserving edges | Apply bilateral filtering. |
| Gamma correction | Brighten or adjust exposure | Apply lookup table with gamma value. |
| Sharpening | Emphasize edges | Apply unsharp masking. |
| Low-light enhancement | Brighten low-light images | Gamma correction followed by CLAHE. |

The main experimental branches are raw, CLAHE, denoise, sharpen, and gamma.
Only images are transformed; YOLO label files are copied unchanged.

## Fixed Preprocessing Strategy

In fixed preprocessing experiments, the same preprocessing branch is applied to
every image in the dataset. Separate dataset copies are created for:

- `data/clahe`
- `data/denoise`
- `data/sharpen`
- `data/gamma`

A separate YOLOv8n model is trained for each dataset. This tests whether a
global preprocessing transform improves detection relative to raw images.

## Rule-Based Adaptive Strategy

The rule-based controller selects a branch from measured image condition
features. The logic used in the implementation is:

| Condition | Selected branch |
|---|---|
| `brightness_mean < 80.0` | gamma |
| `contrast_std < 20.0` | clahe |
| `noise_estimate > 2.85` | denoise |
| `blur_laplacian_var < 150.0` | sharpen |
| otherwise | raw |

Rule-based adaptive branch counts over the 320-image dataset:

| Branch | Count |
|---|---:|
| raw | 156 |
| sharpen | 64 |
| denoise | 37 |
| clahe | 34 |
| gamma | 29 |

Source:

- `results/tables/adaptive_rule_based_summary.csv`

Interpretation:

- Nearly half of the dataset remains raw, which supports the idea that
  preprocessing should not be applied unnecessarily.
- Sharpening is the most common non-raw branch.
- Denoising, CLAHE, and gamma are selected for more specific degradation cues.

## Learning-Based Adaptive Strategy

The learning-based controller is trained from image condition features and
branch labels generated on the validation split. For each validation image, the
candidate branches are evaluated and the branch with the best detection-oriented
score is used as a target label. A lightweight softmax controller is then
trained to predict the branch.

Learning controller facts:

- Validation training set accuracy: 0.6042.
- Number of predicted classes: 5.
- Most important recorded features:
  - `brightness_mean`: 1.0217
  - `contrast_std`: 0.9223
  - `annotation_count`: 0.8749
  - `sharpness_mean`: 0.8165
  - `blur_laplacian_var`: 0.5382
  - `noise_estimate`: 0.5023
  - `saturation_mean`: 0.3359

Source:

- `results/csv/learning_controller_metrics.csv`

Important interpretation:

- The controller is useful as a proof of concept, but its validation accuracy is
  modest.
- The validation set has only 48 images, which limits the reliability of learned
  routing.
- The learning-based method should be described as experimental, not as a fully
  optimized controller.

## Local Inference

The local inference pipeline validates that the trained weights and preprocessing
branches can be used without Roboflow serverless inference. The selected sample
image is:

- `Img_57_png.rf.WNIOzMx1XtgDZyP3K8OE.png`

Source:

- `results/csv/local_inference_summary.csv`
- `results/json/local_inference_predictions.json`

The sample contains 15 ground-truth detections. All compared models in the local
inference summary produce 15 detections on the sample.

## Draft Methodology Text

The proposed method uses image-specific preprocessing before YOLOv8 detection.
First, each input image is analyzed using low-cost condition features including
brightness, contrast, blur, estimated noise, saturation, sharpness, and
annotation count. These features describe whether the image is dark, low
contrast, noisy, blurred, or visually normal. The preprocessing controller then
uses the features to choose a branch. The selected branch produces the detector
input, and the trained YOLOv8n model performs object detection.

The fixed preprocessing baselines apply one transform to the entire dataset.
This provides a direct comparison between raw images and common enhancement
methods such as CLAHE, denoising, sharpening, and gamma correction. Each fixed
branch has its own preprocessed dataset copy and its own trained YOLOv8n model.
The labels remain unchanged because preprocessing changes image appearance but
not object identity or bounding box geometry.

The rule-based adaptive pipeline uses explicit thresholds. If the image is dark,
gamma correction is selected. If contrast is low, CLAHE is selected. If the
noise estimate is high, denoising is selected. If the Laplacian blur score is
low, sharpening is selected. Otherwise, the image remains raw. This controller
is transparent and easy to inspect, which makes it a useful baseline for
adaptive preprocessing.

The learning-based adaptive pipeline replaces manual thresholds with a learned
softmax controller. Candidate branch labels are generated from validation-image
predictions by selecting the preprocessing branch that gives the best
detection-oriented score. The controller then maps image condition features to
one of five branches. This strategy is more flexible than a fixed rule set, but
its reliability depends on the number and diversity of validation images used to
generate branch labels.

## What To Avoid

- Do not claim the controller is trained end-to-end with YOLO.
- Do not claim the controller improves every condition.
- Do not imply preprocessing changes labels.
- Do not present the learning controller as mature; call it lightweight or
  proof-of-concept.

