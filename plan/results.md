# Results

## Role in Final Report

This is the most important section for the final 7-page report. It should carry
the main numeric evidence, compare the methods, and explain what the numbers
mean. It should include the main detection results, robustness results, runtime
results, error analysis, PSNR/SSIM analysis, and qualitative visual results.

Target length in final paper: about 2.1 pages.

## Figures To Use

- Fig. 5: `results/report_ready/figures/fig_5_map_comparison.png`
  - Use near main detection results.
- Fig. 6: `results/report_ready/figures/fig_6_robustness_under_degradation.png`
  - Use near robustness discussion.
- Fig. 7: `results/report_ready/figures/fig_7_qualitative_detection_results.png`
  - Use as full-width figure if possible.
- Fig. 8: `results/report_ready/figures/fig_8_error_analysis_examples.png`
  - Optional if final report needs more length or error analysis detail.

## Main Detection Results

Source:

- `results/tables/report_table_3_main_detection_results.csv`

Compact table for final paper:

| Method | Precision | Recall | mAP50 | mAP50-95 | Inf. ms |
|---|---:|---:|---:|---:|---:|
| Raw YOLO | 0.9926 | 0.9889 | 0.9914 | 0.9487 | 30.16 |
| YOLO + CLAHE | 0.9834 | 0.9866 | 0.9912 | 0.9462 | 18.06 |
| YOLO + Denoise | 0.9861 | 0.9800 | 0.9930 | 0.9506 | 24.45 |
| YOLO + Sharpen | 0.9783 | 0.9902 | 0.9914 | 0.9450 | 42.22 |
| YOLO + Gamma | 0.9874 | 0.9928 | 0.9929 | 0.9491 | 21.66 |
| YOLO + Augmentation | 0.9819 | 0.9763 | 0.9904 | 0.8830 | 20.35 |
| YOLO + Rule-Based Adaptive | 0.9863 | 0.9777 | 0.9936 | 0.9508 | 17.56 |
| YOLO + Learning-Based Adaptive | 0.9830 | 0.9897 | 0.9912 | 0.9468 | 23.04 |

Key interpretation:

- Best mAP50-95: Rule-Based Adaptive = 0.9508.
- Second best mAP50-95: YOLO + Denoise = 0.9506.
- Raw YOLO is very close at 0.9487.
- Best mAP50: Rule-Based Adaptive = 0.9936.
- Best recall: YOLO + Gamma = 0.9928.
- Strong augmentation has high mAP50 but much lower mAP50-95, suggesting weaker
  localization at stricter IoU thresholds.

Main point:

The dataset is already handled well by raw YOLOv8n, so improvements from
preprocessing are small. Rule-based adaptive preprocessing gives the best
overall validation mAP50-95, but the margin over denoising and raw YOLO is
small. This should be described as a slight improvement, not a dramatic gain.

## Robustness Results

Source:

- `results/tables/report_table_4_robustness_test_results.csv`

Compact mAP50-95 table for final paper:

| Condition | Raw | Denoise | Aug. | Rule adapt. | Learn adapt. |
|---|---:|---:|---:|---:|---:|
| Clean | 0.9531 | 0.9554 | 0.8999 | 0.9551 | 0.9622 |
| Gaussian noise | 0.9065 | 0.9262 | 0.8758 | 0.9366 | 0.9225 |
| Blur | 0.9418 | 0.9363 | 0.9085 | 0.9436 | 0.9391 |
| Low contrast | 0.9541 | 0.9496 | 0.9070 | 0.9490 | 0.9537 |
| Low light | 0.9576 | 0.9539 | 0.9031 | 0.9512 | 0.9557 |
| Color shift | 0.9012 | 0.8835 | 0.7939 | 0.8622 | 0.8473 |
| Combined | 0.8667 | 0.8999 | 0.8400 | 0.8868 | 0.8955 |
| Mean | 0.9259 | 0.9292 | 0.8755 | 0.9264 | 0.9251 |

Key interpretation:

- Best mean robustness mAP50-95: Best Fixed (denoise) = 0.9292.
- Rule-Based Adaptive is close at 0.9264.
- Raw YOLO is close at 0.9259.
- Learning-Based Adaptive is close at 0.9251.
- Augmentation has the lowest mean mAP50-95 at 0.8755.
- Color shift is the hardest degradation for all methods.
- Denoising and adaptive routing help most clearly under Gaussian noise and
  combined degradation.

Detailed condition notes:

- Clean: Learning-Based Adaptive has the best mAP50-95 at 0.9622.
- Gaussian noise: Rule-Based Adaptive has the best mAP50-95 at 0.9366.
- Blur: Rule-Based Adaptive has the best mAP50-95 at 0.9436.
- Low contrast: Raw YOLO has the best mAP50-95 at 0.9541, very close to
  Learning-Based Adaptive at 0.9537.
- Low light: Raw YOLO has the best mAP50-95 at 0.9576, close to
  Learning-Based Adaptive at 0.9557.
- Color shift: Raw YOLO remains best at 0.9012, showing the current
  preprocessing branches are not color-shift-specific.
- Combined: Denoise is best at 0.8999, followed by Learning-Based Adaptive at
  0.8955.

## Runtime Results

Source:

- `results/tables/report_table_5_runtime_comparison.csv`

Compact table for final paper:

| Method | Controller ms | Preprocess ms | Detection ms | Total ms | FPS | 30 FPS |
|---|---:|---:|---:|---:|---:|---|
| Raw YOLO | 0.00 | 0.00 | 22.56 | 22.56 | 44.34 | Yes |
| YOLO + CLAHE | 0.00 | 240.37 | 29.11 | 269.48 | 3.71 | No |
| YOLO + Denoise | 0.00 | 45.11 | 22.91 | 68.01 | 14.70 | No |
| YOLO + Sharpen | 0.00 | 61.02 | 26.41 | 87.43 | 11.44 | No |
| YOLO + Gamma | 0.00 | 16.29 | 26.09 | 42.38 | 23.59 | No |
| YOLO + Augmentation | 0.00 | 0.00 | 20.40 | 20.40 | 49.02 | Yes |
| Rule-Based Adaptive | 17.88 | 80.08 | 23.27 | 121.23 | 8.25 | No |
| Learning-Based Adaptive | 19.78 | 55.54 | 23.06 | 98.38 | 10.16 | No |

Key interpretation:

- Raw YOLO and YOLO + Augmentation are the only methods that meet 30 FPS.
- YOLO + Gamma is the fastest preprocessing method, but still below 30 FPS.
- CLAHE is the slowest fixed preprocessing method.
- Adaptive methods are not real-time because they include both controller and
  preprocessing overhead.
- The detector itself remains around 20-26 ms for most methods; the runtime
  bottleneck is preprocessing and routing overhead.

## Error Analysis

Source:

- `results/csv/error_analysis_summary.csv`

Compact table for final paper:

| Method | TP | FP | FN | Precision@IoU50 | Recall@IoU50 | Mean conf. | Class conf. | Small obj. err. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw YOLO | 168 | 3 | 1 | 0.9825 | 0.9941 | 0.9639 | 3 | 1 |
| CLAHE | 168 | 3 | 1 | 0.9825 | 0.9941 | 0.9535 | 3 | 1 |
| Denoise | 168 | 2 | 1 | 0.9882 | 0.9941 | 0.9553 | 2 | 0 |
| Sharpen | 168 | 2 | 1 | 0.9882 | 0.9941 | 0.9607 | 2 | 1 |
| Gamma | 169 | 4 | 0 | 0.9769 | 1.0000 | 0.9432 | 4 | 2 |
| Augmentation | 168 | 2 | 1 | 0.9882 | 0.9941 | 0.9187 | 1 | 0 |
| Rule-Based Adaptive | 168 | 2 | 1 | 0.9882 | 0.9941 | 0.9569 | 1 | 0 |
| Learning-Based Adaptive | 168 | 3 | 1 | 0.9825 | 0.9941 | 0.9576 | 3 | 1 |

Interpretation:

- Absolute error counts are low for all methods.
- Gamma reaches recall 1.0000 but increases false positives.
- Denoise, augmentation, and rule-based adaptive preprocessing reduce false
  positives compared with raw YOLO.
- Rule-Based Adaptive has only one class confusion count and no small object
  errors in this summary.

## PSNR/SSIM Analysis

Source:

- `results/tables/psnr_ssim_summary.csv`

Compact table for final paper:

| Method | Identity images | Mean PSNR | Mean SSIM | Mean conf. | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| CLAHE | 0 | 25.87 | 0.9178 | 0.9589 | 0.9462 |
| Denoise | 0 | 42.16 | 0.9871 | 0.9544 | 0.9506 |
| Sharpen | 0 | 41.86 | 0.9876 | 0.9676 | 0.9450 |
| Gamma | 0 | 21.20 | 0.9670 | 0.9394 | 0.9491 |
| Rule-Based Adaptive | 15 | 39.22 | 0.9761 | 0.9561 | 0.9508 |
| Learning-Based Adaptive | 14 | 35.84 | 0.9802 | 0.9574 | 0.9468 |

Interpretation:

- High SSIM does not guarantee the best detection result.
- Denoise and sharpen preserve image similarity well.
- Rule-Based Adaptive leaves 15 of 32 test images unchanged.
- Learning-Based Adaptive leaves 14 of 32 test images unchanged.
- Adaptive preprocessing partially preserves clean images while routing selected
  images through enhancement branches.

## Qualitative Results

Source:

- `results/report_ready/figures/fig_7_qualitative_detection_results.png`
- `results/csv/local_inference_summary.csv`

Local inference sample:

- `Img_57_png.rf.WNIOzMx1XtgDZyP3K8OE.png`
- Ground-truth detections: 15.
- Raw YOLO detections: 15.
- Best Fixed (denoise) detections: 15.
- YOLO + Augmentation detections: 15.
- Rule-Based Adaptive detections: 15.
- Learning-Based Adaptive detections: 15.

Interpretation:

- On the selected sample, all methods detect the expected number of objects.
- Differences are more visible in confidence and box placement than in object
  count.
- Qualitative results should be used to support, not replace, numeric metrics.

## Draft Results Text

The main validation results show that the detector already performs strongly on
the prepared dataset. Raw YOLO obtains 0.9487 mAP50-95, while fixed denoising
obtains 0.9506 and rule-based adaptive preprocessing obtains 0.9508. The
absolute gain of the best adaptive method over raw YOLO is therefore small, but
it is consistent with the idea that selective preprocessing can improve
downstream detection when the selected branch matches the image condition.

The robustness results provide a more detailed picture. Fixed denoising gives
the highest average mAP50-95 across the seven degradation conditions, reaching
0.9292. Rule-based adaptive preprocessing is close at 0.9264, and raw YOLO is
also close at 0.9259. The advantage of adaptive routing is most visible under
Gaussian noise and blur, where rule-based adaptive preprocessing gives the best
mAP50-95 among the compared methods. However, color shift remains the hardest
condition, and raw YOLO outperforms the preprocessing methods under this
degradation. This suggests that the current branch set is better suited for
brightness, contrast, noise, and blur than for color distribution shifts.

Runtime analysis changes the practical conclusion. Raw YOLO and the augmentation
baseline satisfy the 30 FPS target, with 44.34 FPS and 49.02 FPS respectively.
The adaptive methods are much slower because they include feature computation,
controller decision, preprocessing, and detection. Rule-based adaptive
preprocessing reaches 8.25 FPS, while learning-based adaptive preprocessing
reaches 10.16 FPS. Therefore, the current adaptive methods are useful for
accuracy and robustness analysis, but they are not yet deployable as real-time
pipelines.

Error analysis shows that all methods have low absolute error counts on the test
set. Denoising, augmentation, and rule-based adaptive preprocessing reduce false
positives from 3 to 2 compared with raw YOLO. Gamma correction removes the
single false negative but increases false positives to 4. PSNR/SSIM analysis
also shows that image similarity is not the only factor controlling detection
performance. Some visually conservative methods preserve structure well, but
the best detection score still depends on how preprocessing interacts with the
trained detector.

