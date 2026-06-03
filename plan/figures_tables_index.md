# Figures and Tables Index

## Purpose

This file maps the report-ready artifacts to the report sections. Use this file
when building the final 7-page report so the project does not need to be
re-scanned.

## Figures

| Fig. | Caption | Path | Section | Priority | Placement |
|---|---|---|---|---|---|
| Fig. 1 | Proposed pipeline | `results/report_ready/figures/fig_1_proposed_pipeline.png` | Methodology | Required | Full-width preferred |
| Fig. 2 | Dataset samples | `results/report_ready/figures/fig_2_dataset_samples.png` | Dataset and Experimental Setup | Optional | Single column or compact full-width |
| Fig. 3 | Preprocessing comparison | `results/report_ready/figures/fig_3_preprocessing_comparison.png` | Methodology | Required | Single column |
| Fig. 4 | Class distribution | `results/report_ready/figures/fig_4_class_distribution.png` | Dataset and Experimental Setup | Optional | Single column |
| Fig. 5 | mAP comparison | `results/report_ready/figures/fig_5_map_comparison.png` | Results | Required | Single column |
| Fig. 6 | Robustness under degradation | `results/report_ready/figures/fig_6_robustness_under_degradation.png` | Results | Required | Single column |
| Fig. 7 | Qualitative detection results | `results/report_ready/figures/fig_7_qualitative_detection_results.png` | Results | Required | Full-width preferred |
| Fig. 8 | Error analysis examples | `results/report_ready/figures/fig_8_error_analysis_examples.png` | Results or Discussion | Optional | Full-width if used |

## Tables

| Table | Caption | Source path | Section | Priority | Notes |
|---|---|---|---|---|---|
| Table I | Dataset statistics | `results/tables/report_table_1_dataset_statistics.csv` | Dataset and Experimental Setup | Required | Use compact columns. |
| Table II | Experimental setup | `results/tables/report_table_2_experimental_setup.csv` | Dataset and Experimental Setup | Optional | Prefer prose summary unless page needs expansion. |
| Table III | Main detection results | `results/tables/report_table_3_main_detection_results.csv` | Results | Required | Use compact metric table. |
| Table IV | Robustness test results | `results/tables/report_table_4_robustness_test_results.csv` | Results | Required | Use compact mAP50-95 by condition. |
| Table V | Runtime comparison | `results/tables/report_table_5_runtime_comparison.csv` | Results | Required | Include FPS and 30 FPS status. |

## Optional Support Tables

| Topic | Source path | Use |
|---|---|---|
| Rule branch counts | `results/tables/adaptive_rule_based_summary.csv` | Methodology. |
| Learning controller metrics | `results/csv/learning_controller_metrics.csv` | Methodology or Discussion. |
| Error analysis | `results/csv/error_analysis_summary.csv` | Results. |
| PSNR/SSIM | `results/tables/psnr_ssim_summary.csv` | Results. |
| Local inference | `results/csv/local_inference_summary.csv` | Results qualitative subsection. |

## Caption Drafts

Fig. 1. Proposed adaptive preprocessing and YOLOv8 detection pipeline.

Fig. 2. Representative dataset samples with YOLO annotations.

Fig. 3. Visual comparison of fixed and adaptive preprocessing branches.

Fig. 4. Class distribution across the prepared dataset.

Fig. 5. mAP comparison across raw, fixed preprocessing, augmentation, and
adaptive preprocessing methods.

Fig. 6. Robustness comparison under clean and degraded test conditions.

Fig. 7. Qualitative detection comparison between ground truth and selected
YOLOv8 methods.

Fig. 8. Representative false positive and false negative examples from the
error analysis.

