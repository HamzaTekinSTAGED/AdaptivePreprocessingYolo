# Main Report Plan

## Goal

Build the final IEEE-style A4 conference report from section-level Markdown
source files, without rereading the whole project each time. The final report
must be detailed and target exactly 7 pages in the `conference-template-a4.docx`
style: A4, Times New Roman, IEEE-like title block, abstract, keywords, and
two-column body.

The current generated HTML/PDF draft is only a first compact draft and is too
short at 4 pages. The next full report should replace or expand it so the final
PDF is 7 pages, not shorter.

## Important User Decision

The literature review will be updated manually later. For now, the final report
should leave the literature review section as:

```text
...
```

Do not spend page budget on a completed literature review until the user
provides or approves updated literature content.

## Source Files To Use

Use these Markdown files as the report source of truth:

1. `abstract.md`
2. `introduction.md`
3. `literature_review.md`
4. `methodology.md`
5. `experimental_setup.md`
6. `results.md`
7. `discussion.md`
8. `conclusion.md`
9. `references.md`
10. `figures_tables_index.md`

When writing the final report, read `main_report_plan.md` first, then the
section files above. Use result images and CSV tables from `results/report_ready`
and `results/tables`.

## Final Report Section Order

Use this order in the final paper:

1. Title, author, abstract, keywords
2. Introduction
3. Literature Review
4. Methodology
5. Dataset and Experimental Setup
6. Results
7. Discussion
8. Conclusion and Future Work
9. References

## 7 Page Budget

Target page budget for the final PDF:

| Report part | Target length | Notes |
|---|---:|---|
| Title, abstract, keywords | 0.35 page | Keep title block compact. |
| Introduction | 0.80 page | Expand motivation, problem, gap, contributions. |
| Literature Review | 0.10 page | Placeholder only: `...`. |
| Methodology | 1.55 pages | Main place to add depth. Include pipeline, features, preprocessing branches, rule-based controller, learning-based controller. |
| Dataset and Experimental Setup | 1.00 page | Include dataset statistics, classes, training setup, compared methods, robustness protocol. |
| Results | 2.10 pages | Include main detection table, robustness table, runtime table, error analysis, PSNR/SSIM, qualitative observations. |
| Discussion | 0.80 page | Explain why gains are small, why runtime matters, color shift weakness, controller limitations. |
| Conclusion and references | 0.30 page | Short conclusion, future work, placeholder references. |

This totals approximately 7 pages in the IEEE A4 two-column layout. If the
generated PDF is below 7 pages, expand methodology, results, and discussion
before adding filler anywhere else.

## Figure Plan

Primary figures for the 7-page version:

1. Fig. 1: Proposed pipeline
   - Path: `results/report_ready/figures/fig_1_proposed_pipeline.png`
   - Use in Methodology.
   - Full-width or top-of-page figure.
2. Fig. 2: Dataset samples
   - Path: `results/report_ready/figures/fig_2_dataset_samples.png`
   - Use in Dataset and Experimental Setup if space allows.
3. Fig. 3: Preprocessing comparison
   - Path: `results/report_ready/figures/fig_3_preprocessing_comparison.png`
   - Use in Methodology.
4. Fig. 4: Class distribution
   - Path: `results/report_ready/figures/fig_4_class_distribution.png`
   - Use in Dataset and Experimental Setup if it improves page balance.
5. Fig. 5: mAP comparison
   - Path: `results/report_ready/figures/fig_5_map_comparison.png`
   - Use in Results.
6. Fig. 6: Robustness under degradation
   - Path: `results/report_ready/figures/fig_6_robustness_under_degradation.png`
   - Use in Results.
7. Fig. 7: Qualitative detection results
   - Path: `results/report_ready/figures/fig_7_qualitative_detection_results.png`
   - Use in Results, preferably full-width.
8. Fig. 8: Error analysis examples
   - Path: `results/report_ready/figures/fig_8_error_analysis_examples.png`
   - Optional; use only if final PDF is still below 7 pages or if visual error discussion needs support.

## Table Plan

Primary report tables:

1. Table I: Dataset statistics
   - Source: `results/tables/report_table_1_dataset_statistics.csv`
   - Use in Dataset and Experimental Setup.
2. Table II: Experimental setup
   - Source: `results/tables/report_table_2_experimental_setup.csv`
   - Usually summarize in text instead of printing full table.
3. Table III: Main detection results
   - Source: `results/tables/report_table_3_main_detection_results.csv`
   - Use in Results.
4. Table IV: Robustness test results
   - Source: `results/tables/report_table_4_robustness_test_results.csv`
   - Use as a compact mAP50-95 table in Results.
5. Table V: Runtime comparison
   - Source: `results/tables/report_table_5_runtime_comparison.csv`
   - Use in Results.

Optional support tables:

- Error analysis summary: `results/csv/error_analysis_summary.csv`
- PSNR/SSIM summary: `results/tables/psnr_ssim_summary.csv`
- Rule-based branch counts: `results/tables/adaptive_rule_based_summary.csv`
- Learning controller metrics: `results/csv/learning_controller_metrics.csv`

## Assembly Workflow

1. Read this plan.
2. Read the section Markdown files.
3. Build the final HTML or DOCX using the IEEE A4 style.
4. Insert the figures and tables listed above.
5. Keep the literature review as `...`.
6. Render to PDF.
7. Verify page count is exactly 7 pages.
8. If PDF is shorter than 7 pages, expand:
   - Methodology first.
   - Results second.
   - Discussion third.
9. If PDF is longer than 7 pages, reduce:
   - Repeated numeric detail in Results.
   - Optional Fig. 8.
   - Long explanations in Experimental Setup.

## Report Claims That Must Stay Consistent

- Dataset: 320 images, 1,723 annotations, 10 classes.
- Split: 240 train, 48 validation, 32 test.
- Detector: YOLOv8n.
- Training: image size 640, batch size 16, epochs 50, seed 42.
- Compared methods: Raw YOLO, CLAHE, Denoise, Sharpen, Gamma, Augmentation, Rule-Based Adaptive, Learning-Based Adaptive.
- Best validation mAP50-95: Rule-Based Adaptive, 0.9508.
- Close second: YOLO + Denoise, 0.9506.
- Raw YOLO validation mAP50-95: 0.9487.
- Best mean robustness mAP50-95: Best Fixed (denoise), 0.9292.
- Raw YOLO and YOLO + Augmentation meet 30 FPS.
- Rule-Based Adaptive and Learning-Based Adaptive do not meet 30 FPS in the current implementation.
- Color shift is the hardest degradation condition.

## Do Not Do Yet

- Do not finalize the literature review.
- Do not add fabricated references.
- Do not claim adaptive preprocessing is real-time.
- Do not claim the learning controller is fully reliable; its validation-set controller accuracy is 0.6042.
- Do not make the report shorter than 7 pages in the final generation step.

