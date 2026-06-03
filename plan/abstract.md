# Title, Author, Abstract, and Keywords

## Role in Final Report

This file is the source of truth for the opening block of the IEEE-style report.
Use the text under **Final Report Text** directly when assembling the final
HTML/DOCX/PDF. Keep this opening block compact because `main_report_plan.md`
allocates about 0.35 page to the title, author, abstract, and keywords.

## Final Report Text

### Title

Adaptive Image Preprocessing for Robust YOLOv8 Object Detection under Visual
Degradations

### Author

Hamza Tekin  
2211051038  
Abdullah Gul University  
Hamza.tekin@agu.edu.tr

### Abstract

This study investigates whether fixed and adaptive image preprocessing improves
YOLOv8 object detection under visual degradations such as blur, noise, low
contrast, low light, color shift, and combined corruption. A fully local
experimental pipeline is implemented for dataset inspection, image condition
analysis, preprocessing branch generation, YOLOv8n training, adaptive routing,
robustness testing, error analysis, PSNR/SSIM analysis, runtime measurement, and
report-ready output generation. The prepared YOLO-format dataset contains 320
images, 1,723 annotations, and 10 classes, split into 240 training images, 48
validation images, and 32 test images. Eight methods are compared with the same
detector configuration: raw YOLO, four fixed preprocessing branches, a strong
augmentation baseline, rule-based adaptive preprocessing, and learning-based
adaptive preprocessing. The best validation mAP50-95 is achieved by the
rule-based adaptive method at 0.9508, closely followed by fixed denoising at
0.9506 and raw YOLO at 0.9487. Robustness testing shows that fixed denoising
has the highest mean mAP50-95 across degradation conditions, while color shift
remains the most difficult condition. Runtime analysis shows that raw YOLO and
the augmentation baseline satisfy the 30 FPS target, whereas the current
adaptive preprocessing pipelines do not. Overall, adaptive preprocessing is
promising for robustness-oriented detection, but practical deployment requires
faster preprocessing and more reliable controller routing.

### Keywords

adaptive preprocessing, YOLOv8, object detection, image enhancement, robustness
testing, CLAHE, denoising, gamma correction, runtime analysis

## Consistency Checklist

Use these values exactly unless the result files are regenerated:

| Item | Value |
|---|---:|
| Total images | 320 |
| Total annotations | 1,723 |
| Number of classes | 10 |
| Train / validation / test split | 240 / 48 / 32 |
| Detector | YOLOv8n |
| Best validation mAP50-95 | Rule-Based Adaptive, 0.9508 |
| Second validation mAP50-95 | YOLO + Denoise, 0.9506 |
| Raw YOLO validation mAP50-95 | 0.9487 |
| Best mean robustness mAP50-95 | Best Fixed (denoise), 0.9292 |
| Raw YOLO runtime | 22.56 ms/image, 44.34 FPS |
| Augmentation runtime | 20.40 ms/image, 49.02 FPS |
| Rule-Based Adaptive runtime | 121.23 ms/image, 8.25 FPS |
| Learning-Based Adaptive runtime | 98.38 ms/image, 10.16 FPS |

## Style Notes

- Keep the title descriptive and technical; do not add a subtitle.
- Do not claim that adaptive preprocessing is real-time.
- Do not claim that adaptive preprocessing dramatically improves accuracy.
- Keep the abstract result-oriented and concise.
- Keep the literature-review gap out of the abstract until the literature review
  is manually updated.

