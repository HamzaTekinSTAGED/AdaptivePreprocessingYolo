# Introduction

## Role in Final Report

This file is the source of truth for the Introduction section. Use the text
under **Final Report Text** directly when assembling the final report. The
introduction should occupy about 0.8 page in the final 7-page IEEE-style A4
paper. It should motivate the problem, define the research gap, summarize the
approach, and state the contributions without repeating the full methodology or
results sections.

The next report section is `Literature Review`, which must remain `...` until
the user manually updates it.

## Final Report Text

Object detection systems are often expected to operate under visual conditions
that differ from the conditions seen during training. Images may be captured
with blur, sensor noise, low contrast, low light, color shift, or combinations
of these degradations. These factors can reduce the separability of object
boundaries, change local texture statistics, and make small objects harder to
localize. Although YOLOv8 is designed for efficient and accurate object
detection, its predictions still depend on the quality and distribution of the
input image.

A common way to reduce visual degradation before detection is to apply an image
preprocessing method such as contrast-limited adaptive histogram equalization
(CLAHE), denoising, sharpening, or gamma correction. This strategy is simple,
but it is also image-condition blind. A single fixed transform assumes that all
images need the same correction. In practice, one image may benefit from
contrast enhancement, another may need denoising, and a clean image may be best
left unchanged. Therefore, a preprocessing operation can improve some samples
while adding unnecessary distortion or artifacts to others.

This project investigates adaptive preprocessing as a detection-oriented
alternative to fixed preprocessing. Instead of applying the same transform to
every image, the proposed pipeline first measures image condition features and
then selects a preprocessing branch before YOLOv8 detection. The measured
features include brightness, contrast, blur, noise estimate, saturation,
sharpness, and annotation count. These features are used in two adaptive
strategies: a transparent rule-based controller and a lightweight learned
controller. The rule-based controller applies explicit thresholds to select a
branch, while the learning-based controller predicts a branch from the measured
features.

The central research question is whether image-specific preprocessing improves
object detection performance and robustness more effectively than raw detection,
fixed preprocessing, or strong training-time augmentation. This question is
important because image enhancement should not be evaluated only by visual
appearance. A transformed image is useful for this task only if it improves
downstream detection metrics or robustness without creating unacceptable runtime
cost.

To answer this question, the project implements a fully local and reproducible
YOLOv8n experimental pipeline. The prepared YOLO-format dataset contains 320
images, 1,723 annotations, and 10 object classes. The experiments compare eight
methods: raw YOLO, YOLO with CLAHE, YOLO with denoising, YOLO with sharpening,
YOLO with gamma correction, YOLO with strong augmentation, YOLO with rule-based
adaptive preprocessing, and YOLO with learning-based adaptive preprocessing.
All methods are evaluated using validation precision, recall, mAP50, mAP50-95,
controlled degradation robustness, local inference behavior, error analysis,
PSNR/SSIM analysis, and runtime measurements.

The main contribution of this study is an end-to-end comparison of fixed and
adaptive preprocessing for YOLOv8 object detection under visual degradation.
The project contributes a local experimental workflow, a set of preprocessing
branches, a rule-based adaptive controller, a learning-based adaptive
controller, and a report-ready evaluation package. The results show that
adaptive preprocessing can slightly improve or match detection performance, but
they also show that runtime overhead is a critical limitation. Thus, the study
treats adaptive preprocessing as both an accuracy problem and a deployment
feasibility problem.

## Required Meaning

The final Introduction must preserve these ideas:

- YOLOv8 performance depends on input image conditions.
- Fixed preprocessing is simple but cannot adapt to image-specific degradation.
- The project evaluates preprocessing by downstream detection performance, not
  by visual enhancement alone.
- The project compares raw YOLO, fixed preprocessing, augmentation, rule-based
  adaptive preprocessing, and learning-based adaptive preprocessing.
- The pipeline is local and reproducible after the dataset is available.
- The conclusion should already be foreshadowed: adaptive preprocessing is
  promising, but runtime feasibility matters.

## Contribution List For Optional Use

If the final report needs a more explicit contribution paragraph, use the list
below. Otherwise, keep the paragraph form in **Final Report Text**.

1. A complete local YOLOv8n experimental pipeline was implemented for object
   detection under image degradations.
2. Multiple preprocessing branches were implemented and evaluated, including
   CLAHE, denoising, sharpening, and gamma correction.
3. A rule-based adaptive preprocessing controller was implemented using
   brightness, contrast, noise, and blur cues.
4. A learning-based adaptive controller was trained from image condition
   features and validation-derived branch labels.
5. The methods were compared using validation metrics, degradation robustness,
   local inference behavior, error analysis, PSNR/SSIM, and runtime.
6. The study shows that adaptive preprocessing can slightly improve detection
   metrics, but the current adaptive implementation is not yet real-time.

## Consistency Notes

- Do not cite literature here; the Literature Review section is a placeholder
  for now.
- Do not include detailed result tables in the Introduction.
- Do not claim large improvements over raw YOLO.
- Do not claim that the learning-based controller is fully mature or reliable.
- Do not claim that adaptive preprocessing is real-time.

