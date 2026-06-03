# Discussion

## Role in Final Report

The discussion should interpret the results rather than repeat them. It should
explain why the gains are small, why runtime matters, why denoising is strong,
why color shift is difficult, and what the limitations are.

Target length in final paper: about 0.8 page.

## Main Discussion Points

### 1. Adaptive preprocessing gives slight gains, not a dramatic improvement

Evidence:

- Rule-Based Adaptive mAP50-95: 0.9508.
- YOLO + Denoise mAP50-95: 0.9506.
- Raw YOLO mAP50-95: 0.9487.

Interpretation:

- The dataset is already handled well by raw YOLOv8n.
- Preprocessing has limited room to improve clean validation results.
- The adaptive method still reaches the best validation mAP50-95, but the gain
  should be described as marginal.

### 2. Robustness depends on degradation type

Evidence:

- Best mean robustness mAP50-95: Denoise = 0.9292.
- Rule-Based Adaptive = 0.9264.
- Raw YOLO = 0.9259.
- Color shift: Raw YOLO = 0.9012, Denoise = 0.8835, Rule-Based Adaptive =
  0.8622, Learning-Based Adaptive = 0.8473.

Interpretation:

- Denoising is useful under noisy and combined corruptions.
- Rule-based routing is useful under Gaussian noise and blur.
- Color shift is not handled well by the current branch set.
- Adding color normalization or white-balance branches could improve future
  robustness.

### 3. Runtime is the main deployment limitation

Evidence:

- Raw YOLO: 22.56 ms/image, 44.34 FPS.
- Augmentation: 20.40 ms/image, 49.02 FPS.
- Rule-Based Adaptive: 121.23 ms/image, 8.25 FPS.
- Learning-Based Adaptive: 98.38 ms/image, 10.16 FPS.

Interpretation:

- Adaptive methods are not real-time in the current implementation.
- The detector itself is not the main bottleneck.
- Controller and preprocessing overhead dominate total runtime.
- A real deployment would need optimized preprocessing, GPU acceleration,
  branch pruning, or asynchronous processing.

### 4. The learning controller is underconstrained

Evidence:

- Controller validation training set accuracy: 0.6042.
- Validation split size: 48 images.

Interpretation:

- The learned controller is a proof of concept.
- The small validation set limits the quality of branch labels.
- The controller may overfit to limited branch-selection evidence.
- More images and a stronger branch objective are needed.

### 5. Image quality metrics are helpful but secondary

Evidence:

- Denoise SSIM: 0.9871, mAP50-95: 0.9506.
- Sharpen SSIM: 0.9876, mAP50-95: 0.9450.
- Rule-Based Adaptive SSIM: 0.9761, mAP50-95: 0.9508.

Interpretation:

- High SSIM does not automatically produce the highest detection metric.
- Detection-oriented evaluation is necessary.
- Visual quality metrics should be treated as support analysis, not the primary
  objective.

## Draft Discussion Text

The results show that adaptive preprocessing can improve or match detection
performance, but the improvement is modest because the raw YOLOv8n baseline is
already strong. Rule-based adaptive preprocessing achieves the best validation
mAP50-95, but fixed denoising is almost identical and raw YOLO is only slightly
behind. This suggests that preprocessing is useful, but its value depends on the
visual condition of the image and the available runtime budget.

The robustness evaluation is more informative than the clean validation result.
Fixed denoising gives the best average mAP50-95 across degradation conditions,
which indicates that noise and combined corruption are important failure modes.
Rule-based adaptive preprocessing performs well under Gaussian noise and blur,
supporting the idea that routing based on image condition can be useful.
However, color shift remains the most difficult condition and is not solved by
the current preprocessing branches. Future systems should include
color-specific normalization or stronger color augmentation.

Runtime is the main limitation of the adaptive methods. Raw YOLO and the
augmentation baseline meet the 30 FPS target, while the adaptive methods run at
approximately 8-10 FPS. The additional time comes from feature computation,
controller decision, and image preprocessing rather than from YOLO detection
alone. Therefore, the current adaptive pipeline is best interpreted as an
accuracy and robustness study rather than a deployment-ready real-time system.

The learning-based controller also needs more data. Its branch labels are
derived from a validation split of only 48 images, and its recorded accuracy is
0.6042. This is enough to demonstrate the concept, but not enough to claim a
fully reliable learned routing model. Larger validation data, better branch
labels, and a detection-loss-aware controller would be needed to make the
learning-based approach more competitive.

## Future Work Points

Use some of these in Discussion or Conclusion:

- Increase dataset size and class balance.
- Add color-shift-specific preprocessing branches.
- Optimize preprocessing with GPU acceleration or vectorized code.
- Reduce controller overhead.
- Train the controller with more validation images.
- Use branch labels based on object-level localization quality, not only
  confidence or aggregate score.
- Test on a larger real-world dataset with more severe visual variation.

