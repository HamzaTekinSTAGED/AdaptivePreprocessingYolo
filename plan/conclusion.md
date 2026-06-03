# Conclusion and Future Work

## Role in Final Report

The conclusion should be short, clear, and consistent with the results. It
should not overclaim. It should say that adaptive preprocessing is promising but
not yet real-time in the current implementation.

Target length in final paper: about 0.25 to 0.35 page including future work.

## Key Claims

- The project implemented a complete local YOLOv8 adaptive preprocessing
  pipeline.
- The best validation mAP50-95 came from Rule-Based Adaptive preprocessing.
- Fixed denoising had the best mean robustness mAP50-95.
- Raw YOLO and augmentation were the only methods satisfying 30 FPS.
- Adaptive preprocessing is useful for analysis and robustness, but runtime
  optimization is required before deployment.

## Draft Conclusion

This project implemented and evaluated a complete adaptive preprocessing
pipeline for YOLOv8 object detection. The pipeline includes dataset inspection,
image condition analysis, fixed preprocessing, rule-based adaptive routing,
learning-based adaptive routing, YOLOv8n training, robustness testing, error
analysis, image quality analysis, runtime measurement, and report-ready output
generation. The rule-based adaptive method achieved the highest validation
mAP50-95 at 0.9508, while fixed denoising achieved the best average robustness
mAP50-95 at 0.9292 across degradation conditions.

The results show that adaptive preprocessing can slightly improve or match
detection performance, especially when degradation type and preprocessing branch
are aligned. However, the current adaptive methods do not satisfy the 30 FPS
real-time target because controller and preprocessing overhead dominate runtime.
Therefore, the main conclusion is that adaptive preprocessing is promising for
robustness but requires optimization before practical deployment.

Future work should expand the dataset, improve branch labels for the learned
controller, add color-shift-specific preprocessing branches, and accelerate
preprocessing through optimized or GPU-based implementations. A larger and more
diverse dataset would also make it possible to evaluate whether learning-based
routing can outperform transparent rule-based routing.

