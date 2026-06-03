from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

try:
    import cv2
    import numpy as np
except ImportError as exc:  # pragma: no cover - exercised only when the environment is incomplete.
    cv2 = None
    np = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


Array = Any
BranchFunction = Callable[[Array], Array]

BRANCH_ALIASES = {
    "raw": "raw",
    "none": "raw",
    "clahe": "clahe",
    "gaussian": "gaussian_denoise",
    "gaussian_denoise": "gaussian_denoise",
    "denoise": "gaussian_denoise",
    "median": "median_denoise",
    "median_denoise": "median_denoise",
    "bilateral": "bilateral_filter",
    "bilateral_filter": "bilateral_filter",
    "gamma": "gamma_correction",
    "gamma_correction": "gamma_correction",
    "sharpen": "sharpening",
    "sharpening": "sharpening",
    "unsharp": "sharpening",
    "low_light": "low_light_enhancement",
    "low_light_enhancement": "low_light_enhancement",
}


def _require_cv2() -> None:
    if cv2 is None or np is None:
        raise RuntimeError(
            "OpenCV and NumPy are required for preprocessing. "
            "Install opencv-python and numpy in the project environment."
        ) from _IMPORT_ERROR


def _as_uint8_bgr(image: Array) -> Array:
    _require_cv2()
    if image is None:
        raise ValueError("image must not be None")
    if not hasattr(image, "ndim"):
        raise TypeError("image must be a NumPy array")
    if image.ndim not in (2, 3):
        raise ValueError(f"expected 2D grayscale or 3D BGR image, got shape {image.shape}")

    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 1:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] != 3:
        raise ValueError(f"expected 3 channels, got shape {image.shape}")
    return image


def read_image(path: str | Path) -> Array:
    """Read an image from disk as an OpenCV BGR uint8 array."""
    _require_cv2()
    image_path = Path(path)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return image


def write_image(path: str | Path, image: Array) -> None:
    """Write an OpenCV BGR image to disk."""
    _require_cv2()
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(output_path), _as_uint8_bgr(image))
    if not ok:
        raise IOError(f"Could not write image: {output_path}")


def raw(image: Array) -> Array:
    """Return the input image unchanged except for dtype/channel normalization."""
    return _as_uint8_bgr(image).copy()


def clahe(image: Array, clip_limit: float = 2.0, tile_grid_size: tuple[int, int] = (8, 8)) -> Array:
    """Apply CLAHE to the luminance channel in LAB color space."""
    image = _as_uint8_bgr(image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    enhancer = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    enhanced_l = enhancer.apply(l_channel)
    enhanced_lab = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)


def gaussian_denoise(image: Array, kernel_size: int = 5, sigma: float = 0.0) -> Array:
    """Reduce fine noise with Gaussian smoothing."""
    image = _as_uint8_bgr(image)
    kernel_size = _odd_kernel(kernel_size, minimum=3)
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)


def median_denoise(image: Array, kernel_size: int = 5) -> Array:
    """Reduce salt-and-pepper style noise with median filtering."""
    image = _as_uint8_bgr(image)
    kernel_size = _odd_kernel(kernel_size, minimum=3)
    return cv2.medianBlur(image, kernel_size)


def bilateral_filter(
    image: Array,
    diameter: int = 7,
    sigma_color: float = 55.0,
    sigma_space: float = 55.0,
) -> Array:
    """Denoise while preserving edges with bilateral filtering."""
    image = _as_uint8_bgr(image)
    diameter = max(1, int(diameter))
    return cv2.bilateralFilter(image, diameter, sigma_color, sigma_space)


def gamma_correction(image: Array, gamma: float = 0.8) -> Array:
    """Apply gamma correction; values below 1.0 brighten dark images."""
    image = _as_uint8_bgr(image)
    if gamma <= 0:
        raise ValueError("gamma must be greater than 0")
    lookup = np.array([((index / 255.0) ** gamma) * 255 for index in range(256)], dtype=np.uint8)
    return cv2.LUT(image, lookup)


def sharpening(image: Array, amount: float = 1.5, radius: int = 5, threshold: int = 0) -> Array:
    """Apply unsharp masking to emphasize edges."""
    image = _as_uint8_bgr(image)
    radius = _odd_kernel(radius, minimum=3)
    blurred = cv2.GaussianBlur(image, (radius, radius), 0)
    sharpened = cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)
    if threshold <= 0:
        return sharpened

    low_contrast_mask = np.absolute(image.astype(np.int16) - blurred.astype(np.int16)) < threshold
    return np.where(low_contrast_mask, image, sharpened).astype(np.uint8)


def low_light_enhancement(
    image: Array,
    gamma: float = 0.6,
    clip_limit: float = 2.5,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> Array:
    """Brighten low-light images with gamma correction followed by luminance CLAHE."""
    brightened = gamma_correction(image, gamma=gamma)
    return clahe(brightened, clip_limit=clip_limit, tile_grid_size=tile_grid_size)


PREPROCESSING_BRANCHES: dict[str, BranchFunction] = {
    "raw": raw,
    "clahe": clahe,
    "gaussian_denoise": gaussian_denoise,
    "median_denoise": median_denoise,
    "bilateral_filter": bilateral_filter,
    "gamma_correction": gamma_correction,
    "sharpening": sharpening,
    "low_light_enhancement": low_light_enhancement,
}


def available_branches() -> tuple[str, ...]:
    """Return canonical preprocessing branch names."""
    return tuple(PREPROCESSING_BRANCHES)


def canonical_branch_name(branch: str) -> str:
    key = branch.strip().lower().replace("-", "_")
    if key not in BRANCH_ALIASES:
        valid = ", ".join(available_branches())
        raise ValueError(f"Unknown preprocessing branch '{branch}'. Valid branches: {valid}")
    return BRANCH_ALIASES[key]


def apply_preprocessing(image: Array, branch: str, **kwargs: Any) -> Array:
    """Apply one preprocessing branch to an image and return a new image array."""
    canonical_name = canonical_branch_name(branch)
    return PREPROCESSING_BRANCHES[canonical_name](image, **kwargs)


def _odd_kernel(value: int, minimum: int = 3) -> int:
    kernel = max(minimum, int(value))
    if kernel % 2 == 0:
        kernel += 1
    return kernel


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Apply one image preprocessing branch.")
    parser.add_argument("--input", required=True, type=Path, help="Input image path.")
    parser.add_argument("--output", required=True, type=Path, help="Output image path.")
    parser.add_argument("--branch", required=True, choices=available_branches(), help="Preprocessing branch.")
    parser.add_argument("--gamma", type=float, default=None, help="Gamma value for gamma-based branches.")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    image = read_image(args.input)
    kwargs: dict[str, Any] = {}
    if args.gamma is not None:
        if args.branch not in {"gamma_correction", "low_light_enhancement"}:
            raise ValueError("--gamma is only valid for gamma_correction and low_light_enhancement")
        kwargs["gamma"] = args.gamma
    output = apply_preprocessing(image, args.branch, **kwargs)
    write_image(args.output, output)


if __name__ == "__main__":
    main()
