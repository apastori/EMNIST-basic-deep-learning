"""Provide character-safe image augmentation helpers for 28x28 EMNIST batches."""

from __future__ import annotations

import numpy as np
from PIL import Image

MAX_SHIFT_PIXELS: int = 2
MAX_ROTATION_DEGREES: float = 8.0
AUGMENT_FILL_VALUE: float = -0.5
AUGMENT_PROBABILITY: float = 0.5
DEFAULT_ELASTIC_ALPHA: float = 34.0
DEFAULT_ELASTIC_SIGMA: float = 5.0
MAX_DESKEW_SHEAR: float = 0.7


def _shift_image(
    image: np.ndarray, shift_y: int, shift_x: int, fill_value: float
) -> np.ndarray:
    """Translate one 28x28 image, filling empty borders with ``fill_value``."""
    height: int
    width: int
    height, width = image.shape
    shifted: np.ndarray = np.full(
        (height, width), fill_value, dtype=image.dtype
    )
    src_y_start: int = max(0, -shift_y)
    src_y_end: int = min(height, height - shift_y)
    src_x_start: int = max(0, -shift_x)
    src_x_end: int = min(width, width - shift_x)
    dst_y_start: int = max(0, shift_y)
    dst_y_end: int = min(height, height + shift_y)
    dst_x_start: int = max(0, shift_x)
    dst_x_end: int = min(width, width + shift_x)
    shifted[dst_y_start:dst_y_end, dst_x_start:dst_x_end] = image[
        src_y_start:src_y_end, src_x_start:src_x_end
    ]
    return shifted


def _rotate_image(
    image: np.ndarray, angle_degrees: float, fill_value: float
) -> np.ndarray:
    """Rotate one 28x28 image with bilinear resampling around its center."""
    # Map mean-centered pixels [-0.5, 0.5] to [0, 255] for Pillow, then back.
    scaled: np.ndarray = np.clip((image + 0.5) * 255.0, 0.0, 255.0)
    pil_image: Image.Image = Image.fromarray(scaled.astype(np.uint8), mode='L')
    fill_uint8: int = int(np.clip((fill_value + 0.5) * 255.0, 0.0, 255.0))
    rotated: Image.Image = pil_image.rotate(
        angle_degrees,
        resample=Image.Resampling.BILINEAR,
        fillcolor=fill_uint8,
    )
    rotated_array: np.ndarray = np.asarray(rotated, dtype=np.float64)
    return rotated_array / 255.0 - 0.5


def _sample_bilinear(
    image: np.ndarray,
    source_y: np.ndarray,
    source_x: np.ndarray,
    fill_value: float,
) -> np.ndarray:
    """Resample ``image`` at floating ``(source_y, source_x)`` coordinates."""
    height: int
    width: int
    height, width = image.shape
    output: np.ndarray = np.zeros((height, width), dtype=np.float64)

    y0: np.ndarray = np.floor(source_y).astype(np.int64)
    x0: np.ndarray = np.floor(source_x).astype(np.int64)
    y1: np.ndarray = y0 + 1
    x1: np.ndarray = x0 + 1
    wy: np.ndarray = source_y - y0.astype(np.float64)
    wx: np.ndarray = source_x - x0.astype(np.float64)

    corners: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...] = (
        (y0, x0, (1.0 - wy) * (1.0 - wx)),
        (y0, x1, (1.0 - wy) * wx),
        (y1, x0, wy * (1.0 - wx)),
        (y1, x1, wy * wx),
    )
    for corner_y, corner_x, corner_weight in corners:
        valid: np.ndarray = (
            (corner_y >= 0)
            & (corner_y < height)
            & (corner_x >= 0)
            & (corner_x < width)
        )
        values: np.ndarray = np.full(
            corner_y.shape, fill_value, dtype=np.float64
        )
        if np.any(valid):
            values[valid] = image[corner_y[valid], corner_x[valid]]
        output += values * corner_weight
    return output


def _deskew_image(
    image: np.ndarray, fill_value: float = AUGMENT_FILL_VALUE
) -> np.ndarray:
    """Deskew one 28x28 image using second-order central moments."""
    height: int
    width: int
    height, width = image.shape
    mass: np.ndarray = np.clip(image - fill_value, 0.0, None)
    total_mass: float = float(np.sum(mass))
    if total_mass <= 1e-8:
        return image.copy()

    grid_y: np.ndarray
    grid_x: np.ndarray
    grid_y, grid_x = np.mgrid[0:height, 0:width]
    center_y: float = float(np.sum(grid_y * mass) / total_mass)
    center_x: float = float(np.sum(grid_x * mass) / total_mass)
    delta_y: np.ndarray = grid_y.astype(np.float64) - center_y
    delta_x: np.ndarray = grid_x.astype(np.float64) - center_x
    mu11: float = float(np.sum(delta_x * delta_y * mass) / total_mass)
    mu02: float = float(np.sum(delta_y * delta_y * mass) / total_mass)
    if abs(mu02) <= 1e-8:
        return image.copy()

    shear: float = float(np.clip(mu11 / mu02, -MAX_DESKEW_SHEAR, MAX_DESKEW_SHEAR))
    if abs(shear) <= 1e-8:
        return image.copy()

    # Map output pixel (y, x) to source (y, x - shear * (y - center_y)).
    source_y: np.ndarray = grid_y.astype(np.float64)
    source_x: np.ndarray = grid_x.astype(np.float64) - shear * (
        grid_y.astype(np.float64) - center_y
    )
    return _sample_bilinear(image, source_y, source_x, fill_value)


def _gaussian_kernel_1d(sigma: float) -> np.ndarray:
    """Return a normalized 1D Gaussian kernel for sigma > 0."""
    if sigma <= 0.0:
        raise ValueError('sigma must be greater than zero')
    radius: int = max(1, int(np.ceil(3.0 * sigma)))
    offsets: np.ndarray = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel: np.ndarray = np.exp(-(offsets * offsets) / (2.0 * sigma * sigma))
    kernel /= np.sum(kernel)
    return kernel


def _convolve_separable(field: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply a separable 1D convolution along rows then columns."""
    pad: int = len(kernel) // 2
    padded_rows: np.ndarray = np.pad(field, ((0, 0), (pad, pad)), mode='reflect')
    blurred_rows: np.ndarray = np.apply_along_axis(
        lambda row: np.convolve(row, kernel, mode='valid'), 1, padded_rows
    )
    padded_cols: np.ndarray = np.pad(
        blurred_rows, ((pad, pad), (0, 0)), mode='reflect'
    )
    return np.apply_along_axis(
        lambda col: np.convolve(col, kernel, mode='valid'), 0, padded_cols
    )


def _elastic_distort_image(
    image: np.ndarray,
    rng: np.random.Generator,
    alpha: float,
    sigma: float,
    fill_value: float,
) -> np.ndarray:
    """Apply Simard-style elastic distortion to one 28x28 image."""
    height: int
    width: int
    height, width = image.shape
    dx: np.ndarray = rng.uniform(-1.0, 1.0, size=(height, width))
    dy: np.ndarray = rng.uniform(-1.0, 1.0, size=(height, width))
    kernel: np.ndarray = _gaussian_kernel_1d(sigma)
    dx = _convolve_separable(dx, kernel) * alpha
    dy = _convolve_separable(dy, kernel) * alpha

    grid_y: np.ndarray
    grid_x: np.ndarray
    grid_y, grid_x = np.mgrid[0:height, 0:width]
    source_y: np.ndarray = grid_y.astype(np.float64) + dy
    source_x: np.ndarray = grid_x.astype(np.float64) + dx
    return _sample_bilinear(image, source_y, source_x, fill_value)


def deskew_images(
    images: np.ndarray,
    fill_value: float = AUGMENT_FILL_VALUE,
) -> np.ndarray:
    """Deskew a batch of flattened 28x28 images (train and eval)."""
    if images.ndim != 2 or images.shape[1] != 784:
        raise ValueError(
            f'Images to deskew must have shape (N, 784), got {images.shape}'
        )
    batch: np.ndarray = images.reshape(-1, 28, 28)
    deskewed_batch: np.ndarray = np.empty_like(batch)
    for index in range(len(batch)):
        deskewed_batch[index] = _deskew_image(batch[index], fill_value)
    return deskewed_batch.reshape(-1, 784)


def elastic_distort_images(
    images: np.ndarray,
    rng: np.random.Generator,
    alpha: float = DEFAULT_ELASTIC_ALPHA,
    sigma: float = DEFAULT_ELASTIC_SIGMA,
    fill_value: float = AUGMENT_FILL_VALUE,
    elastic_probability: float = AUGMENT_PROBABILITY,
) -> np.ndarray:
    """Apply random elastic distortion to each image with given probability."""
    if images.ndim != 2 or images.shape[1] != 784:
        raise ValueError(
            f'Images to distort must have shape (N, 784), got {images.shape}'
        )
    if alpha < 0.0:
        raise ValueError('alpha must be non-negative')
    if sigma <= 0.0:
        raise ValueError('sigma must be greater than zero')
    if elastic_probability < 0.0 or elastic_probability > 1.0:
        raise ValueError('elastic_probability must be in the range [0, 1]')

    batch: np.ndarray = images.reshape(-1, 28, 28).copy()
    for index in range(len(batch)):
        if rng.random() < elastic_probability:
            batch[index] = _elastic_distort_image(
                batch[index], rng, alpha, sigma, fill_value
            )
    return batch.reshape(-1, 784)


def shift_images(
    images: np.ndarray,
    shift_y: int,
    shift_x: int,
    fill_value: float = AUGMENT_FILL_VALUE,
) -> np.ndarray:
    """Translate a batch of flattened 28x28 images by ``(shift_y, shift_x)``."""
    if images.ndim != 2 or images.shape[1] != 784:
        raise ValueError(
            f'Images to shift must have shape (N, 784), got {images.shape}'
        )
    if shift_y == 0 and shift_x == 0:
        return images.copy()

    batch: np.ndarray = images.reshape(-1, 28, 28)
    shifted_batch: np.ndarray = np.empty_like(batch)
    for index in range(len(batch)):
        shifted_batch[index] = _shift_image(
            batch[index], shift_y, shift_x, fill_value
        )
    return shifted_batch.reshape(-1, 784)


def rotate_images(
    images: np.ndarray,
    angle_degrees: float,
    fill_value: float = AUGMENT_FILL_VALUE,
) -> np.ndarray:
    """Rotate a batch of flattened 28x28 images by ``angle_degrees``."""
    if images.ndim != 2 or images.shape[1] != 784:
        raise ValueError(
            f'Images to rotate must have shape (N, 784), got {images.shape}'
        )
    if abs(angle_degrees) <= 1e-8:
        return images.copy()

    batch: np.ndarray = images.reshape(-1, 28, 28)
    rotated_batch: np.ndarray = np.empty_like(batch)
    for index in range(len(batch)):
        rotated_batch[index] = _rotate_image(
            batch[index], angle_degrees, fill_value
        )
    return rotated_batch.reshape(-1, 784)


def random_shift_and_rotate(
    images: np.ndarray,
    rng: np.random.Generator,
    max_shift: int = MAX_SHIFT_PIXELS,
    max_rotation_degrees: float = MAX_ROTATION_DEGREES,
    fill_value: float = AUGMENT_FILL_VALUE,
    augment_probability: float = AUGMENT_PROBABILITY,
) -> np.ndarray:
    """Apply random ±shift and ±rotation to each flattened EMNIST image.

    Each transform is applied independently with probability
    ``augment_probability``. Intended for training batches only. Images must
    already be normalized to approximately ``[-0.5, 0.5]``.
    """
    if images.ndim != 2 or images.shape[1] != 784:
        raise ValueError(
            f'Images to augment must have shape (N, 784), got {images.shape}'
        )
    if max_shift < 0:
        raise ValueError('max_shift must be non-negative')
    if max_rotation_degrees < 0.0:
        raise ValueError('max_rotation_degrees must be non-negative')
    if augment_probability < 0.0 or augment_probability > 1.0:
        raise ValueError('augment_probability must be in the range [0, 1]')

    batch: np.ndarray = images.reshape(-1, 28, 28).copy()
    for index in range(len(batch)):
        augmented: np.ndarray = batch[index]
        if rng.random() < augment_probability:
            shift_y: int = int(rng.integers(-max_shift, max_shift + 1))
            shift_x: int = int(rng.integers(-max_shift, max_shift + 1))
            if shift_y != 0 or shift_x != 0:
                augmented = _shift_image(
                    augmented, shift_y, shift_x, fill_value
                )
        if rng.random() < augment_probability:
            angle: float = float(
                rng.uniform(-max_rotation_degrees, max_rotation_degrees)
            )
            if abs(angle) > 1e-8:
                augmented = _rotate_image(augmented, angle, fill_value)
        batch[index] = augmented
    return batch.reshape(-1, 784)
