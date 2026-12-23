"""Tests for ensemble TTA and vote weight helpers."""

import numpy as np

from mnistnn.ensemble import (
    ROTATION_VIEWS_DEGREES,
    SHIFT_VIEWS,
    TTA_VIEW_COUNT,
    _normalize_member_weights,
)
from mnistnn.utils.images import rotate_images, shift_images


def test_tta_view_count_matches_shift_and_rotation_views() -> None:
    """TTA must use 13 shift views plus 4 rotation views."""
    assert len(SHIFT_VIEWS) == 13
    assert len(ROTATION_VIEWS_DEGREES) == 4
    assert TTA_VIEW_COUNT == 17
    assert (0, 0) in SHIFT_VIEWS
    assert (-2, 0) in SHIFT_VIEWS
    assert (0, 2) in SHIFT_VIEWS


def test_normalize_member_weights_sums_to_one() -> None:
    """Positive accuracies become weights that sum to 1."""
    weights: list[float] = _normalize_member_weights([0.9, 0.8, 0.7])
    assert len(weights) == 3
    assert abs(sum(weights) - 1.0) < 1e-12
    assert weights[0] > weights[1] > weights[2]


def test_normalize_member_weights_zero_total_is_uniform() -> None:
    """All-zero accuracies fall back to a uniform vote."""
    weights: list[float] = _normalize_member_weights([0.0, 0.0])
    assert weights == [0.5, 0.5]


def test_rotate_images_identity_angle_returns_copy() -> None:
    """Zero rotation must preserve values."""
    images: np.ndarray = np.zeros((2, 784), dtype=np.float64)
    images[0, 100] = 0.25
    rotated: np.ndarray = rotate_images(images, 0.0)
    assert rotated is not images
    assert np.allclose(rotated, images)


def test_shift_and_rotate_helpers_accept_batch_shape() -> None:
    """Batch helpers must accept flattened EMNIST batches."""
    images: np.ndarray = np.full((3, 784), -0.5, dtype=np.float64)
    shifted: np.ndarray = shift_images(images, 1, 0)
    rotated: np.ndarray = rotate_images(images, 4.0)
    assert shifted.shape == (3, 784)
    assert rotated.shape == (3, 784)
