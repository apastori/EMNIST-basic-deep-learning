"""Tests for deskew and elastic distortion helpers."""

import numpy as np

from mnistnn.utils.images import deskew_images, elastic_distort_images


def test_deskew_blank_image_unchanged() -> None:
    """A blank (fill-only) image should stay blank after deskew."""
    images: np.ndarray = np.full((1, 784), -0.5, dtype=np.float64)
    deskewed: np.ndarray = deskew_images(images)
    assert deskewed.shape == (1, 784)
    assert np.allclose(deskewed, images)


def test_deskew_preserves_batch_shape() -> None:
    """Deskew must keep the flattened EMNIST batch layout."""
    rng: np.random.Generator = np.random.default_rng(0)
    images: np.ndarray = rng.uniform(-0.5, 0.5, size=(4, 784))
    deskewed: np.ndarray = deskew_images(images)
    assert deskewed.shape == (4, 784)


def test_elastic_probability_zero_is_identity() -> None:
    """elastic_probability=0 must leave the batch unchanged."""
    rng: np.random.Generator = np.random.default_rng(1)
    images: np.ndarray = rng.uniform(-0.5, 0.5, size=(3, 784))
    distorted: np.ndarray = elastic_distort_images(
        images, rng, elastic_probability=0.0
    )
    assert np.allclose(distorted, images)


def test_elastic_changes_image_when_forced() -> None:
    """elastic_probability=1 should alter a non-blank glyph."""
    rng: np.random.Generator = np.random.default_rng(2)
    images: np.ndarray = np.full((1, 784), -0.5, dtype=np.float64)
    # Draw a vertical stroke so there is structure to warp.
    images[0].reshape(28, 28)[:, 13:15] = 0.5
    distorted: np.ndarray = elastic_distort_images(
        images,
        rng,
        alpha=34.0,
        sigma=5.0,
        elastic_probability=1.0,
    )
    assert distorted.shape == (1, 784)
    assert not np.allclose(distorted, images)
