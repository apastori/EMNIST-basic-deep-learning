"""Tests for per-member resume checkpoint save/load."""

from pathlib import Path

import numpy as np

from mnistnn.member_nn_config import MemberNNConfig
from mnistnn.member_neural_network import MemberNeuralNetwork
from mnistnn.train_mnist import (
    _load_training_checkpoint,
    _save_training_checkpoint,
)


def _tiny_member_config() -> MemberNNConfig:
    """Return a small member recipe suitable for unit tests."""
    return MemberNNConfig(
        hidden_sizes=(8, 4),
        dropout_rates=(0.0, 0.0),
        learning_rate=0.01,
        weight_decay=1e-4,
        epochs=3,
        label_smoothing=0.0,
        max_shift=1,
        max_rotation_degrees=5.0,
        augment_probability=0.5,
        elastic_alpha=10.0,
        elastic_sigma=3.0,
        elastic_probability=0.0,
        seed=42,
    )


def test_training_checkpoint_round_trip(tmp_path: Path) -> None:
    """Save and load restores weights, velocities, metadata, and RNG."""
    config: MemberNNConfig = _tiny_member_config()
    source: MemberNeuralNetwork = MemberNeuralNetwork(config)
    rng: np.random.Generator = np.random.default_rng(7)

    batch: np.ndarray = rng.normal(size=(4, 784))
    targets: np.ndarray = np.eye(47, dtype=np.float64)[
        rng.integers(0, 47, size=4)
    ]
    source.train_step(batch, targets, learning_rate=0.01, momentum=0.9)

    weight_velocities: list[np.ndarray] | None
    bias_velocities: list[np.ndarray] | None
    weight_velocities, bias_velocities = source.get_optimizer_velocities()
    assert weight_velocities is not None
    assert bias_velocities is not None

    # Park RNG after a few draws, then capture the next values for comparison.
    _ = rng.integers(0, 1000, size=5)
    expected_next: np.ndarray = rng.integers(0, 1000, size=3)

    rng_to_save: np.random.Generator = np.random.default_rng(7)
    _ = rng_to_save.normal(size=(4, 784))
    _ = rng_to_save.integers(0, 47, size=4)
    _ = rng_to_save.integers(0, 1000, size=5)

    checkpoint_path: Path = tmp_path / 'member_1_checkpoint.npz'
    _save_training_checkpoint(
        source,
        checkpoint_path,
        last_completed_epoch=2,
        current_learning_rate=0.0125,
        best_accuracy=0.87,
        best_epoch=1,
        rng=rng_to_save,
    )

    destination: MemberNeuralNetwork = MemberNeuralNetwork(config)
    restored = _load_training_checkpoint(destination, checkpoint_path)

    assert restored['last_completed_epoch'] == 2
    assert restored['current_learning_rate'] == 0.0125
    assert restored['best_accuracy'] == 0.87
    assert restored['best_epoch'] == 1
    assert np.array_equal(
        restored['rng'].integers(0, 1000, size=3), expected_next
    )

    for source_layer, dest_layer in zip(source.layers, destination.layers):
        source_weights, source_bias = source_layer.get_params()
        dest_weights, dest_bias = dest_layer.get_params()
        assert np.allclose(source_weights, dest_weights)
        assert np.allclose(source_bias, dest_bias)

    dest_weight_velocities: list[np.ndarray] | None
    dest_bias_velocities: list[np.ndarray] | None
    dest_weight_velocities, dest_bias_velocities = (
        destination.get_optimizer_velocities()
    )
    assert dest_weight_velocities is not None
    assert dest_bias_velocities is not None
    for index in range(len(weight_velocities)):
        assert np.allclose(
            weight_velocities[index], dest_weight_velocities[index]
        )
        assert np.allclose(
            bias_velocities[index], dest_bias_velocities[index]
        )
