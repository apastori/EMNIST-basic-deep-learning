"""Train and evaluate an ensemble of EMNIST MLP members."""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

import numpy as np

from mnistnn.member_nn_config import ENSEMBLE_MEMBERS, member_nn_config
from mnistnn.member_neural_network import MemberNeuralNetwork
from mnistnn.train_mnist import (
    _normalize_and_deskew_images,
    load_emnist_arrays,
    train_mnist,
)
from mnistnn.utils.images import rotate_images, shift_images

logger = logging.getLogger(__name__)

# EMNIST Balanced mapping: digits, uppercase, then 11 distinct lowercase letters.
EMNIST_BALANCED_CHARS: str = (
    '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt'
)
MODELS_DIR: Path = Path(__file__).resolve().parents[2] / 'models'
DEFAULT_MEMBERS: int = len(ENSEMBLE_MEMBERS)
EVAL_BATCH_SIZE: int = 256
VAL_SLICE_SIZE: int = 5000
VAL_SLICE_SEED: int = 0
SNAPSHOT_COUNT: int = 3

# 3x3 neighborhood plus cardinal ±2 shifts (13 views, includes identity).
SHIFT_VIEWS: tuple[tuple[int, int], ...] = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 0),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
    (-2, 0),
    (2, 0),
    (0, -2),
    (0, 2),
)
# Rotation-only views applied to the unshifted image.
ROTATION_VIEWS_DEGREES: tuple[float, ...] = (-8.0, -4.0, 4.0, 8.0)
TTA_VIEW_COUNT: int = len(SHIFT_VIEWS) + len(ROTATION_VIEWS_DEGREES)


def _member_weight_path(member_number: int) -> Path:
    """Return the final weight-file path for one ensemble member (1-based)."""
    return Path(MODELS_DIR, f'member_{member_number}.npz')


def _member_snap_path(member_number: int, snap_index: int) -> Path:
    """Return one snapshot path (snap_index is 1-based)."""
    return Path(MODELS_DIR, f'member_{member_number}_snap_{snap_index}.npz')


def _member_snap_paths(member_number: int) -> list[Path]:
    """Return existing snapshot paths for a member, else the final weights file."""
    snap_paths: list[Path] = []
    for snap_index in range(1, SNAPSHOT_COUNT + 1):
        snap_path: Path = _member_snap_path(member_number, snap_index)
        if snap_path.exists():
            snap_paths.append(snap_path)
    if len(snap_paths) > 0:
        return snap_paths
    final_path: Path = _member_weight_path(member_number)
    if final_path.exists():
        return [final_path]
    return []


def _class_char(label: int) -> str:
    """Map a class index to its Balanced EMNIST character."""
    num_classes: int = len(EMNIST_BALANCED_CHARS)
    label_is_valid: bool = (label >= 0) and (label < num_classes)
    if label_is_valid:
        return EMNIST_BALANCED_CHARS[label]
    return str(label)


def _predict_proba_normalized(
    network: MemberNeuralNetwork, images: np.ndarray, batch_size: int
) -> np.ndarray:
    """Return class probabilities for already-normalized flattened images."""
    probabilities: list[np.ndarray] = []
    for start in range(0, len(images), batch_size):
        batch: np.ndarray = images[start : start + batch_size]
        probabilities.append(network.predict_proba(batch))
    return np.concatenate(probabilities, axis=0)


def _predict_proba_batches(
    network: MemberNeuralNetwork, images: np.ndarray, batch_size: int
) -> np.ndarray:
    """Return class probabilities for a raw flattened image array."""
    return _predict_proba_normalized(
        network, _normalize_and_deskew_images(images), batch_size
    )


def _predict_proba_with_tta(
    network: MemberNeuralNetwork, images: np.ndarray, batch_size: int
) -> np.ndarray:
    """Average probabilities over expanded shift and rotation TTA views."""
    normalized: np.ndarray = _normalize_and_deskew_images(images)
    accumulated: np.ndarray | None = None
    view_count: int = 0

    for shift_y, shift_x in SHIFT_VIEWS:
        shifted: np.ndarray = shift_images(normalized, shift_y, shift_x)
        view_probs: np.ndarray = _predict_proba_normalized(
            network, shifted, batch_size
        )
        if accumulated is None:
            accumulated = view_probs
        else:
            accumulated = np.add(accumulated, view_probs)
        view_count += 1

    for angle_degrees in ROTATION_VIEWS_DEGREES:
        rotated: np.ndarray = rotate_images(normalized, angle_degrees)
        view_probs = _predict_proba_normalized(network, rotated, batch_size)
        if accumulated is None:
            accumulated = view_probs
        else:
            accumulated = np.add(accumulated, view_probs)
        view_count += 1

    if accumulated is None or view_count == 0:
        raise RuntimeError('No TTA views were evaluated.')
    return accumulated / float(view_count)


def _validation_indices(train_size: int) -> np.ndarray:
    """Return a deterministic validation index slice from the training set."""
    if train_size <= 0:
        raise ValueError('train_size must be greater than zero')
    slice_size: int = min(VAL_SLICE_SIZE, train_size)
    rng: np.random.Generator = np.random.default_rng(VAL_SLICE_SEED)
    permutation: np.ndarray = rng.permutation(train_size)
    return permutation[:slice_size]


def _normalize_member_weights(accuracies: list[float]) -> list[float]:
    """Convert non-negative accuracies into weights that sum to 1."""
    if len(accuracies) == 0:
        raise ValueError('accuracies must not be empty')
    total: float = float(sum(accuracies))
    if total <= 0.0:
        uniform: float = 1.0 / float(len(accuracies))
        return [uniform for _ in accuracies]
    weights: list[float] = []
    for accuracy in accuracies:
        weights.append(float(accuracy) / total)
    return weights


def _weighted_mean_probs(
    member_probs: list[np.ndarray], weights: list[float]
) -> np.ndarray:
    """Return the weight-averaged probability matrix across members."""
    if len(member_probs) == 0:
        raise ValueError('member_probs must not be empty')
    if len(member_probs) != len(weights):
        raise ValueError('member_probs and weights must have the same length')
    accumulated: np.ndarray = weights[0] * member_probs[0]
    for index in range(1, len(member_probs)):
        accumulated = np.add(accumulated, weights[index] * member_probs[index])
    return accumulated


def evaluate_ensemble(
    member_numbers: list[int] | None = None,
    batch_size: int = EVAL_BATCH_SIZE,
) -> float:
    """Evaluate registry members and their averaged predictions on the test set."""
    numbers: list[int]
    if member_numbers is None:
        numbers = list(range(1, len(ENSEMBLE_MEMBERS) + 1))
    else:
        numbers = member_numbers
    if not numbers:
        raise ValueError('member_numbers must not be empty')

    train_images: np.ndarray
    train_labels: np.ndarray
    test_images: np.ndarray
    test_labels: np.ndarray
    (
        train_images,
        train_labels,
        test_images,
        test_labels,
    ) = load_emnist_arrays()

    val_indices: np.ndarray = _validation_indices(len(train_images))
    val_images: np.ndarray = train_images[val_indices]
    val_labels: np.ndarray = train_labels[val_indices]

    per_member_plain: list[list[np.ndarray]] = []
    per_member_tta: list[list[np.ndarray]] = []
    member_val_accuracies: list[float] = []

    for member_number in numbers:
        selected_member_nn_config = member_nn_config(member_number)
        weight_paths: list[Path] = _member_snap_paths(member_number)
        if len(weight_paths) == 0:
            raise FileNotFoundError(
                f'No weights found for ensemble member {member_number}'
            )

        member_plain: list[np.ndarray] = []
        member_tta: list[np.ndarray] = []
        for weight_path in weight_paths:
            network: MemberNeuralNetwork = MemberNeuralNetwork(
                selected_member_nn_config
            )
            network.load_weights(weight_path)
            member_plain.append(
                _predict_proba_batches(network, test_images, batch_size)
            )
            member_tta.append(
                _predict_proba_with_tta(network, test_images, batch_size)
            )

        val_network: MemberNeuralNetwork = MemberNeuralNetwork(
            selected_member_nn_config
        )
        val_network.load_weights(weight_paths[-1])
        val_probs: np.ndarray = _predict_proba_batches(
            val_network, val_images, batch_size
        )
        val_accuracy: float = float(
            np.mean(np.argmax(val_probs, axis=1) == val_labels)
        )
        member_val_accuracies.append(val_accuracy)
        per_member_plain.append(member_plain)
        per_member_tta.append(member_tta)

        test_accuracy: float = float(
            np.mean(np.argmax(member_plain[-1], axis=1) == test_labels)
        )
        logger.info(
            'Member %d accuracy: %.2f%% (%s) hidden=%s snaps=%d val=%.2f%%',
            member_number,
            test_accuracy * 100,
            weight_paths[-1].name,
            selected_member_nn_config.hidden_sizes,
            len(weight_paths),
            val_accuracy * 100,
        )

    member_weights: list[float] = _normalize_member_weights(
        member_val_accuracies
    )

    voter_probs: list[np.ndarray] = []
    voter_tta_probs: list[np.ndarray] = []
    voter_weights: list[float] = []
    for member_index, member_number in enumerate(numbers):
        num_snaps: int = len(per_member_plain[member_index])
        share: float = member_weights[member_index] / float(num_snaps)
        logger.info(
            'Member %d vote weight: %.4f (val accuracy %.2f%%, %d snap voters)',
            member_number,
            member_weights[member_index],
            member_val_accuracies[member_index] * 100,
            num_snaps,
        )
        for snap_index in range(num_snaps):
            voter_probs.append(per_member_plain[member_index][snap_index])
            voter_tta_probs.append(per_member_tta[member_index][snap_index])
            voter_weights.append(share)

    running_probs: list[np.ndarray] = []
    running_weights: list[float] = []
    voter_offset: int = 0
    for member_index in range(len(numbers)):
        num_snaps = len(per_member_plain[member_index])
        for snap_offset in range(num_snaps):
            running_probs.append(voter_probs[voter_offset + snap_offset])
            running_weights.append(voter_weights[voter_offset + snap_offset])
        voter_offset += num_snaps
        prefix_total: float = float(sum(running_weights))
        prefix_weights: list[float] = [
            weight / prefix_total for weight in running_weights
        ]
        averaged: np.ndarray = _weighted_mean_probs(
            running_probs, prefix_weights
        )
        accuracy: float = float(
            np.mean(np.argmax(averaged, axis=1) == test_labels)
        )
        logger.info(
            'Ensemble accuracy without TTA (%d members): %.2f%%',
            member_index + 1,
            accuracy * 100,
        )

    ensemble_tta_probs: np.ndarray = _weighted_mean_probs(
        voter_tta_probs, voter_weights
    )
    ensemble_predictions: np.ndarray = np.argmax(ensemble_tta_probs, axis=1)
    headline_accuracy: float = float(
        np.mean(ensemble_predictions == test_labels)
    )
    logger.info(
        'Ensemble accuracy with TTA (%d members, %d views): %.2f%%',
        len(numbers),
        TTA_VIEW_COUNT,
        headline_accuracy * 100,
    )

    confusion_counts: Counter[tuple[int, int]] = Counter()
    num_examples: int = len(test_labels)
    if len(ensemble_predictions) != num_examples:
        raise ValueError(
            'test_labels and ensemble_predictions must have the same length'
        )
    for index in range(num_examples):
        true_label: int = int(test_labels[index])
        predicted_label: int = int(ensemble_predictions[index])
        if true_label != predicted_label:
            confusion_counts[(true_label, predicted_label)] += 1

    logger.info('Top 15 confused true/predicted pairs:')
    top_confusions: list[tuple[tuple[int, int], int]] = (
        confusion_counts.most_common(15)
    )
    for confusion_entry in top_confusions:
        label_pair: tuple[int, int] = confusion_entry[0]
        count: int = confusion_entry[1]
        true_label = label_pair[0]
        predicted_label = label_pair[1]
        logger.info(
            '  %s -> %s: %d',
            _class_char(true_label),
            _class_char(predicted_label),
            count,
        )
    return headline_accuracy


def train_ensemble(
    members: int = DEFAULT_MEMBERS,
    visualize: bool = True,
) -> float:
    """Train missing ensemble members from the registry, then evaluate."""
    if members <= 0:
        raise ValueError('members must be greater than zero')
    if members > len(ENSEMBLE_MEMBERS):
        raise ValueError(
            f'members cannot exceed {len(ENSEMBLE_MEMBERS)} registered recipes'
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    member_numbers: list[int] = []
    trained_in_session: bool = False

    for member_number in range(1, members + 1):
        member_numbers.append(member_number)
        weight_path: Path = _member_weight_path(member_number)
        if weight_path.exists():
            logger.info(
                'Skipping member %d; weights already exist at %s',
                member_number,
                weight_path,
            )
            continue

        selected_member_nn_config = member_nn_config(member_number)
        show_plots: bool = visualize and not trained_in_session
        logger.info(
            'Training ensemble member %d/%d with seed=%d hidden=%s',
            member_number,
            members,
            selected_member_nn_config.seed,
            selected_member_nn_config.hidden_sizes,
        )
        network: MemberNeuralNetwork = train_mnist(
            member_nn_config=selected_member_nn_config,
            visualize=show_plots,
            append_logs=True,
            snapshot_dir=MODELS_DIR,
            snapshot_member_number=member_number,
            snapshot_count=SNAPSHOT_COUNT,
        )
        network.save_weights(weight_path)
        trained_in_session = True
        logger.info('Saved member %d weights to %s', member_number, weight_path)

    return evaluate_ensemble(member_numbers)


__all__ = [
    'ROTATION_VIEWS_DEGREES',
    'SHIFT_VIEWS',
    'TTA_VIEW_COUNT',
    'evaluate_ensemble',
    'train_ensemble',
    '_member_snap_paths',
    '_normalize_member_weights',
]
