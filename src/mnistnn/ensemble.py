"""Train and evaluate an ensemble of EMNIST MLP members."""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

import numpy as np

from mnistnn.member_nn_config import ENSEMBLE_MEMBERS, member_nn_config
from mnistnn.member_neural_network import MemberNeuralNetwork
from mnistnn.train_mnist import _normalize_images, load_emnist_arrays, train_mnist
from mnistnn.utils.images import shift_images

logger = logging.getLogger(__name__)

# EMNIST Balanced mapping: digits, uppercase, then 11 distinct lowercase letters.
EMNIST_BALANCED_CHARS: str = (
    '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt'
)
MODELS_DIR: Path = Path(__file__).resolve().parents[2] / 'models'
DEFAULT_MEMBERS: int = len(ENSEMBLE_MEMBERS)
EVAL_BATCH_SIZE: int = 256
SHIFT_VIEWS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
)


def _member_weight_path(member_number: int) -> Path:
    """Return the weight-file path for one ensemble member (1-based)."""
    return Path(MODELS_DIR, f'member_{member_number}.npz')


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
        network, _normalize_images(images), batch_size
    )


def _predict_proba_with_shifts(
    network: MemberNeuralNetwork, images: np.ndarray, batch_size: int
) -> np.ndarray:
    """Average probabilities over the original image and four one-pixel shifts."""
    normalized: np.ndarray = _normalize_images(images)
    accumulated: np.ndarray | None = None
    for shift_y, shift_x in SHIFT_VIEWS:
        shifted: np.ndarray = shift_images(normalized, shift_y, shift_x)
        view_probs: np.ndarray = _predict_proba_normalized(
            network, shifted, batch_size
        )
        if accumulated is None:
            accumulated = view_probs
        else:
            # Element-wise sum of (N, 47) probability matrices across shift views.
            accumulated = np.add(accumulated, view_probs)
    if accumulated is None:
        raise RuntimeError('No shift views were evaluated.')
    return accumulated / float(len(SHIFT_VIEWS))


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

    _train_images: np.ndarray
    _train_labels: np.ndarray
    test_images: np.ndarray
    test_labels: np.ndarray
    (
        _train_images,
        _train_labels,
        test_images,
        test_labels,
    ) = load_emnist_arrays()

    member_probs: list[np.ndarray] = []
    member_shift_probs: list[np.ndarray] = []
    for member_number in numbers:
        selected_member_nn_config = member_nn_config(member_number)
        weight_path: Path = _member_weight_path(member_number)
        network: MemberNeuralNetwork = MemberNeuralNetwork(
            selected_member_nn_config
        )
        network.load_weights(weight_path)
        probs: np.ndarray = _predict_proba_batches(
            network, test_images, batch_size
        )
        shift_probs: np.ndarray = _predict_proba_with_shifts(
            network, test_images, batch_size
        )
        member_probs.append(probs)
        member_shift_probs.append(shift_probs)
        member_accuracy: float = float(
            np.mean(np.argmax(probs, axis=1) == test_labels)
        )
        logger.info(
            'Member %d accuracy: %.2f%% (%s) hidden=%s',
            member_number,
            member_accuracy * 100,
            weight_path.name,
            selected_member_nn_config.hidden_sizes,
        )

    for count in range(1, len(member_probs) + 1):
        averaged: np.ndarray = np.mean(member_probs[:count], axis=0)
        accuracy: float = float(
            np.mean(np.argmax(averaged, axis=1) == test_labels)
        )
        logger.info(
            'Ensemble accuracy without shift averaging (%d members): %.2f%%',
            count,
            accuracy * 100,
        )
    ensemble_shift_probs: np.ndarray = np.mean(member_shift_probs, axis=0)
    ensemble_predictions: np.ndarray = np.argmax(ensemble_shift_probs, axis=1)
    headline_accuracy: float = float(
        np.mean(ensemble_predictions == test_labels)
    )
    logger.info(
        'Ensemble accuracy with shift averaging (%d members): %.2f%%',
        len(member_shift_probs),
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
        true_label: int = label_pair[0]
        predicted_label: int = label_pair[1]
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
        )
        network.save_weights(weight_path)
        trained_in_session = True
        logger.info('Saved member %d weights to %s', member_number, weight_path)

    return evaluate_ensemble(member_numbers)


__all__ = ['evaluate_ensemble', 'train_ensemble']
