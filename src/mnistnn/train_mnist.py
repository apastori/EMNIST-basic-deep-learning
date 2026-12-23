"""Main package to expose the different components."""

from __future__ import annotations

import logging
import math
import pickle
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from mnistnn.log_config import configure_file_logging
from mnistnn.mnist_data_loader import (
    MNISTDataLoader as MNISTDataLoader,
)
from mnistnn.mnist_data_loader import (
    MNISTImagesInfo,
    MNISTLabelsInfo,
)
from mnistnn.training_checkpoint import TrainingCheckpoint
from mnistnn.utils.images import (
    deskew_images,
    elastic_distort_images,
    random_shift_and_rotate,
)
from mnistnn.visualize_mnist import visualize_mnist

if TYPE_CHECKING:
    from mnistnn.member_nn_config import MemberNNConfig
    from mnistnn.member_neural_network import MemberNeuralNetwork

logger = logging.getLogger(__name__)

LEARNING_RATE_FLOOR: float = 1e-4
DEFAULT_BATCH_SIZE: int = 64
DEFAULT_MOMENTUM: float = 0.9


def _prepare_images(images: np.ndarray, dataset_name: str) -> np.ndarray:
    """Validate EMNIST image dimensions and flatten image batches."""
    if images.ndim == 3:
        if images.shape[1:] != (28, 28):
            raise ValueError(
                f'{dataset_name} images must have shape (N, 28, 28), '
                f'got {images.shape}'
            )
        return images.reshape(images.shape[0], -1)
    if images.ndim == 2 and images.shape[1] == 784:
        return images
    raise ValueError(
        f'{dataset_name} images must have shape (N, 28, 28) or (N, 784), '
        f'got {images.shape}'
    )


def _normalize_images(images: np.ndarray) -> np.ndarray:
    """Scale pixels to [0, 1] and mean-center them to [-0.5, 0.5]."""
    return images.astype(np.float64) / 255.0 - 0.5


def _normalize_and_deskew_images(images: np.ndarray) -> np.ndarray:
    """Normalize then deskew a raw flattened EMNIST batch."""
    return deskew_images(_normalize_images(images))


def _cosine_learning_rate(
    initial_rate: float, floor: float, epoch: int, epochs: int
) -> float:
    """Return the cosine-annealed learning rate for a 0-based epoch index."""
    if epochs <= 1:
        return initial_rate
    progress: float = epoch / (epochs - 1)
    cosine: float = 0.5 * (1.0 + math.cos(math.pi * progress))
    return floor + (initial_rate - floor) * cosine


def load_emnist_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load and validate the EMNIST training and test arrays."""
    from mnistnn.data_config import dict_config_test, dict_config_train

    data_loader: MNISTDataLoader = MNISTDataLoader(
        dict_config_train, dict_config_test
    )
    train_images_info: MNISTImagesInfo = data_loader.training_info[0]
    train_labels_info: MNISTLabelsInfo = data_loader.training_info[1]
    test_images_info: MNISTImagesInfo = data_loader.test_info[0]
    test_labels_info: MNISTLabelsInfo = data_loader.test_info[1]
    # The image data is stored as a NumPy array of shape (num_images, rows, cols) 3D
    # The label data is stored as a NumPy array of shape (num_labels,) 1D
    train_images_value: np.ndarray = train_images_info['images']
    train_labels_value: np.ndarray = train_labels_info['labels']
    test_images_value: np.ndarray = test_images_info['images']
    test_labels_value: np.ndarray = test_labels_info['labels']

    if not isinstance(train_images_value, np.ndarray):
        raise TypeError('Training images must be a NumPy array')
    if not isinstance(train_labels_value, np.ndarray):
        raise TypeError('Training labels must be a NumPy array')
    if not isinstance(test_images_value, np.ndarray):
        raise TypeError('Test images must be a NumPy array')
    if not isinstance(test_labels_value, np.ndarray):
        raise TypeError('Test labels must be a NumPy array')

    train_images: np.ndarray = train_images_value
    train_labels: np.ndarray = train_labels_value
    test_images: np.ndarray = test_images_value
    test_labels: np.ndarray = test_labels_value

    prepared_train_images: np.ndarray = _prepare_images(
        train_images, 'Training'
    )
    prepared_test_images: np.ndarray = _prepare_images(test_images, 'Test')
    train_size: int = len(prepared_train_images)
    test_size: int = len(prepared_test_images)
    if train_size == 0 or test_size == 0:
        raise ValueError('Training and test datasets must not be empty')

    if train_labels.ndim != 1 or len(train_labels) != train_size:
        raise ValueError(
            'Training labels must be a 1D array with one label per image'
        )
    if test_labels.ndim != 1 or len(test_labels) != test_size:
        raise ValueError(
            'Test labels must be a 1D array with one label per image'
        )
    if not np.issubdtype(train_labels.dtype, np.integer):
        raise TypeError('Training labels must contain integer class indices')
    if not np.issubdtype(test_labels.dtype, np.integer):
        raise TypeError('Test labels must contain integer class indices')
    if np.any((train_labels < 0) | (train_labels >= 47)):
        raise ValueError(
            'Training labels must be class indices between 0 and 46'
        )
    if np.any((test_labels < 0) | (test_labels >= 47)):
        raise ValueError('Test labels must be class indices between 0 and 46')

    return (
        prepared_train_images,
        train_labels,
        prepared_test_images,
        test_labels,
    )


def _save_training_checkpoint(
    network: MemberNeuralNetwork,
    path: Path,
    *,
    last_completed_epoch: int,
    current_learning_rate: float,
    best_accuracy: float,
    best_epoch: int,
    rng: np.random.Generator,
) -> None:
    """Persist latest weights, SGD momentum, and resume metadata."""
    payload: dict[str, np.ndarray] = {}
    for index, layer in enumerate(network.layers):
        weights: np.ndarray
        bias: np.ndarray
        weights, bias = layer.get_params()
        payload[f'weights_{index}'] = weights
        payload[f'bias_{index}'] = bias

    weight_velocities: list[np.ndarray] | None
    bias_velocities: list[np.ndarray] | None
    weight_velocities, bias_velocities = network.get_optimizer_velocities()
    if weight_velocities is not None and bias_velocities is not None:
        for index, velocity in enumerate(weight_velocities):
            payload[f'velocity_weights_{index}'] = velocity
            payload[f'velocity_bias_{index}'] = bias_velocities[index]

    payload['last_completed_epoch'] = np.asarray(
        last_completed_epoch, dtype=np.int64
    )
    payload['current_learning_rate'] = np.asarray(
        current_learning_rate, dtype=np.float64
    )
    payload['best_accuracy'] = np.asarray(best_accuracy, dtype=np.float64)
    payload['best_epoch'] = np.asarray(best_epoch, dtype=np.int64)
    payload['rng_state'] = np.frombuffer(
        pickle.dumps(rng.bit_generator.state), dtype=np.uint8
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)


def _load_training_checkpoint(
    network: MemberNeuralNetwork, path: Path
) -> TrainingCheckpoint:
    """Restore network weights, SGD momentum, and resume metadata."""
    with np.load(path, allow_pickle=False) as arrays:
        layer_count: int = len(network.layers)
        for index, layer in enumerate(network.layers):
            weights: np.ndarray
            bias: np.ndarray
            weights, bias = layer.get_params()
            loaded_weights: np.ndarray = arrays[f'weights_{index}']
            loaded_bias: np.ndarray = arrays[f'bias_{index}']
            if loaded_weights.shape != weights.shape:
                raise ValueError(
                    f'Checkpoint weight shape mismatch for layer {index}: '
                    f'expected {weights.shape}, got {loaded_weights.shape}'
                )
            if loaded_bias.shape != bias.shape:
                raise ValueError(
                    f'Checkpoint bias shape mismatch for layer {index}: '
                    f'expected {bias.shape}, got {loaded_bias.shape}'
                )
            weights[:] = loaded_weights
            bias[:] = loaded_bias

        weight_velocities: list[np.ndarray] = []
        bias_velocities: list[np.ndarray] = []
        has_velocities: bool = (
            'velocity_weights_0' in arrays.files
            and 'velocity_bias_0' in arrays.files
        )
        if has_velocities:
            for index in range(layer_count):
                weight_velocities.append(
                    np.array(arrays[f'velocity_weights_{index}'], copy=True)
                )
                bias_velocities.append(
                    np.array(arrays[f'velocity_bias_{index}'], copy=True)
                )
            network.set_optimizer_velocities(
                weight_velocities, bias_velocities
            )
        else:
            network.clear_optimizer_velocities()

        last_completed_epoch_loaded: int = int(arrays['last_completed_epoch'])
        current_learning_rate_loaded: float = float(
            arrays['current_learning_rate']
        )
        best_accuracy_loaded: float = float(arrays['best_accuracy'])
        best_epoch_loaded: int = int(arrays['best_epoch'])
        rng_state: Any = pickle.loads(arrays['rng_state'].tobytes())
        rng: np.random.Generator = np.random.default_rng()
        rng.bit_generator.state = rng_state
        return TrainingCheckpoint(
            last_completed_epoch=last_completed_epoch_loaded,
            current_learning_rate=current_learning_rate_loaded,
            best_accuracy=best_accuracy_loaded,
            best_epoch=best_epoch_loaded,
            rng=rng,
        )


def train_mnist(
    member_nn_config: MemberNNConfig | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    momentum: float = DEFAULT_MOMENTUM,
    visualize: bool = True,
    append_logs: bool = True,
    best_weights_path: Path | None = None,
    checkpoint_path: Path | None = None,
) -> MemberNeuralNetwork:
    """Load EMNIST and train one member network from its recipe."""
    from mnistnn.member_nn_config import (
        member_nn_config as lookup_member_nn_config,
    )
    from mnistnn.member_neural_network import MemberNeuralNetwork

    selected_member_nn_config: MemberNNConfig = (
        member_nn_config
        if member_nn_config is not None
        else lookup_member_nn_config(1)
    )
    epochs: int = selected_member_nn_config.epochs
    learning_rate: float = selected_member_nn_config.learning_rate
    weight_decay: float = selected_member_nn_config.weight_decay
    label_smoothing: float = selected_member_nn_config.label_smoothing
    seed: int = selected_member_nn_config.seed

    if batch_size <= 0:
        raise ValueError('batch_size must be greater than zero')
    if momentum < 0.0 or momentum >= 1.0:
        raise ValueError('momentum must be in the range [0, 1)')

    log_path = configure_file_logging(logger, append=append_logs)
    logger.info('Writing EMNIST training logs to %s', log_path)
    logger.info(
        'Starting EMNIST training (hidden=%s, dropout=%s, epochs=%d, '
        'batch_size=%d, learning_rate=%g, momentum=%g, weight_decay=%g, '
        'label_smoothing=%g, seed=%s, max_shift=%d, max_rotation=%.1f, '
        'augment_probability=%g, elastic_alpha=%g, elastic_sigma=%g, '
        'elastic_probability=%g, deskew=True, schedule=cosine, visualize=%s)',
        selected_member_nn_config.hidden_sizes,
        selected_member_nn_config.dropout_rates,
        epochs,
        batch_size,
        learning_rate,
        momentum,
        weight_decay,
        label_smoothing,
        seed,
        selected_member_nn_config.max_shift,
        selected_member_nn_config.max_rotation_degrees,
        selected_member_nn_config.augment_probability,
        selected_member_nn_config.elastic_alpha,
        selected_member_nn_config.elastic_sigma,
        selected_member_nn_config.elastic_probability,
        visualize,
    )

    (
        train_images_raw,
        train_labels,
        test_images_raw,
        test_labels,
    ) = load_emnist_arrays()
    # Keep a 3D copy for optional visualization before flattening is reused.
    visualize_images: np.ndarray = train_images_raw.reshape(-1, 28, 28)

    logger.info(
        'Loaded EMNIST datasets (training: %d images, shape=%s, dtype=%s; '
        'test: %d images, shape=%s, dtype=%s)',
        len(train_images_raw),
        visualize_images.shape,
        visualize_images.dtype,
        len(test_images_raw),
        test_images_raw.reshape(-1, 28, 28).shape,
        test_images_raw.dtype,
    )

    visualize_mnist(
        train_images=visualize_images,
        train_labels=train_labels,
        visualize=visualize,
    )

    np.random.seed(seed)
    network: MemberNeuralNetwork = MemberNeuralNetwork(
        selected_member_nn_config
    )
    rng: np.random.Generator = np.random.default_rng(seed)
    train_images: np.ndarray = train_images_raw
    test_images: np.ndarray = test_images_raw
    train_size: int = len(train_images)
    test_size: int = len(test_images)
    class_targets: np.ndarray = np.eye(47, dtype=np.float64)
    if label_smoothing > 0.0:
        class_targets = class_targets * (1.0 - label_smoothing) + (
            label_smoothing / 47.0
        )

    best_accuracy: float = -1.0
    best_epoch: int = 0
    final_epoch_accuracy: float = 0.0
    start_epoch: int = 0
    current_learning_rate: float = learning_rate

    if checkpoint_path is not None and checkpoint_path.is_file():
        checkpoint: TrainingCheckpoint = _load_training_checkpoint(
            network, checkpoint_path
        )
        start_epoch = checkpoint['last_completed_epoch']
        current_learning_rate = checkpoint['current_learning_rate']
        best_accuracy = checkpoint['best_accuracy']
        best_epoch = checkpoint['best_epoch']
        rng = checkpoint['rng']
        logger.info(
            'Resuming training from checkpoint %s '
            '(completed %d/%d epochs, next epoch %d, '
            'learning_rate=%g, best_accuracy=%.2f%% at epoch %d)',
            checkpoint_path,
            start_epoch,
            epochs,
            start_epoch + 1,
            current_learning_rate,
            best_accuracy * 100.0 if best_accuracy >= 0.0 else 0.0,
            best_epoch,
        )
        if start_epoch >= epochs:
            logger.info(
                'Checkpoint already completed all %d epochs; finalizing',
                epochs,
            )
            if best_weights_path is not None and best_weights_path.is_file():
                network.load_weights(best_weights_path)
            if best_weights_path is not None:
                best_weights_path.unlink(missing_ok=True)
            checkpoint_path.unlink(missing_ok=True)
            logger.info(
                'Restored best weights from epoch %d (%.2f%%); '
                'removed temporary best and checkpoint files',
                best_epoch,
                best_accuracy * 100.0 if best_accuracy >= 0.0 else 0.0,
            )
            return network

    training_started_at: float = perf_counter()
    try:
        for epoch in range(start_epoch, epochs):
            current_learning_rate = _cosine_learning_rate(
                learning_rate, LEARNING_RATE_FLOOR, epoch, epochs
            )
            epoch_started_at: float = perf_counter()
            shuffled_indices: npt.NDArray[np.int64] = rng.permutation(
                train_size
            )
            total_loss: float = 0.0

            for start in range(0, train_size, batch_size):
                batch_indices: npt.NDArray[np.int64] = shuffled_indices[
                    start : start + batch_size
                ]
                normalized_batch: np.ndarray = _normalize_and_deskew_images(
                    train_images[batch_indices]
                )
                elastic_batch: np.ndarray = elastic_distort_images(
                    normalized_batch,
                    rng,
                    alpha=selected_member_nn_config.elastic_alpha,
                    sigma=selected_member_nn_config.elastic_sigma,
                    elastic_probability=(
                        selected_member_nn_config.elastic_probability
                    ),
                )
                batch_images: np.ndarray = random_shift_and_rotate(
                    elastic_batch,
                    rng,
                    max_shift=selected_member_nn_config.max_shift,
                    max_rotation_degrees=(
                        selected_member_nn_config.max_rotation_degrees
                    ),
                    augment_probability=(
                        selected_member_nn_config.augment_probability
                    ),
                )
                correct_labels: np.ndarray = train_labels[batch_indices]
                batch_targets: np.ndarray = class_targets[correct_labels]
                avg_loss: float = network.train_step(
                    batch_images,
                    batch_targets,
                    current_learning_rate,
                    momentum,
                    weight_decay,
                )
                total_loss += avg_loss * len(batch_indices)
            correct_predictions: int = 0
            for start in range(0, test_size, batch_size):
                end: int = start + batch_size
                test_batch_images: np.ndarray = _normalize_and_deskew_images(
                    test_images[start:end]
                )
                predictions: np.ndarray = network.predict(test_batch_images)
                correct_predictions += int(
                    np.count_nonzero(predictions == test_labels[start:end])
                )

            average_loss: float = total_loss / train_size
            test_accuracy: float = correct_predictions / test_size
            final_epoch_accuracy = test_accuracy
            logger.info(
                'Epoch %d/%d - loss: %.4f - test accuracy: %.2f%% - '
                'learning_rate=%g - duration: %.2fs',
                epoch + 1,
                epochs,
                average_loss,
                test_accuracy * 100,
                current_learning_rate,
                perf_counter() - epoch_started_at,
            )

            if (
                best_weights_path is not None
                and test_accuracy > best_accuracy
            ):
                best_accuracy = test_accuracy
                best_epoch = epoch + 1
                best_weights_path.parent.mkdir(parents=True, exist_ok=True)
                network.save_weights(best_weights_path)
                logger.info(
                    'New best test accuracy: %.2f%% (epoch %d); saved to %s',
                    best_accuracy * 100,
                    best_epoch,
                    best_weights_path,
                )

            if checkpoint_path is not None:
                _save_training_checkpoint(
                    network,
                    checkpoint_path,
                    last_completed_epoch=epoch + 1,
                    current_learning_rate=current_learning_rate,
                    best_accuracy=best_accuracy,
                    best_epoch=best_epoch,
                    rng=rng,
                )
                logger.info(
                    'Saved resume checkpoint after epoch %d to %s',
                    epoch + 1,
                    checkpoint_path,
                )
    except KeyboardInterrupt:
        if checkpoint_path is not None and checkpoint_path.is_file():
            logger.info(
                'Training interrupted; resume later with make train / '
                'invoke train from the last completed epoch '
                '(checkpoint: %s)',
                checkpoint_path,
            )
        else:
            logger.info(
                'Training interrupted before any epoch completed; '
                'no resume checkpoint was saved'
            )
        raise

    if best_weights_path is not None and best_weights_path.exists():
        network.load_weights(best_weights_path)
        best_weights_path.unlink(missing_ok=True)
        if checkpoint_path is not None:
            checkpoint_path.unlink(missing_ok=True)
        logger.info(
            'Restored best weights from epoch %d (%.2f%%); '
            'final-epoch accuracy was %.2f%%; removed temporary best '
            'and checkpoint files',
            best_epoch,
            best_accuracy * 100,
            final_epoch_accuracy * 100,
        )
    elif checkpoint_path is not None:
        checkpoint_path.unlink(missing_ok=True)

    train_correct: int = 0
    for start in range(0, train_size, batch_size):
        end: int = start + batch_size
        train_batch_images: np.ndarray = _normalize_and_deskew_images(
            train_images[start:end]
        )
        train_predictions: np.ndarray = network.predict(train_batch_images)
        train_correct += int(
            np.count_nonzero(train_predictions == train_labels[start:end])
        )
    train_accuracy: float = train_correct / train_size
    logger.info(
        'Clean training accuracy: %.2f%%',
        train_accuracy * 100,
    )

    logger.info(
        'EMNIST training completed in %.2fs',
        perf_counter() - training_started_at,
    )
    return network


__all__ = [
    '_load_training_checkpoint',
    '_normalize_and_deskew_images',
    '_normalize_images',
    '_save_training_checkpoint',
    'load_emnist_arrays',
    'train_mnist',
]
