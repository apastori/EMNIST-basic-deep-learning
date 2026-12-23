"""Provide a configurable EMNIST MLP ensemble member."""

from pathlib import Path

import numpy as np

from mnistnn.functions.CrossEntropyLoss import CrossEntropyLoss
from mnistnn.functions.ReLU import ReLU
from mnistnn.functions.SoftmaxStable import SoftmaxStable
from mnistnn.layer import Layer
from mnistnn.layer_parent import LayerParent
from mnistnn.loss import Loss
from mnistnn.member_nn_config import MemberNNConfig

INPUT_SIZE: int = 784
NUM_CLASSES: int = 47


class MemberNeuralNetwork:
    """MLP for EMNIST balanced classification, built from a MemberNNConfig."""

    def __init__(self, member_nn_config: MemberNNConfig) -> None:
        """Initialize layers and loss from the member recipe."""
        self.member_nn_config: MemberNNConfig = member_nn_config
        self.layers: list[LayerParent] = self._build_layers()
        self.loss_fn: Loss = CrossEntropyLoss()
        self._weight_velocities: list[np.ndarray] | None = None
        self._bias_velocities: list[np.ndarray] | None = None

    def _build_layers(self) -> list[LayerParent]:
        """Build the layers of the neural network."""
        layers: list[LayerParent] = []
        input_size: int = INPUT_SIZE
        num_hidden_layers: int = len(self.member_nn_config.hidden_sizes)
        num_hidden_dropout_rates: int = len(
            self.member_nn_config.dropout_rates
        )
        if num_hidden_layers != num_hidden_dropout_rates:
            raise ValueError(
                'Number of hidden layers and dropout rates must match'
            )
        for layer_index in range(num_hidden_layers):
            hidden_size: int = self.member_nn_config.hidden_sizes[layer_index]
            dropout_rate: float = self.member_nn_config.dropout_rates[
                layer_index
            ]
            layers.append(
                Layer(
                    input_size=input_size,
                    output_size=hidden_size,
                    activation=ReLU(),
                    dropout_rate=dropout_rate,
                )
            )
            input_size = hidden_size
        layers.append(
            Layer(
                input_size=input_size,
                output_size=NUM_CLASSES,
                activation=SoftmaxStable(),
            )
        )
        return layers

    def _set_training(self, training: bool) -> None:
        """Enable or disable dropout on every dense layer."""
        for layer in self.layers:
            if isinstance(layer, Layer):
                layer.training = training

    def forward(self, input_: np.ndarray, training: bool = True) -> np.ndarray:
        """Perform a forward pass through the network."""
        self._set_training(training)
        if len(input_.shape) == 3:
            if input_.shape[1:] != (28, 28):
                raise ValueError(
                    f'Expected images with shape (batch_size, 28, 28), '
                    f'got {input_.shape}'
                )
            input_ = input_.reshape(input_.shape[0], -1)

        x: np.ndarray = input_
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, output_grad: np.ndarray) -> np.ndarray:
        """Perform a backward pass through the network."""
        input_grad: np.ndarray = output_grad
        for layer in reversed(self.layers):
            input_grad = layer.backward(input_grad)
        return input_grad

    def compute_loss(
        self, predictions: np.ndarray, targets: np.ndarray
    ) -> float:
        """Compute the cross-entropy loss."""
        return self.loss_fn.forward(predictions, targets)

    def update_parameters(
        self,
        learning_rate: float,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
    ) -> None:
        """Update weights and biases using SGD with momentum and L2 decay."""
        if self._weight_velocities is None or self._bias_velocities is None:
            self._weight_velocities = []
            self._bias_velocities = []
            for layer in self.layers:
                init_weights: np.ndarray
                init_bias: np.ndarray
                init_weights, init_bias = layer.get_params()
                self._weight_velocities.append(np.zeros_like(init_weights))
                self._bias_velocities.append(np.zeros_like(init_bias))

        for index, layer in enumerate(self.layers):
            weights: np.ndarray
            bias: np.ndarray
            weights, bias = layer.get_params()
            grad_weights: np.ndarray
            grad_bias: np.ndarray
            grad_weights, grad_bias = layer.get_grads()
            weight_velocity: np.ndarray = (
                momentum * self._weight_velocities[index] + grad_weights
            )
            bias_velocity: np.ndarray = (
                momentum * self._bias_velocities[index] + grad_bias
            )
            self._weight_velocities[index] = weight_velocity
            self._bias_velocities[index] = bias_velocity
            weights -= learning_rate * (
                weight_velocity + weight_decay * weights
            )
            bias -= learning_rate * bias_velocity

    def train_step(
        self,
        x: np.ndarray,
        y: np.ndarray,
        learning_rate: float,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
    ) -> float:
        """Perform a single training step."""
        predictions: np.ndarray = self.forward(x, training=True)
        loss: float = self.compute_loss(predictions, y)
        grad: np.ndarray = self.loss_fn.backward()
        self.backward(grad)
        self.update_parameters(learning_rate, momentum, weight_decay)
        return loss

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Return class probabilities with dropout disabled."""
        return self.forward(x, training=False)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        predictions: np.ndarray = self.predict_proba(x)
        return np.asarray(np.argmax(predictions, axis=1))

    def evaluate(self, x: np.ndarray, y: np.ndarray) -> float:
        """Evaluate accuracy on a dataset."""
        predictions: np.ndarray = self.predict(x)
        labels: np.ndarray = y
        if len(y.shape) == 2:
            labels = np.asarray(np.argmax(y, axis=1))
        return float(np.mean(predictions == labels))

    def get_optimizer_velocities(
        self,
    ) -> tuple[list[np.ndarray] | None, list[np.ndarray] | None]:
        """Return SGD momentum buffers, or ``(None, None)`` if unset."""
        return (self._weight_velocities, self._bias_velocities)

    def clear_optimizer_velocities(self) -> None:
        """Drop SGD momentum buffers so the next step reinitializes them."""
        self._weight_velocities = None
        self._bias_velocities = None

    def set_optimizer_velocities(
        self,
        weight_velocities: list[np.ndarray],
        bias_velocities: list[np.ndarray],
    ) -> None:
        """Restore SGD momentum buffers for all layers."""
        layer_count: int = len(self.layers)
        if len(weight_velocities) != layer_count:
            raise ValueError(
                f'Expected {layer_count} weight velocity arrays, '
                f'got {len(weight_velocities)}'
            )
        if len(bias_velocities) != layer_count:
            raise ValueError(
                f'Expected {layer_count} bias velocity arrays, '
                f'got {len(bias_velocities)}'
            )
        for index, layer in enumerate(self.layers):
            weights: np.ndarray
            bias: np.ndarray
            weights, bias = layer.get_params()
            if weight_velocities[index].shape != weights.shape:
                raise ValueError(
                    f'Weight velocity shape mismatch for layer {index}: '
                    f'expected {weights.shape}, '
                    f'got {weight_velocities[index].shape}'
                )
            if bias_velocities[index].shape != bias.shape:
                raise ValueError(
                    f'Bias velocity shape mismatch for layer {index}: '
                    f'expected {bias.shape}, '
                    f'got {bias_velocities[index].shape}'
                )
        self._weight_velocities = [
            np.array(velocity, copy=True) for velocity in weight_velocities
        ]
        self._bias_velocities = [
            np.array(velocity, copy=True) for velocity in bias_velocities
        ]

    def save_weights(self, path: str | Path) -> None:
        """Save layer weights and biases to an ``.npz`` file."""
        arrays_model_weights: dict[str, np.ndarray] = {}
        for index, layer in enumerate(self.layers):
            weights: np.ndarray
            bias: np.ndarray
            weights, bias = layer.get_params()
            arrays_model_weights[f'weights_{index}'] = weights
            arrays_model_weights[f'bias_{index}'] = bias
        np.savez(path, **arrays_model_weights)

    def load_weights(self, path: str | Path) -> None:
        """Load layer weights and biases from an ``.npz`` file."""
        with np.load(path) as arrays_model_weights:
            for index, layer in enumerate(self.layers):
                weights: np.ndarray
                bias: np.ndarray
                weights, bias = layer.get_params()
                loaded_weights: np.ndarray = arrays_model_weights[
                    f'weights_{index}'
                ]
                loaded_bias: np.ndarray = arrays_model_weights[f'bias_{index}']
                if loaded_weights.shape != weights.shape:
                    raise ValueError(
                        f'Weight shape mismatch for layer {index}: '
                        f'expected {weights.shape}, got {loaded_weights.shape}'
                    )
                if loaded_bias.shape != bias.shape:
                    raise ValueError(
                        f'Bias shape mismatch for layer {index}: '
                        f'expected {bias.shape}, got {loaded_bias.shape}'
                    )
                weights[:] = loaded_weights
                bias[:] = loaded_bias
        self.clear_optimizer_velocities()


__all__ = ['INPUT_SIZE', 'MemberNeuralNetwork', 'NUM_CLASSES']
