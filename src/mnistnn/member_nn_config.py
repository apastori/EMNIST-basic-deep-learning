"""Ensemble member recipes: architecture and training hyperparameters."""

from __future__ import annotations


class MemberNNConfig:
    """Architecture and training recipe for one ensemble member."""

    def __init__(
        self,
        hidden_sizes: tuple[int, ...],
        dropout_rates: tuple[float, ...],
        learning_rate: float,
        weight_decay: float,
        epochs: int,
        label_smoothing: float,
        max_shift: int,
        max_rotation_degrees: float,
        augment_probability: float,
        elastic_alpha: float,
        elastic_sigma: float,
        elastic_probability: float,
        seed: int,
    ) -> None:
        """Store the recipe fields and validate constraints."""
        self.hidden_sizes: tuple[int, ...] = hidden_sizes
        self.dropout_rates: tuple[float, ...] = dropout_rates
        self.learning_rate: float = learning_rate
        self.weight_decay: float = weight_decay
        self.epochs: int = epochs
        self.label_smoothing: float = label_smoothing
        self.max_shift: int = max_shift
        self.max_rotation_degrees: float = max_rotation_degrees
        self.augment_probability: float = augment_probability
        self.elastic_alpha: float = elastic_alpha
        self.elastic_sigma: float = elastic_sigma
        self.elastic_probability: float = elastic_probability
        self.seed: int = seed

        if len(self.hidden_sizes) == 0:
            raise ValueError('hidden_sizes must not be empty')
        if len(self.dropout_rates) != len(self.hidden_sizes):
            raise ValueError(
                'dropout_rates must have the same length as hidden_sizes'
            )
        for size in self.hidden_sizes:
            if size <= 0:
                raise ValueError('hidden sizes must be positive integers')
        for rate in self.dropout_rates:
            if rate < 0.0 or rate >= 1.0:
                raise ValueError('dropout rates must be in the range [0, 1)')
        if self.learning_rate <= 0.0:
            raise ValueError('learning_rate must be greater than zero')
        if self.weight_decay < 0.0:
            raise ValueError(
                'weight_decay must be greater than or equal to zero'
            )
        if self.epochs <= 0:
            raise ValueError('epochs must be greater than zero')
        if self.label_smoothing < 0.0 or self.label_smoothing >= 1.0:
            raise ValueError('label_smoothing must be in the range [0, 1)')
        if self.max_shift < 0:
            raise ValueError('max_shift must be non-negative')
        if self.max_rotation_degrees < 0.0:
            raise ValueError('max_rotation_degrees must be non-negative')
        if (
            self.augment_probability < 0.0
            or self.augment_probability > 1.0
        ):
            raise ValueError(
                'augment_probability must be in the range [0, 1]'
            )
        if self.elastic_alpha < 0.0:
            raise ValueError('elastic_alpha must be non-negative')
        if self.elastic_sigma <= 0.0:
            raise ValueError('elastic_sigma must be greater than zero')
        if (
            self.elastic_probability < 0.0
            or self.elastic_probability > 1.0
        ):
            raise ValueError(
                'elastic_probability must be in the range [0, 1]'
            )


# Member 1 matches the previously trained 1024→512→256 network shape;
# elastic knobs differ across members for augmentation diversity.
ENSEMBLE_MEMBERS: tuple[MemberNNConfig, ...] = (
    MemberNNConfig(
        hidden_sizes=(1024, 512, 256),
        dropout_rates=(0.15, 0.25, 0.25),
        learning_rate=0.03,
        weight_decay=1e-4,
        epochs=100,
        label_smoothing=0.0,
        max_shift=2,
        max_rotation_degrees=8.0,
        augment_probability=0.5,
        elastic_alpha=34.0,
        elastic_sigma=5.0,
        elastic_probability=0.5,
        seed=0,
    ),
    MemberNNConfig(
        hidden_sizes=(1536, 768, 256),
        dropout_rates=(0.1, 0.2, 0.3),
        learning_rate=0.025,
        weight_decay=3e-4,
        epochs=100,
        label_smoothing=0.05,
        max_shift=3,
        max_rotation_degrees=12.0,
        augment_probability=0.6,
        elastic_alpha=36.0,
        elastic_sigma=5.5,
        elastic_probability=0.6,
        seed=1,
    ),
    MemberNNConfig(
        hidden_sizes=(768, 768, 384),
        dropout_rates=(0.2, 0.3, 0.3),
        learning_rate=0.035,
        weight_decay=5e-5,
        epochs=120,
        label_smoothing=0.0,
        max_shift=1,
        max_rotation_degrees=5.0,
        augment_probability=0.4,
        elastic_alpha=30.0,
        elastic_sigma=4.5,
        elastic_probability=0.4,
        seed=2,
    ),
    MemberNNConfig(
        hidden_sizes=(1280, 640, 320),
        dropout_rates=(0.15, 0.25, 0.35),
        learning_rate=0.02,
        weight_decay=2e-4,
        epochs=100,
        label_smoothing=0.05,
        max_shift=2,
        max_rotation_degrees=10.0,
        augment_probability=0.5,
        elastic_alpha=34.0,
        elastic_sigma=5.0,
        elastic_probability=0.55,
        seed=3,
    ),
    MemberNNConfig(
        hidden_sizes=(1024, 1024, 512),
        dropout_rates=(0.1, 0.2, 0.25),
        learning_rate=0.03,
        weight_decay=1e-4,
        epochs=110,
        label_smoothing=0.0,
        max_shift=3,
        max_rotation_degrees=8.0,
        augment_probability=0.7,
        elastic_alpha=38.0,
        elastic_sigma=6.0,
        elastic_probability=0.65,
        seed=4,
    ),
)


def member_nn_config(member_number: int) -> MemberNNConfig:
    """Return the 1-based ensemble member recipe."""
    if member_number < 1 or member_number > len(ENSEMBLE_MEMBERS):
        raise ValueError(
            f'member_number must be between 1 and {len(ENSEMBLE_MEMBERS)}, '
            f'got {member_number}'
        )
    return ENSEMBLE_MEMBERS[member_number - 1]


__all__ = ['ENSEMBLE_MEMBERS', 'MemberNNConfig', 'member_nn_config']
