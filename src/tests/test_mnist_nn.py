"""Tests for MemberNeuralNetwork weight persistence."""

from pathlib import Path

import numpy as np
import pytest

from mnistnn.member_nn_config import MemberNNConfig, member_nn_config
from mnistnn.member_neural_network import MemberNeuralNetwork


class TestMemberNeuralNetwork:
    """Test suite for configurable ensemble member networks."""

    def test_save_and_load_weights_round_trip(
        self, tmp_path: Path
    ) -> None:
        """Saved weights must restore identical probabilities."""
        rng: np.random.Generator = np.random.default_rng(0)
        selected_member_nn_config: MemberNNConfig = member_nn_config(1)
        source: MemberNeuralNetwork = MemberNeuralNetwork(
            selected_member_nn_config
        )
        destination: MemberNeuralNetwork = MemberNeuralNetwork(
            selected_member_nn_config
        )
        batch: np.ndarray = rng.normal(size=(8, 784))

        weight_path: Path = tmp_path / 'member.npz'
        source.save_weights(weight_path)
        destination.load_weights(weight_path)

        source_probs: np.ndarray = source.predict_proba(batch)
        destination_probs: np.ndarray = destination.predict_proba(batch)
        assert np.allclose(source_probs, destination_probs)

    def test_round_trip_for_alternate_architecture(
        self, tmp_path: Path
    ) -> None:
        """A wider member config must also round-trip weights."""
        rng: np.random.Generator = np.random.default_rng(1)
        selected_member_nn_config: MemberNNConfig = member_nn_config(2)
        source: MemberNeuralNetwork = MemberNeuralNetwork(
            selected_member_nn_config
        )
        destination: MemberNeuralNetwork = MemberNeuralNetwork(
            selected_member_nn_config
        )
        batch: np.ndarray = rng.normal(size=(4, 784))

        weight_path: Path = tmp_path / 'member_wide.npz'
        source.save_weights(weight_path)
        destination.load_weights(weight_path)

        assert np.allclose(
            source.predict_proba(batch), destination.predict_proba(batch)
        )

    def test_load_weights_rejects_architecture_mismatch(
        self, tmp_path: Path
    ) -> None:
        """Loading member-1 weights into member-2 architecture must fail."""
        source: MemberNeuralNetwork = MemberNeuralNetwork(member_nn_config(1))
        destination: MemberNeuralNetwork = MemberNeuralNetwork(
            member_nn_config(2)
        )
        weight_path: Path = tmp_path / 'member_mismatch.npz'
        source.save_weights(weight_path)

        with pytest.raises(ValueError, match='Weight shape mismatch'):
            destination.load_weights(weight_path)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
