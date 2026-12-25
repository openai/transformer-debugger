from typing import Callable

import numpy as np
import pytest

from neuron_explainer.explanations.explanations import (
    ActivationScale,
    ScoredSequenceSimulation,
    SequenceSimulation,
)
from neuron_explainer.explanations.scoring import (
    absolute_dev_explained_score_from_sequences,
    aggregate_scored_sequence_simulations,
    correlation_score,
    rsquared_score_from_sequences,
)


@pytest.mark.parametrize(
    "score",
    [correlation_score, rsquared_score_from_sequences, absolute_dev_explained_score_from_sequences],
)
@pytest.mark.parametrize(
    "real, predicted",
    [
        (np.array([1, 2, 3]), np.array([2])),
        (np.array([1, 2]), np.array([[1], [2]])),
        (np.array([[1, 2]]), np.array([[1, 2]])),
        (np.array(1), np.array(1)),
    ],
)
def test_scores_reject_invalid_shapes(
    score: Callable[[np.ndarray, np.ndarray], float], real: np.ndarray, predicted: np.ndarray
) -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        score(real, predicted)


def _scored_sequence(real: list[float], predicted: list[float]) -> ScoredSequenceSimulation:
    return ScoredSequenceSimulation(
        sequence_simulation=SequenceSimulation(
            tokens=["token"] * len(predicted),
            expected_activations=predicted,
            activation_scale=ActivationScale.NEURON_ACTIVATIONS,
            distribution_values=[],
            distribution_probabilities=[],
        ),
        true_activations=real,
        ev_correlation_score=0.0,
    )


def test_aggregate_rejects_mismatches_that_cancel_across_sequences() -> None:
    # Flattening first would give [1, 2, 3] on both sides and a perfect score.
    sequences = [_scored_sequence([1, 2], [1]), _scored_sequence([3], [2, 3])]
    with pytest.raises(ValueError, match="one-dimensional"):
        aggregate_scored_sequence_simulations(sequences)


def test_aggregate_scores_aligned_sequences_of_different_lengths() -> None:
    sequences = [_scored_sequence([1, 2], [3, 2]), _scored_sequence([3], [1])]
    result = aggregate_scored_sequence_simulations(sequences)
    assert result.ev_correlation_score == pytest.approx(-1.0)
    assert result.rsquared_score == pytest.approx(3 / 7)
    assert result.absolute_dev_explained_score == pytest.approx(1 / 3)
