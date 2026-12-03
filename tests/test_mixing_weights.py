import numpy as np
import pytest

from magma_research.ms3.mixing import mixing_weights

RNG = np.random.default_rng(0)
A = RNG.random(12)
A /= A.sum()
B = RNG.random(12)
B /= B.sum()


@pytest.mark.parametrize("solver", ["nnls", "bootstrap"])
def test_weights_are_non_negative_sum_to_one_and_repeatable(solver):
    spectra = np.stack([A, B, 0.5 * (A + B)])
    measured = 0.7 * A + 0.3 * B
    weights, spread = mixing_weights(spectra, measured, solver)
    again, _ = mixing_weights(spectra, measured, solver)
    assert np.array_equal(weights, again)
    assert (weights >= 0).all() and weights.sum() == pytest.approx(1)
    assert spread.shape == weights.shape and (spread >= 0).all()


def test_bootstrap_keeps_a_clear_answer_sharp():
    weights, spread = mixing_weights(np.stack([A, B]), A, "bootstrap")
    assert weights[0] > 0.99 and spread.max() < 0.02


def test_bootstrap_recovers_a_true_mixture():
    weights, _ = mixing_weights(np.stack([A, B]), 0.7 * A + 0.3 * B, "bootstrap")
    assert weights == pytest.approx([0.7, 0.3], abs=0.02)


def test_bootstrap_shares_weight_between_identical_spectra():
    weights, _ = mixing_weights(np.stack([A, A.copy(), B]), A, "bootstrap")
    assert weights[0] == pytest.approx(weights[1], abs=1e-3) and weights[0] > 0.45


def test_bootstrap_softens_a_one_peak_decision():
    # Two candidates that differ in a single peak; the measured spectrum sides with the first.
    first = np.full(10, 0.1)
    second = first.copy()
    second[0], second[1] = 0.13, 0.07
    sharp, _ = mixing_weights(np.stack([first, second]), first, "nnls")
    soft, spread = mixing_weights(np.stack([first, second]), first, "bootstrap")
    assert sharp[0] == pytest.approx(1)
    assert soft[0] > soft[1] > 0.02 and spread[1] > 0


def test_empty_inputs_and_unknown_solver():
    weights, spread = mixing_weights(np.zeros((3, 0)), np.zeros(0), "bootstrap")
    assert not weights.any() and not spread.any()
    weights, _ = mixing_weights(np.zeros((2, 5)), np.ones(5), "bootstrap")   # no candidate explains anything
    assert not weights.any()
    with pytest.raises(ValueError):
        mixing_weights(np.stack([A, B]), A, "softmax")
