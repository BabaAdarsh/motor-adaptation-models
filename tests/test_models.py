import numpy as np
import pytest

from motoradapt import (
    SingleRateModel, DualRateModel, MemoryOfErrors,
    fit_model, compare_models, step, washout, spontaneous_recovery,
)


def test_single_rate_converges_toward_perturbation():
    pert = step(n_baseline=10, n_adapt=200, amplitude=1.0)
    y = SingleRateModel(a=0.95, b=0.15).simulate(pert)
    # asymptote of single-rate to a constant p is b*p/(1-a+b)
    asymptote = 0.15 * 1.0 / (1 - 0.95 + 0.15)
    assert y[-1] == pytest.approx(asymptote, abs=1e-3)
    assert np.all(np.isfinite(y))


def test_single_rate_no_feedback_holds_state():
    # During NaN (no-feedback) trials the state should not change.
    pert = np.concatenate([np.ones(50), np.full(20, np.nan)])
    y = SingleRateModel(a=1.0, b=0.2).simulate(pert)
    assert y[-1] == pytest.approx(y[50], abs=1e-9)


def test_dual_rate_well_posed_flag():
    assert DualRateModel(a_f=0.6, b_f=0.25, a_s=0.99, b_s=0.02).is_well_posed()
    assert not DualRateModel(a_f=0.99, b_f=0.02, a_s=0.6, b_s=0.25).is_well_posed()


def test_dual_rate_shows_spontaneous_recovery():
    pert = spontaneous_recovery()
    y, states = DualRateModel().simulate(pert, return_states=True)
    clamp_start = np.where(np.isnan(pert))[0][0]
    # At the start of the clamp, behaviour has been driven toward/below zero by B.
    # During the clamp it should rebound upward (recovery of memory A).
    early = y[clamp_start + 1]
    late = y[clamp_start + 20]
    assert late > early  # spontaneous recovery
    assert states["slow"][clamp_start] > 0  # slow process still holds A


def test_dual_rate_savings():
    from motoradapt import savings_protocol
    pert = savings_protocol(n_baseline=10, n_adapt=60, n_washout=60, n_relearn=60)
    y = DualRateModel().simulate(pert)
    # Compare error reduction in first vs second adaptation block.
    first = y[10:13].mean()
    relearn_start = 10 + 60 + 60
    second = y[relearn_start:relearn_start + 3].mean()
    assert second > first  # faster relearning => higher compensation early


def test_memory_of_errors_sensitivity_rises_with_consistent_errors():
    pert = step(n_baseline=5, n_adapt=200, amplitude=1.0)
    _, sens = MemoryOfErrors().simulate(pert, return_sensitivity=True)
    assert sens[-1] > sens[5]  # consistent errors raise sensitivity


@pytest.mark.parametrize("Model", [SingleRateModel, DualRateModel, MemoryOfErrors])
def test_simulate_output_shape_and_finiteness(Model):
    pert = washout()
    y = Model().simulate(pert, noise=0.05, seed=1)
    assert y.shape == pert.shape
    assert np.all(np.isfinite(y))


def test_noise_is_reproducible():
    pert = step()
    a = SingleRateModel().simulate(pert, noise=0.1, seed=42)
    b = SingleRateModel().simulate(pert, noise=0.1, seed=42)
    assert np.allclose(a, b)
