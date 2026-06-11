"""Builders for standard adaptation experiment designs (perturbation schedules).

Each function returns a 1-D numpy array giving the imposed perturbation on each
trial. ``np.nan`` marks a no-feedback / error-clamp trial.
"""

from __future__ import annotations
import numpy as np


def step(n_baseline=20, n_adapt=80, amplitude=1.0):
    """A baseline phase followed by a constant perturbation."""
    return np.concatenate([np.zeros(n_baseline), np.full(n_adapt, float(amplitude))])


def washout(n_baseline=20, n_adapt=80, n_washout=40, amplitude=1.0):
    """Adaptation followed by a washout phase at zero perturbation."""
    return np.concatenate([
        np.zeros(n_baseline),
        np.full(n_adapt, float(amplitude)),
        np.zeros(n_washout),
    ])


def savings_protocol(n_baseline=20, n_adapt=60, n_washout=60, n_relearn=60, amplitude=1.0):
    """Learn, wash out, then relearn the same perturbation.

    Used to demonstrate *savings*: faster relearning the second time.
    """
    return np.concatenate([
        np.zeros(n_baseline),
        np.full(n_adapt, float(amplitude)),
        np.zeros(n_washout),
        np.full(n_relearn, float(amplitude)),
    ])


def spontaneous_recovery(n_baseline=20, n_adaptA=120, n_adaptB=15, n_clamp=40,
                         amplitude=1.0):
    """A -> opposite B (brief) -> error-clamp.

    The classic design that reveals spontaneous recovery of memory A during the
    error-clamp phase, driven by the slow process in a dual-rate model. The
    clamp phase is encoded as ``np.nan`` (no error feedback).
    """
    return np.concatenate([
        np.zeros(n_baseline),
        np.full(n_adaptA, float(amplitude)),
        np.full(n_adaptB, -float(amplitude)),
        np.full(n_clamp, np.nan),
    ])
