"""Canonical state-space models of sensorimotor adaptation.

Every model follows the same trial-by-trial logic. On each trial the learner
holds an internal estimate ``x`` of the perturbation. The movement it produces
is ``x`` (plus motor noise); the error is the difference between the imposed
perturbation and what the learner compensated. The estimate is then updated by
retaining a fraction of the old estimate and correcting by a fraction of the
error::

    error_t   = perturbation_t - x_t
    x_{t+1}   = A * x_t + B * error_t

Different choices of how many states there are, and whether the learning rate
is itself fixed, give the classic single-rate, dual-rate, and memory-of-errors
models.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def _as_rng(seed):
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


@dataclass
class SingleRateModel:
    """One-state error-driven learning model.

    Parameters
    ----------
    a : float
        Retention factor (0 < a <= 1). How much of the estimate carries to the
        next trial.
    b : float
        Learning rate (0 <= b <= 1). Fraction of the error corrected each trial.

    Notes
    -----
    This is the simplest model of adaptation. It captures exponential learning
    and forgetting but cannot, on its own, produce spontaneous recovery.
    """

    a: float = 0.95
    b: float = 0.12

    def simulate(self, perturbation, noise=0.0, seed=None):
        """Simulate adaptation to a perturbation sequence.

        Parameters
        ----------
        perturbation : array-like
            Imposed perturbation on each trial (e.g. rotation in degrees).
            Use ``np.nan`` on a trial to withhold feedback (error treated as 0),
            which is how error-clamp / no-feedback trials are modelled.
        noise : float
            Standard deviation of zero-mean Gaussian motor noise added to the
            observed movement.
        seed : int or numpy Generator, optional
            Seed for reproducible noise.

        Returns
        -------
        ndarray
            Observed movement (the learner's compensation) on each trial.
        """
        rng = _as_rng(seed)
        pert = np.asarray(perturbation, dtype=float)
        n = pert.shape[0]
        x = 0.0
        out = np.empty(n)
        for t in range(n):
            out[t] = x + rng.normal(0.0, noise) if noise else x
            p = pert[t]
            error = 0.0 if np.isnan(p) else (p - x)
            x = self.a * x + self.b * error
        return out

    @property
    def param_names(self):
        return ("a", "b")

    @staticmethod
    def bounds():
        # (a, b)
        return [(0.0, 1.0), (0.0, 1.0)]


@dataclass
class DualRateModel:
    """Two-state fast/slow adaptation model (Smith et al., 2006).

    A fast process learns and forgets quickly; a slow process learns and
    forgets slowly. Observed behaviour is the sum of the two states. This is
    the canonical model that accounts for savings, anterograde interference,
    and spontaneous recovery.

    Parameters
    ----------
    a_f, b_f : float
        Retention and learning rate of the fast process.
    a_s, b_s : float
        Retention and learning rate of the slow process.

    A well-posed dual-rate model requires ``a_s > a_f`` (slow retains more) and
    ``b_f > b_s`` (fast learns more). :func:`is_well_posed` checks this.
    """

    a_f: float = 0.60
    b_f: float = 0.25
    a_s: float = 0.99
    b_s: float = 0.02

    def is_well_posed(self):
        return self.a_s > self.a_f and self.b_f > self.b_s

    def simulate(self, perturbation, noise=0.0, seed=None, return_states=False):
        """Simulate the two-state model. See :meth:`SingleRateModel.simulate`.

        If ``return_states`` is True, also returns the fast and slow state
        trajectories as a dict, which is useful for visualising the mechanism
        behind spontaneous recovery.
        """
        rng = _as_rng(seed)
        pert = np.asarray(perturbation, dtype=float)
        n = pert.shape[0]
        xf = xs = 0.0
        out = np.empty(n)
        fast = np.empty(n)
        slow = np.empty(n)
        for t in range(n):
            x = xf + xs
            out[t] = x + rng.normal(0.0, noise) if noise else x
            fast[t], slow[t] = xf, xs
            p = pert[t]
            error = 0.0 if np.isnan(p) else (p - x)
            xf = self.a_f * xf + self.b_f * error
            xs = self.a_s * xs + self.b_s * error
        if return_states:
            return out, {"fast": fast, "slow": slow}
        return out

    @property
    def param_names(self):
        return ("a_f", "b_f", "a_s", "b_s")

    @staticmethod
    def bounds():
        # (a_f, b_f, a_s, b_s)
        return [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0)]


@dataclass
class MemoryOfErrors:
    """Adaptation with an adaptive learning rate (Herzfeld et al., 2014).

    The learner stores a "memory of errors": error sensitivity increases for
    error magnitudes that have been experienced consistently and decreases for
    errors that are inconsistent. Here we use a simplified scalar version in
    which the learning rate ``b`` drifts toward a ceiling when consecutive
    errors share a sign and toward a floor when they alternate.

    Parameters
    ----------
    a : float
        Retention factor.
    b0 : float
        Initial error sensitivity (learning rate).
    eta : float
        Rate at which sensitivity is updated.
    b_min, b_max : float
        Floor and ceiling on error sensitivity.
    """

    a: float = 0.97
    b0: float = 0.10
    eta: float = 0.05
    b_min: float = 0.02
    b_max: float = 0.40

    def simulate(self, perturbation, noise=0.0, seed=None, return_sensitivity=False):
        rng = _as_rng(seed)
        pert = np.asarray(perturbation, dtype=float)
        n = pert.shape[0]
        x = 0.0
        b = self.b0
        prev_err = 0.0
        out = np.empty(n)
        sens = np.empty(n)
        for t in range(n):
            out[t] = x + rng.normal(0.0, noise) if noise else x
            sens[t] = b
            p = pert[t]
            error = 0.0 if np.isnan(p) else (p - x)
            # Update sensitivity from the consistency of consecutive errors.
            if t > 0 and not np.isnan(p):
                consistent = np.sign(error) == np.sign(prev_err) and prev_err != 0
                b += self.eta * (self.b_max - b) if consistent else self.eta * (self.b_min - b)
                b = float(np.clip(b, self.b_min, self.b_max))
            x = self.a * x + b * error
            prev_err = error
        if return_sensitivity:
            return out, sens
        return out

    @property
    def param_names(self):
        return ("a", "b0", "eta", "b_min", "b_max")

    @staticmethod
    def bounds():
        return [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 0.5), (0.0, 1.0)]
