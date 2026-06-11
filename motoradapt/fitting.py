"""Fit adaptation models to data and compare them.

Fitting minimises sum-of-squared error between observed and simulated movement
using SciPy's L-BFGS-B with multiple random restarts (the likelihood surface of
dual-rate models is non-convex, so restarts matter). Model comparison uses AIC
and BIC computed under a Gaussian-noise assumption.
"""

from __future__ import annotations

from dataclasses import replace
import numpy as np

try:
    from scipy.optimize import minimize
    _HAVE_SCIPY = True
except Exception:  # pragma: no cover - scipy is a declared dependency
    _HAVE_SCIPY = False


def _sse(params, model, perturbation, observed):
    trial = replace(model, **dict(zip(model.param_names, params)))
    pred = trial.simulate(perturbation, noise=0.0)
    resid = observed - pred
    resid = resid[~np.isnan(resid)]
    return float(np.sum(resid ** 2))


def fit_model(model, perturbation, observed, n_restarts=12, seed=0):
    """Fit a model's parameters to observed movement data.

    Parameters
    ----------
    model : a model instance (SingleRateModel, DualRateModel, ...)
        Provides ``param_names``, ``bounds()`` and ``simulate``. Its current
        parameter values are ignored except as one starting point.
    perturbation, observed : array-like
        The imposed perturbation and the measured movement, same length.
    n_restarts : int
        Number of random initialisations.
    seed : int
        Seed for the restart sampler.

    Returns
    -------
    dict
        ``{"model": fitted_model, "params": {...}, "sse": float,
        "aic": float, "bic": float, "n": int, "success": bool}``
    """
    if not _HAVE_SCIPY:
        raise ImportError("fit_model requires scipy. Install with `pip install scipy`.")

    pert = np.asarray(perturbation, dtype=float)
    obs = np.asarray(observed, dtype=float)
    bounds = model.bounds()
    rng = np.random.default_rng(seed)

    best = None
    for r in range(n_restarts):
        x0 = [rng.uniform(lo, hi) for (lo, hi) in bounds]
        res = minimize(_sse, x0, args=(model, pert, obs), method="L-BFGS-B",
                       bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res

    n = int(np.sum(~np.isnan(obs)))
    k = len(model.param_names)
    sse = float(best.fun)
    # Gaussian-noise AIC/BIC up to an additive constant.
    aic = n * np.log(sse / n) + 2 * k
    bic = n * np.log(sse / n) + k * np.log(n)
    fitted = replace(model, **dict(zip(model.param_names, best.x)))
    return {
        "model": fitted,
        "params": dict(zip(model.param_names, best.x)),
        "sse": sse,
        "aic": float(aic),
        "bic": float(bic),
        "n": n,
        "success": bool(best.success),
    }


def compare_models(models, perturbation, observed, n_restarts=12, seed=0):
    """Fit several models and rank them by AIC.

    Returns
    -------
    list of dict
        One fit result per model (see :func:`fit_model`), each augmented with
        ``name``, ``delta_aic`` (difference from the best model), and
        ``aic_weight`` (Akaike weight), sorted best-first.
    """
    results = []
    for m in models:
        r = fit_model(m, perturbation, observed, n_restarts=n_restarts, seed=seed)
        r["name"] = type(m).__name__
        results.append(r)

    aics = np.array([r["aic"] for r in results])
    amin = aics.min()
    deltas = aics - amin
    weights = np.exp(-0.5 * deltas)
    weights /= weights.sum()
    for r, d, w in zip(results, deltas, weights):
        r["delta_aic"] = float(d)
        r["aic_weight"] = float(w)

    results.sort(key=lambda r: r["aic"])
    return results
