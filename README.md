# motor-adaptation-models

[![Tests](https://github.com/BabaAdarsh/motor-adaptation-models/actions/workflows/tests.yml/badge.svg)](https://github.com/BabaAdarsh/motor-adaptation-models/actions/workflows/tests.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A small, well-tested Python toolbox of **canonical computational models of sensorimotor adaptation** — the state-space models used across motor learning research — with utilities to simulate standard experimental designs, fit models to data, and compare them.

It is meant to be readable first: every model is a few lines of transparent trial-by-trial arithmetic, documented so you can see exactly what it does and why.

<p align="center">
  <img src="figures/spontaneous_recovery.png" width="720" alt="Spontaneous recovery from the dual-rate model">
</p>

## Why this exists

Motor adaptation looks like a single smooth learning curve, but that curve hides structure: fast and slow processes, adaptive learning rates, and distinct error signals. The right way to recover that structure is to fit *competing models* to behaviour and let the data adjudicate. This toolbox packages the standard models and the fitting/comparison machinery in one place, with tests that verify each model reproduces its hallmark phenomenon.

## Models

| Model | Idea | Hallmark it reproduces |
|---|---|---|
| `SingleRateModel` | one state: retain + correct error | exponential learning/forgetting |
| `DualRateModel` | fast + slow states (Smith et al., 2006) | savings, interference, **spontaneous recovery** |
| `MemoryOfErrors` | error sensitivity is itself learned (Herzfeld et al., 2014) | faster learning of consistent perturbations |

## Install

```bash
git clone https://github.com/BabaAdarsh/motor-adaptation-models.git
cd motor-adaptation-models
pip install -e .
```

Requires Python 3.9+, NumPy, and SciPy (for fitting). Matplotlib is optional, for the examples.

## Quick start

```python
import numpy as np
from motoradapt import DualRateModel, SingleRateModel, compare_models, washout

# Build a standard learn-then-washout design and simulate "ground-truth" data
pert = washout(n_baseline=20, n_adapt=120, n_washout=60)
truth = DualRateModel(a_f=0.6, b_f=0.25, a_s=0.99, b_s=0.02)
data  = truth.simulate(pert, noise=0.03, seed=0)

# Fit two competing models and rank them by AIC
ranking = compare_models([SingleRateModel(), DualRateModel()], pert, data)
for r in ranking:
    print(f"{r['name']:16s}  AIC={r['aic']:8.1f}  weight={r['aic_weight']:.2f}")
```

## Experimental designs

`motoradapt.paradigms` builds the perturbation schedules used in the literature:
`step`, `washout`, `savings_protocol`, and `spontaneous_recovery`. No-feedback /
error-clamp trials are encoded as `np.nan`, and every model handles them by
holding state (no error to learn from).

## Examples

```bash
python examples/spontaneous_recovery.py   # reproduces the figure above
```

## Tests

```bash
pip install pytest
pytest
```

The suite checks analytic asymptotes, that the dual-rate model produces savings
and spontaneous recovery, that no-feedback trials hold state, and that fitting
recovers known parameters and selects the generating model.

## Background reading

- Smith, Ghazizadeh & Shadmehr (2006). Interacting adaptive processes with different timescales underlie short-term motor learning. *PLOS Biology*.
- Herzfeld, Vaswani, Marko & Shadmehr (2014). A memory of errors in sensorimotor learning. *Science*.
- Kumar et al. (2020). Mechanistic determinants of effector-independent motor memory encoding. *PNAS*.

## Citing

If this toolbox is useful in your work, please cite it via [`CITATION.cff`](CITATION.cff).

## License

MIT © Adarsh Kumar. See [LICENSE](LICENSE).
