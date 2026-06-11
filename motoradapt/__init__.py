"""
motoradapt — computational models of sensorimotor adaptation.

A small, well-tested toolbox of canonical learning models used in motor
adaptation research, with simulation, fitting, and model-comparison utilities.

Models
------
- SingleRateModel : one-state error-driven learning (retention + learning rate)
- DualRateModel   : Smith, Ghazizadeh & Shadmehr (2006) fast/slow two-state model
- MemoryOfErrors  : error-sensitivity that itself adapts (Herzfeld et al., 2014)

Typical use
-----------
>>> import numpy as np
>>> from motoradapt import DualRateModel, fit_model, compare_models
>>> pert = np.concatenate([np.zeros(20), np.ones(80)])      # step perturbation
>>> model = DualRateModel(a_f=0.6, b_f=0.25, a_s=0.99, b_s=0.02)
>>> y = model.simulate(pert, noise=0.0)
"""

from .models import SingleRateModel, DualRateModel, MemoryOfErrors
from .fitting import fit_model, compare_models
from .paradigms import step, washout, savings_protocol, spontaneous_recovery

__all__ = [
    "SingleRateModel",
    "DualRateModel",
    "MemoryOfErrors",
    "fit_model",
    "compare_models",
    "step",
    "washout",
    "savings_protocol",
    "spontaneous_recovery",
]

__version__ = "0.1.0"
