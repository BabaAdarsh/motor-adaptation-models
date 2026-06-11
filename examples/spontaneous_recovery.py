"""Reproduce spontaneous recovery with the dual-rate model.

Runs the classic A -> B -> error-clamp design and plots observed behaviour
alongside the hidden fast and slow states, showing how the slow process drives
the rebound of memory A during the clamp. Saves a figure to figures/.

Run:  python examples/spontaneous_recovery.py
"""
import os
import numpy as np
import matplotlib.pyplot as plt

from motoradapt import DualRateModel, spontaneous_recovery

pert = spontaneous_recovery(n_baseline=20, n_adaptA=120, n_adaptB=15, n_clamp=50)
model = DualRateModel(a_f=0.60, b_f=0.25, a_s=0.995, b_s=0.02)
y, states = model.simulate(pert, return_states=True)

trials = np.arange(len(pert))
clamp_start = np.where(np.isnan(pert))[0][0]

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.axhline(0, color="0.8", lw=1)
ax.plot(trials, np.nan_to_num(pert, nan=0.0), color="0.6", lw=1.2,
        label="perturbation", drawstyle="steps-post")
ax.plot(trials, y, color="#0e6e6b", lw=2.2, label="behaviour")
ax.plot(trials, states["fast"], color="#d08b1f", lw=1.4, ls="--", label="fast state")
ax.plot(trials, states["slow"], color="#9b2d8f", lw=1.4, ls="--", label="slow state")
ax.axvspan(clamp_start, len(pert), color="#0e6e6b", alpha=0.06)
ax.text(clamp_start + 2, ax.get_ylim()[1] * 0.9, "error clamp", color="#0e6e6b")
ax.set_xlabel("trial")
ax.set_ylabel("compensation (a.u.)")
ax.set_title("Spontaneous recovery emerges from the slow process")
ax.legend(loc="lower right", frameon=False)
fig.tight_layout()

os.makedirs("figures", exist_ok=True)
out = "figures/spontaneous_recovery.png"
fig.savefig(out, dpi=140)
print(f"saved {out}")
