"""
End-to-end demonstration of the ENKP State Engine.

Run:
    python examples/demo.py

Produces:
    assets/demo_overview.png   -- signals, hidden-phase posterior, recovery band
Prints a short daily "wearable card" for the most recent days.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from enkp_state import PHASES, StateEstimationPipeline, generate_subject
from enkp_state.signals import _SIGNALS

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(HERE, "assets")
os.makedirs(ASSETS, exist_ok=True)

# ------------------------------------------------------------- generate data #
signals, true_phase = generate_subject(n_days=120, seed=7, stickiness=0.86)

# --------------------------------------------------------------- run pipeline #
pipe = StateEstimationPipeline().fit(signals)
estimates = pipe.estimate()

proba = np.array([[e.phase_probs[p] for p in PHASES] for e in estimates])
rec_mean = np.array([e.recovery_mean for e in estimates])
rec_lo = np.array([e.recovery_lo for e in estimates])
rec_hi = np.array([e.recovery_hi for e in estimates])
days = np.arange(len(estimates))

# --------------------------------------------------------------------- plot #
COL = {"bg": "#0f1c2e", "fg": "#e8eef5", "teal": "#2dd4bf", "gold": "#e0b64a",
       "grid": "#25384f"}
phase_colors = ["#2dd4bf", "#7dd3fc", "#e0b64a", "#f87171"]

fig, ax = plt.subplots(3, 1, figsize=(11, 10), facecolor=COL["bg"])
for a in ax:
    a.set_facecolor(COL["bg"])
    a.tick_params(colors=COL["fg"])
    for spine in a.spines.values():
        spine.set_color(COL["grid"])
    a.grid(True, color=COL["grid"], alpha=0.4, lw=0.6)

# (1) two representative raw signals (personal, absolute)
ax[0].plot(days, signals["hrv"], color=COL["teal"], lw=1.4, label="HRV (ms)")
ax[0].plot(days, signals["rhr"], color=COL["gold"], lw=1.4, label="Resting HR (bpm)")
ax[0].set_title("Observed proxy signals (noisy, with gaps)", color=COL["fg"], loc="left")
ax[0].legend(facecolor=COL["bg"], edgecolor=COL["grid"], labelcolor=COL["fg"], loc="upper right")

# (2) hidden-phase posterior (stacked probabilities)
bottom = np.zeros(len(days))
for s, p in enumerate(PHASES):
    ax[1].bar(days, proba[:, s], bottom=bottom, width=1.0,
              color=phase_colors[s], label=p, alpha=0.9)
    bottom += proba[:, s]
ax[1].set_ylim(0, 1)
ax[1].set_title("HMM posterior over hidden physiological phase  P(phase | data)",
                color=COL["fg"], loc="left")
ax[1].legend(facecolor=COL["bg"], edgecolor=COL["grid"], labelcolor=COL["fg"],
             ncol=4, loc="lower center")

# (3) Bayesian recovery score with 95% credible band
ax[2].fill_between(days, rec_lo, rec_hi, color=COL["teal"], alpha=0.22,
                   label="95% credible interval")
ax[2].plot(days, rec_mean, color=COL["teal"], lw=1.8, label="Recovery / readiness")
ax[2].set_ylim(0, 100)
ax[2].set_title("Bayesian recovery score with calibrated uncertainty",
                color=COL["fg"], loc="left")
ax[2].set_xlabel("Day", color=COL["fg"])
ax[2].legend(facecolor=COL["bg"], edgecolor=COL["grid"], labelcolor=COL["fg"], loc="upper right")

fig.suptitle("ENKP State Engine — hidden-state estimation from wearable biosignals",
             color=COL["fg"], fontsize=14, y=0.98)
fig.tight_layout(rect=[0, 0, 1, 0.96])
out = os.path.join(ASSETS, "demo_overview.png")
fig.savefig(out, dpi=130, facecolor=COL["bg"])
print(f"[saved] {out}")

# ----------------------------------------------- print last-3-days UI cards #
print("\n=== Daily wearable cards (last 3 days) ===")
for e in estimates[-3:]:
    top = max(e.phase_probs.items(), key=lambda kv: kv[1])
    print(
        f"Day {e.day:>3} | phase: {e.most_likely_phase:<14} "
        f"({top[0]} {top[1]*100:4.0f}%) | "
        f"recovery: {e.recovery_mean:5.1f}  "
        f"[{e.recovery_lo:4.0f} – {e.recovery_hi:4.0f}]"
    )
