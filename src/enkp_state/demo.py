"""
One-command demo:  ``enkp-demo``  (or ``python -m enkp_state.demo``)

Simulates one person's wearable data (SIMULATED — no real subject), runs the
full pipeline, saves a 4-panel figure and prints the last days as
"wearable cards", each next to the simulated true phase so you can see where
the model is right and where it is wrong.
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from .metrics import interval_coverage, phase_agreement
from .pipeline import StateEstimationPipeline
from .signals import PHASES, generate_subject

PHASE_COLORS = ["#2dd4bf", "#7dd3fc", "#e0b64a", "#f87171"]
THEME = {"bg": "#0f1c2e", "fg": "#e8eef5", "teal": "#2dd4bf", "gold": "#e0b64a",
         "grid": "#25384f", "muted": "#94a3b8"}


def run(n_days: int = 120, seed: int = 7, stickiness: float = 0.86,
        normalization: str = "rolling"):
    """Simulate a subject and run the pipeline. Returns a dict of arrays."""
    signals, true_phase = generate_subject(n_days=n_days, seed=seed, stickiness=stickiness)
    pipe = StateEstimationPipeline(normalization=normalization).fit(signals)
    est = pipe.estimate()
    proba = np.array([[e.phase_probs[p] for p in PHASES] for e in est])
    live = np.array([[e.phase_probs_live[p] for p in PHASES] for e in est])
    pred = np.array([PHASES.index(e.most_likely_phase) for e in est])
    lo = np.array([e.recovery_lo for e in est])
    hi = np.array([e.recovery_hi for e in est])
    agree, conf = phase_agreement(true_phase, pred)
    return dict(
        signals=signals, true_phase=true_phase, estimates=est, proba=proba,
        live=live, pred=pred, mean=np.array([e.recovery_mean for e in est]),
        lo=lo, hi=hi, agreement=agree, confusion=conf,
        live_agreement=phase_agreement(true_phase, live.argmax(axis=1))[0],
        coverage=interval_coverage(pipe.recovery_target_, lo, hi),
        target=pipe.recovery_target_,
    )


def plot(res: dict, out_path: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    C = THEME
    days = np.arange(len(res["pred"]))
    fig, ax = plt.subplots(
        4, 1, figsize=(11.5, 11.5), facecolor=C["bg"],
        gridspec_kw={"height_ratios": [2.2, 2.0, 0.9, 2.2]}, sharex=True,
    )
    for a in ax:
        a.set_facecolor(C["bg"])
        a.tick_params(colors=C["fg"])
        for spine in a.spines.values():
            spine.set_color(C["grid"])
        a.grid(True, color=C["grid"], alpha=0.4, lw=0.6)
    leg = dict(facecolor=C["bg"], edgecolor=C["grid"], labelcolor=C["fg"])

    sig = res["signals"]
    ax[0].plot(days, sig["hrv"], color=C["teal"], lw=1.4, label="HRV (ms)")
    ax[0].plot(days, sig["rhr"], color=C["gold"], lw=1.4, label="Resting HR (bpm)")
    gaps = np.isnan(sig["hrv"])
    if gaps.any():
        ax[0].scatter(days[gaps], np.full(gaps.sum(), np.nanmin(sig["rhr"]) - 4),
                      marker="|", color=C["muted"], s=60, label="device off (gap)")
    ax[0].set_title("1  Observed signals (simulated, noisy, with gaps)", color=C["fg"], loc="left")
    ax[0].legend(loc="upper right", ncol=3, **leg)

    bottom = np.zeros(len(days))
    for s, p in enumerate(PHASES):
        ax[1].bar(days, res["proba"][:, s], bottom=bottom, width=1.0,
                  color=PHASE_COLORS[s], label=p, alpha=0.9)
        bottom += res["proba"][:, s]
    ax[1].set_ylim(0, 1)
    ax[1].set_title("2  Hidden-phase probabilities  P(phase | data)", color=C["fg"], loc="left")
    ax[1].legend(ncol=4, loc="lower center", **leg)

    strip = np.vstack([res["true_phase"], res["pred"]])
    ax[2].imshow(strip, aspect="auto", cmap=ListedColormap(PHASE_COLORS),
                 vmin=-0.5, vmax=3.5, interpolation="nearest",
                 extent=[-0.5, len(days) - 0.5, 1.5, -0.5])
    ax[2].set_yticks([0, 1])
    ax[2].set_yticklabels(["simulated truth", "inferred"], color=C["fg"])
    ax[2].grid(False)
    ax[2].set_title(
        f"3  Inferred phase vs simulated truth — agreement {res['agreement']*100:.0f}% "
        f"(chance = 25%)", color=C["fg"], loc="left")

    ax[3].fill_between(days, res["lo"], res["hi"], color=C["teal"], alpha=0.22,
                       label=f"95% credible interval (covers {res['coverage']*100:.0f}% of days)")
    ax[3].plot(days, res["mean"], color=C["teal"], lw=1.8, label="Recovery estimate")
    ax[3].scatter(days, res["target"], s=6, color=C["muted"], label="simulated target")
    ax[3].set_ylim(0, 100)
    ax[3].set_title("4  Bayesian recovery score with uncertainty", color=C["fg"], loc="left")
    ax[3].set_xlabel("Day", color=C["fg"])
    ax[3].legend(loc="lower right", **leg)

    fig.suptitle("ENKP State Engine — hidden-state estimation from wearable-style signals "
                 "(simulated data)", color=C["fg"], fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=130, facecolor=C["bg"])
    plt.close(fig)
    return out_path


def print_cards(res: dict, last: int = 5):
    print(f"\n=== Daily cards, last {last} days (SIMULATED subject) ===")
    for e in res["estimates"][-last:]:
        live_phase, live_p = max(e.phase_probs_live.items(), key=lambda kv: kv[1])
        truth = PHASES[res["true_phase"][e.day]]
        mark = "ok " if live_phase == truth else "MISS"
        print(
            f"Day {e.day:>3} | live: {live_phase:<13} {live_p*100:4.0f}% | "
            f"recovery {e.recovery_mean:5.1f} [{e.recovery_lo:4.0f}–{e.recovery_hi:4.0f}] | "
            f"truth: {truth:<13} {mark}"
        )
    print(
        f"\nPhase agreement with simulated truth: {res['agreement']*100:.0f}% reviewed, "
        f"{res['live_agreement']*100:.0f}% live (chance = 25%). "
        f"95% interval coverage: {res['coverage']*100:.0f}%."
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ENKP State Engine demo (simulated data)")
    ap.add_argument("--days", type=int, default=120)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--normalization", choices=["rolling", "history"], default="rolling")
    ap.add_argument("--out", default=os.path.join("assets", "demo_overview.png"))
    ap.add_argument("--no-plot", action="store_true", help="skip the figure (faster)")
    args = ap.parse_args(argv)

    res = run(n_days=args.days, seed=args.seed, normalization=args.normalization)
    if not args.no_plot:
        print(f"[saved] {plot(res, args.out)}")
    print_cards(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
