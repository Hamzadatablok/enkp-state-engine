"""
Reproduce the numbers quoted in the README.

Runs the pipeline on N simulated subjects (seeds 0..N-1) and reports how often
the inferred phase matches the simulated true phase, for both baseline modes.

    python examples/benchmark.py            # 25 subjects
    python examples/benchmark.py --n 50
"""
import argparse

import numpy as np

from enkp_state import (
    PHASES,
    StateEstimationPipeline,
    generate_subject,
    interval_coverage,
    phase_agreement,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--days", type=int, default=120)
    args = ap.parse_args()

    print(f"{args.n} simulated subjects x {args.days} days (chance agreement = 25%)\n")
    for mode in ("rolling", "history"):
        acc, live_acc, last_ok, cov = [], [], 0, []
        for seed in range(args.n):
            sig, truth = generate_subject(n_days=args.days, seed=seed, stickiness=0.86)
            pipe = StateEstimationPipeline(normalization=mode).fit(sig)
            est = pipe.estimate()
            pred = [PHASES.index(e.most_likely_phase) for e in est]
            live = [int(np.argmax([e.phase_probs_live[p] for p in PHASES])) for e in est]
            acc.append(phase_agreement(truth, pred)[0])
            live_acc.append(phase_agreement(truth, live)[0])
            last_ok += live[-1] == truth[-1]
            cov.append(interval_coverage(pipe.recovery_target_,
                                         [e.recovery_lo for e in est],
                                         [e.recovery_hi for e in est]))
        print(
            f"{mode:>8}: phase agreement mean {np.mean(acc)*100:4.1f}% "
            f"(median {np.median(acc)*100:4.1f}%, worst {np.min(acc)*100:4.1f}%) | "
            f"live {np.mean(live_acc)*100:4.1f}% | latest day right {last_ok}/{args.n} | "
            f"95% interval coverage {np.mean(cov)*100:4.1f}%"
        )


if __name__ == "__main__":
    main()
