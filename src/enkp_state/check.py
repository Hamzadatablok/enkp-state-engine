"""
``enkp-check`` — run the data-quality gate from the terminal.

    enkp-check my_log.csv              # screen your own daily log (stays on your machine)
    enkp-check my_log.csv --lenient    # read typed heart rate as resting HR, sleep word as sleep quality
    enkp-check my_log.csv --json report.json
    enkp-check --demo                  # simulated wearable data vs a simulated hand-written diary
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json

from .logs import read_daily_log_csv
from .quality import check_quality
from .signals import generate_hand_logged, generate_subject


def demo() -> int:
    signals, _ = generate_subject(n_days=120, seed=7, stickiness=0.86)
    dates = [_dt.date(2026, 1, 1) + _dt.timedelta(days=i) for i in range(120)]
    print("=== 1. Simulated wearable signals (HRV, resting HR, skin temp, breathing, sleep) ===")
    print(check_quality(signals, dates=dates).summary())
    cols, dates = generate_hand_logged(n_days=240, seed=3)
    print("\n=== 2. Simulated hand-written diary (typed numbers, no wearable signals) ===")
    print(check_quality(cols, dates=dates).summary())
    print("\nBoth inputs are SIMULATED. The gate lets the first through and refuses the second,"
          "\nbecause phases inferred from it would describe the logging habits, not the body.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ENKP data-quality gate")
    ap.add_argument("csv", nargs="?", help="daily log CSV (read locally, never uploaded)")
    ap.add_argument("--lenient", action="store_true",
                    help="treat typed heart rate as resting HR and the sleep word as sleep quality")
    ap.add_argument("--json", help="also write the full report as JSON to this path")
    ap.add_argument("--demo", action="store_true", help="run on simulated data only")
    args = ap.parse_args(argv)

    if args.demo or not args.csv:
        return demo()
    log = read_daily_log_csv(args.csv)
    report = log.check(lenient=args.lenient)
    print(report.summary())
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report.to_dict(), fh, indent=2, ensure_ascii=False, default=str)
        print(f"\n[saved] {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
