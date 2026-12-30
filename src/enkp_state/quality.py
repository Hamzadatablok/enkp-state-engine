"""
Data-quality gate: decide whether a daily log can support hidden-state inference
*before* the HMM sees it.

A Hidden Markov Model will always return phases, even on data that cannot carry
them. Hand-logged health diaries often have exactly that problem: one value
typed almost every day (sleep "7", heart rate "60", blood pressure "120/80"),
numbers rounded to 0 or 5, columns that never change, long runs of missing days
and no physiological signals that move with recovery at all. Phases inferred
from such a log would describe the logging habits, not the body.

``check_quality`` looks for those patterns and returns a ``QualityReport`` with a
verdict:

    "ok"    the signals vary and are complete enough to try state inference
    "warn"  inference can run, but some columns are coarse; read the flags
    "fail"  not enough informative signal to infer hidden states; the report
            says what is missing

The pipeline runs this gate in ``fit`` and refuses (strict) or warns (default).
Everything here is a heuristic screen, not a statistical test of the data's
truth.
"""
from __future__ import annotations

import datetime as _dt
import warnings
from dataclasses import asdict, dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np

# Signals the state engine is built on (see signals.py).
REQUIRED_SIGNALS = ("hrv", "rhr", "skin_temp", "resp_rate", "sleep_quality")

# Plausible ranges for canonical column names (daily values, adults). Values
# outside are flagged as likely entry errors, never "corrected" automatically.
PLAUSIBLE_RANGES = {
    "hrv": (5.0, 250.0),
    "rhr": (30.0, 120.0),
    "heart_rate": (30.0, 220.0),
    "skin_temp": (25.0, 40.0),
    "resp_rate": (6.0, 40.0),
    "sleep_quality": (0.0, 100.0),
    "sleep_hours": (0.0, 16.0),
    "bp_systolic": (70.0, 250.0),
    "bp_diastolic": (40.0, 150.0),
    "weight_kg": (30.0, 250.0),
    "height_cm": (120.0, 230.0),
    "energy": (1.0, 5.0),
    "focus": (1.0, 5.0),
}

# Columns that should not change from day to day: never flagged as constant.
STATIC_COLUMNS = {"height_cm"}

# Measured quantities where rounding to 0/5 means precision was lost. Counts
# such as push-ups are naturally done in round numbers, so they are not screened.
MEASURED_COLUMNS = {"hrv", "rhr", "heart_rate", "skin_temp", "resp_rate",
                    "bp_systolic", "bp_diastolic", "weight_kg", "sleep_quality"}


@dataclass
class Thresholds:
    max_missing: float = 0.30        # column flagged if more than 30% blank
    dominant_share: float = 0.60     # one value on >= 60% of days
    heaping_share: float = 0.50      # >= 50% of integers end in 0 or 5 (chance: 20%)
    min_coverage: float = 0.70       # share of calendar days with a record
    max_gap_days: int = 14           # longest run of missing days


@dataclass
class ColumnCheck:
    name: str
    kind: str                         # "numeric" or "categorical"
    n: int
    missing_share: float
    n_unique: int
    top_value: str | None
    top_share: float
    heaping_share: float | None = None
    out_of_range: int = 0
    zero_placeholders: int = 0
    flags: list = field(default_factory=list)

    @property
    def informative(self) -> bool:
        """Varies enough, often enough, to carry day-to-day information."""
        return not ({"empty", "constant", "mostly missing", "dominant value"} & set(self.flags))


@dataclass
class QualityReport:
    n_rows: int
    first_day: str | None
    last_day: str | None
    span_days: int | None
    recorded_days: int | None
    coverage: float | None
    longest_gap_days: int
    missing_ranges: list
    columns: list
    missing_signals: list
    informative_signals: list
    verdict: str
    reasons: list

    @property
    def ok_for_inference(self) -> bool:
        return self.verdict != "fail"

    def flagged(self) -> list:
        return [c for c in self.columns if c.flags]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ok_for_inference"] = self.ok_for_inference
        return d

    def summary(self) -> str:
        """Plain-text report for a terminal or a file."""
        lines = [f"DATA QUALITY GATE: {self.verdict.upper()}"]
        for r in self.reasons:
            lines.append(f"  - {r}")
        if self.first_day:
            lines.append(
                f"Days: {self.recorded_days} recorded of {self.span_days} "
                f"({self.first_day} to {self.last_day}, coverage {self.coverage*100:.0f}%), "
                f"longest gap {self.longest_gap_days} days"
            )
        lines.append(f"Required signals missing: {', '.join(self.missing_signals) or 'none'}")
        lines.append(f"Informative required signals: {', '.join(self.informative_signals) or 'none'}")
        flagged = self.flagged()
        if flagged:
            lines.append("Column flags:")
            w = max(len(c.name) for c in flagged)
            for c in flagged:
                top = (f"  (most common: '{c.top_value}' on {c.top_share*100:.0f}% of days)"
                       if c.top_value is not None else "")
                lines.append(f"  {c.name:<{w}}  {'; '.join(c.flags)}{top}")
        return "\n".join(lines)


class DataQualityError(ValueError):
    """Raised when the gate says the data cannot support state inference."""

    def __init__(self, report: QualityReport):
        self.report = report
        super().__init__(report.summary())


# --------------------------------------------------------------------------- #
def _as_dates(dates) -> list:
    out = []
    for d in dates:
        if isinstance(d, _dt.datetime):
            out.append(d.date())
        elif isinstance(d, _dt.date):
            out.append(d)
        else:
            out.append(_dt.date.fromisoformat(str(d).strip()[:10]))
    return out


def _coverage(dates: Sequence[_dt.date]):
    days = sorted(set(dates))
    first, last = days[0], days[-1]
    span = (last - first).days + 1
    have = set(days)
    missing, run_start, longest = [], None, 0
    d = first
    while d <= last:
        if d not in have:
            run_start = run_start or d
        elif run_start is not None:
            missing.append((run_start, d - _dt.timedelta(days=1)))
            run_start = None
        d += _dt.timedelta(days=1)
    for a, b in missing:
        longest = max(longest, (b - a).days + 1)
    ranges = [a.isoformat() if a == b else f"{a.isoformat()} to {b.isoformat()}" for a, b in missing]
    return first, last, span, len(days), ranges, longest


def _numeric(values) -> np.ndarray | None:
    """Return a float array if every non-blank value parses as a number."""
    out = []
    for v in values:
        if v is None:
            out.append(np.nan)
            continue
        if isinstance(v, (int, float, np.integer, np.floating)):
            out.append(float(v))
            continue
        s = str(v).strip()
        if s == "" or s.lower() in {"nan", "na", "none", "null"}:
            out.append(np.nan)
            continue
        try:
            out.append(float(s.replace(",", ".")))
        except ValueError:
            return None
    return np.asarray(out, dtype=float)


def _check_column(name: str, values, th: Thresholds) -> ColumnCheck:
    vals = list(values)
    n = len(vals)
    num = _numeric(vals)
    if num is not None:
        present = num[~np.isnan(num)]
        keys = [f"{x:g}" for x in present]
        kind = "numeric"
    else:
        keys = [str(v).strip() for v in vals if v is not None and str(v).strip() != ""]
        present = None
        kind = "categorical"
    n_present = len(keys)
    missing_share = 1.0 - n_present / n if n else 1.0

    counts: dict = {}
    for k in keys:
        counts[k] = counts.get(k, 0) + 1
    if counts:
        top_value, top_n = max(counts.items(), key=lambda kv: kv[1])
        top_share = top_n / n_present
    else:
        top_value, top_share = None, 0.0

    chk = ColumnCheck(name=name, kind=kind, n=n, missing_share=round(missing_share, 4),
                      n_unique=len(counts), top_value=top_value, top_share=round(top_share, 4))

    if n_present == 0:
        chk.flags.append("empty")
        return chk
    if name in STATIC_COLUMNS:
        pass
    elif len(counts) == 1:
        chk.flags.append("constant")
    elif top_share >= th.dominant_share:
        chk.flags.append("dominant value")
    if missing_share > th.max_missing:
        chk.flags.append("mostly missing")

    if present is not None and len(present):
        ints = present[np.isclose(present, np.round(present))]
        # terminal-digit preference: only meaningful for multi-digit integer scales
        if (name in MEASURED_COLUMNS and len(ints) >= 10
                and np.median(np.abs(ints)) >= 20 and len(counts) > 1):
            share = float(np.mean(np.round(np.abs(ints)).astype(int) % 5 == 0))
            chk.heaping_share = round(share, 4)
            if share >= th.heaping_share:
                chk.flags.append("rounded to 0/5")
        lo_hi = PLAUSIBLE_RANGES.get(name)
        if lo_hi is not None:
            lo, hi = lo_hi
            bad = (present < lo) | (present > hi)
            if lo > 0:
                chk.zero_placeholders = int(np.sum(present == 0))
                bad &= present != 0
            chk.out_of_range = int(np.sum(bad))
            if chk.zero_placeholders:
                chk.flags.append(f"0 typed for 'not measured' ({chk.zero_placeholders})")
            if chk.out_of_range:
                chk.flags.append(f"{chk.out_of_range} implausible value(s)")
    return chk


def check_quality(
    columns: Mapping[str, Iterable],
    dates: Iterable | None = None,
    required: Sequence[str] = REQUIRED_SIGNALS,
    thresholds: Thresholds | None = None,
    min_informative: int = 3,
) -> QualityReport:
    """Screen a daily log before state inference.

    Parameters
    ----------
    columns : mapping of column name -> sequence of daily values
        Numbers, numeric strings, category strings, None/NaN/"" for gaps.
        Use the canonical names (``hrv``, ``rhr``, ``skin_temp``, ...) for the
        engine's signals so that they are recognised.
    dates : optional sequence of dates (date objects or ISO strings), one per row
    required : the signals state inference needs
    min_informative : how many required signals must be informative
    """
    th = thresholds or Thresholds()
    cols = {k: list(v) for k, v in columns.items()}
    n_rows = max((len(v) for v in cols.values()), default=0)
    checks = [_check_column(k, v, th) for k, v in cols.items()]
    by_name = {c.name: c for c in checks}

    missing = [s for s in required if s not in by_name or "empty" in by_name[s].flags]
    informative = [s for s in required if s in by_name and by_name[s].informative]

    reasons, verdict = [], "ok"
    if len(informative) < min_informative:
        verdict = "fail"
        reasons.append(
            f"Only {len(informative)} of {len(required)} required signals are informative "
            f"(need {min_informative}); hidden states inferred from this log would reflect "
            f"how it was recorded, not the body."
        )
        if missing:
            reasons.append(f"Not recorded: {', '.join(missing)}.")
        coarse = [s for s in required if s in by_name and s not in missing and s not in informative]
        if coarse:
            reasons.append(f"Recorded but too coarse or constant: {', '.join(coarse)}.")
    elif missing:
        verdict = "warn"
        reasons.append(f"Not recorded: {', '.join(missing)}.")

    first = last = None
    span = recorded = None
    coverage = None
    ranges, longest = [], 0
    if dates is not None:
        ds = _as_dates(dates)
        if ds:
            f, l, span, recorded, ranges, longest = _coverage(ds)
            first, last = f.isoformat(), l.isoformat()
            coverage = recorded / span
            if coverage < th.min_coverage or longest > th.max_gap_days:
                if verdict == "ok":
                    verdict = "warn"
                reasons.append(
                    f"{span - recorded} of {span} days have no record "
                    f"(longest gap {longest} days)."
                )
            if len(ds) != len(set(ds)):
                if verdict == "ok":
                    verdict = "warn"
                reasons.append(f"{len(ds) - len(set(ds))} duplicate date(s).")

    flagged_other = [c.name for c in checks if c.flags and c.name not in required]
    if verdict == "ok" and any(by_name[s].flags for s in informative):
        verdict = "warn"
        reasons.append("Some required signals carry flags; read the column table.")
    if flagged_other:
        reasons.append(f"{len(flagged_other)} other column(s) carry flags; see the column table.")
    if verdict == "ok":
        reasons.insert(0, "Required signals vary and are complete enough to try state inference.")

    return QualityReport(
        n_rows=n_rows, first_day=first, last_day=last, span_days=span,
        recorded_days=recorded, coverage=None if coverage is None else round(coverage, 4),
        longest_gap_days=longest, missing_ranges=ranges, columns=checks,
        missing_signals=missing, informative_signals=informative,
        verdict=verdict, reasons=reasons,
    )


def enforce(report: QualityReport, mode: str = "warn") -> QualityReport:
    """Apply the gate: "strict" raises on fail, "warn" warns on fail/warn, "off" does nothing."""
    if mode not in {"strict", "warn", "off"}:
        raise ValueError("quality_gate must be 'strict', 'warn' or 'off'")
    if mode == "off":
        return report
    if report.verdict == "fail" and mode == "strict":
        raise DataQualityError(report)
    if report.verdict != "ok":
        warnings.warn(report.summary(), UserWarning, stacklevel=3)
    return report
