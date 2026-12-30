"""
Reader for hand-logged daily diaries (CSV), with the column layout of the
ENKP "conscious movement" self-study log as the built-in mapping.

    from enkp_state.logs import read_daily_log_csv
    log = read_daily_log_csv("my_log.csv")
    print(log.check().summary())

Handles a UTF-8 byte-order mark, quoted cells, blank cells, "00"-style numbers,
rows in any date order (sorted oldest first), and keeps unknown columns under a
cleaned-up name. Text columns (notes, exercise names) are read but not screened.

Nothing here uploads or stores data: it reads a local file into memory.
"""
from __future__ import annotations

import csv
import datetime as _dt
import re
from dataclasses import dataclass, field

from .quality import QualityReport, Thresholds, check_quality

# source header -> canonical name
CONSCIOUS_MOVEMENT_COLUMNS = {
    "Date": "date",
    "Time of Day": "time_of_day",
    "Duration": "duration_min",
    "Exercise Type": "exercise_type",
    "Push-ups": "pushups",
    "Squats": "squats",
    "Burpees": "burpees",
    "Plank": "plank",
    "Side Plank": "side_plank",
    "Crunches": "crunches",
    "Pain Lower Back": "pain_lower_back",
    "Pain Shoulders": "pain_shoulders",
    "Pain Elbow": "pain_elbow",
    "Pain Wrist": "pain_wrist",
    "Heart Rate": "heart_rate",
    "Heart Palpitations": "palpitations",
    "BP Systolic": "bp_systolic",
    "BP Diastolic": "bp_diastolic",
    "Fatigue Level": "fatigue_level",
    "Energy": "energy",
    "Focus": "focus",
    "Sleep Hours": "sleep_hours",
    "Sleep Quality": "sleep_quality_label",
    "Weight": "weight_kg",
    "Height": "height_cm",
    "Notes": "notes",
    "NCWP Score": "ncwp_score",
    "NCWP Fatigue": "ncwp_fatigue",
    "NCWP Delta": "ncwp_delta",
    "Movement Signature": "movement_signature",
    "Offload Side": "offload_side",
}

TEXT_COLUMNS = {"notes", "exercise_type"}


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_") or "column"


@dataclass
class DailyLog:
    dates: list                      # datetime.date, oldest first
    columns: dict                    # canonical name -> list of raw string values
    source_names: dict = field(default_factory=dict)  # canonical -> original header

    def __len__(self) -> int:
        return len(self.dates)

    def screen_columns(self) -> dict:
        """Columns the quality gate looks at (free-text columns left out)."""
        return {k: v for k, v in self.columns.items() if k not in TEXT_COLUMNS}

    def check(self, lenient: bool = False, thresholds: Thresholds | None = None) -> QualityReport:
        """Run the data-quality gate on this log.

        lenient=True gives the log the benefit of the doubt: the typed heart
        rate is treated as a resting heart rate and the sleep-quality word as
        the sleep-quality signal. Use it to show that a verdict does not depend
        on a strict reading of the columns.
        """
        cols = self.screen_columns()
        if lenient:
            if "heart_rate" in cols and "rhr" not in cols:
                cols["rhr"] = cols["heart_rate"]
            if "sleep_quality_label" in cols and "sleep_quality" not in cols:
                cols["sleep_quality"] = cols["sleep_quality_label"]
        return check_quality(cols, dates=self.dates, thresholds=thresholds)


def read_daily_log_csv(path, mapping: dict | None = None, date_column: str = "Date") -> DailyLog:
    """Read a daily-log CSV into a ``DailyLog`` (rows sorted oldest first)."""
    mapping = CONSCIOUS_MOVEMENT_COLUMNS if mapping is None else mapping
    with open(path, encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or date_column not in [h.strip() for h in reader.fieldnames]:
            raise ValueError(f"no '{date_column}' column in {path}")
        headers = [h for h in reader.fieldnames]
        rows = [r for r in reader if any((v or "").strip() for v in r.values())]

    names, used = {}, set()
    for h in headers:
        canon = mapping.get(h.strip(), _slug(h))
        while canon in used:
            canon += "_"
        used.add(canon)
        names[h] = canon

    def parse_date(s: str) -> _dt.date:
        s = (s or "").strip()
        for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d"):
            try:
                return _dt.datetime.strptime(s[:10], fmt).date()
            except ValueError:
                continue
        raise ValueError(f"unreadable date: {s!r}")

    date_key = next(h for h in headers if h.strip() == date_column)
    parsed = sorted(((parse_date(r[date_key]), r) for r in rows), key=lambda t: t[0])
    dates = [d for d, _ in parsed]
    columns = {}
    for h in headers:
        if h == date_key:
            continue
        columns[names[h]] = [((r.get(h) or "").strip()) for _, r in parsed]
    source = {names[h]: h.strip() for h in headers if h != date_key}
    return DailyLog(dates=dates, columns=columns, source_names=source)
