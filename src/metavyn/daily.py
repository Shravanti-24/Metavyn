"""Daily district counts, joined to the longer monthly record.

Kerala publishes a report every day with the new confirmed patients in each
district, and (separately) monthly totals that go further back. This puts both
on one daily grid:

* ``full``: a number for every day. Days without a report share out what is left
  of their month, and each month is scaled to the official monthly total. Used
  for the truth a guess is compared with, and for history.
* ``seen``: only what a daily report said, blank when there was none. This is
  what was really known on the day, so guesses read the recent weeks from here.
"""

from __future__ import annotations

import calendar
import csv
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np

MIN_SHARE = 0.5  # share of days that must be reported before daily counts are trusted


@dataclass
class DailyRecord:
    """One illness: ``(days, districts)`` arrays starting on ``first``."""

    first: date
    districts: list[str]
    full: np.ndarray
    seen: np.ndarray
    # Official monthly total over the sum of daily reports, as known on each day.
    ratio: np.ndarray | None = None
    _sum_full: np.ndarray = field(init=False, repr=False)
    _sum_seen: np.ndarray = field(init=False, repr=False)
    _n_seen: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.ratio is None:
            self.ratio = np.ones(len(self.full) + 1)
        zero = np.zeros((1, len(self.districts)))
        self._sum_full = np.vstack([zero, np.cumsum(self.full, 0)])
        self._sum_seen = np.vstack([zero, np.cumsum(np.nan_to_num(self.seen), 0)])
        self._n_seen = np.concatenate([[0], np.cumsum(np.isfinite(self.seen[:, 0]))])

    @property
    def days(self) -> int:
        return len(self.full)

    def index(self, day: date) -> int:
        return (day - self.first).days

    def day(self, i: int) -> date:
        return self.first + timedelta(days=int(i))

    def total(self, a: int, b: int) -> np.ndarray:
        """Patients per district on days ``a .. b-1``, from the completed record."""
        return self._sum_full[b] - self._sum_full[a]

    def reported(self, a: int, b: int) -> float:
        """Share of days ``a .. b-1`` that had a daily report."""
        return (self._n_seen[b] - self._n_seen[a]) / (b - a)

    def rate(self, a: int, b: int) -> np.ndarray:
        """Patients per day on days ``a .. b-1``, as it was known at the time."""
        if self.reported(a, b) >= MIN_SHARE:
            n = self._n_seen[b] - self._n_seen[a]
            return (self._sum_seen[b] - self._sum_seen[a]) / n * self.ratio[b]
        return self.total(a, b) / (b - a)


def _read(paths, column: str, indicator: str) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for path in paths:
        with open(Path(path), newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["indicator"] == indicator and row["value"] != "":
                    out[row[column]][row["district"]] = float(row["value"])
    return out


def load_daily_record(monthly, daily, indicator: str) -> DailyRecord:
    """Join monthly tables (``month``) and daily tables (``date``) for one illness.

    Raises:
        ValueError: if a month has neither a monthly total nor enough daily reports.
    """
    months, days = _read(monthly, "month", indicator), _read(daily, "date", indicator)
    if not months:
        raise ValueError(f"no monthly rows for {indicator!r}")
    first_month = min(months)
    districts = sorted(months[first_month])
    first = date(int(first_month[:4]), int(first_month[5:7]), 1)
    newest_month = max(months)
    end = date(
        int(newest_month[:4]), int(newest_month[5:7]),
        calendar.monthrange(int(newest_month[:4]), int(newest_month[5:7]))[1],
    )
    if days:
        end = max(end, date.fromisoformat(max(days)))
    n = (end - first).days + 1

    seen = np.full((n, len(districts)), np.nan)
    for stamp, row in days.items():
        i = (date.fromisoformat(stamp) - first).days
        if i >= 0 and len(row) == len(districts):
            seen[i] = [row[d] for d in districts]

    grid: dict[str, list[int]] = defaultdict(list)
    for i in range(n):
        grid[f"{first + timedelta(days=i):%Y-%m}"].append(i)
    # Late confirmations make the official total a little higher than the daily
    # reports. How much is read off the last twelve finished months.
    ratio, pairs = np.ones(n + 1), []
    for m, idx in grid.items():
        known = np.isfinite(seen[idx, 0])
        if m in months and known.mean() >= 0.9:
            pairs.append((sum(months[m].values()) * known.mean(), float(np.nansum(seen[idx]))))
        if pairs and sum(p[1] for p in pairs[-12:]) > 0:
            last = pairs[-12:]
            ratio[idx[-1] + 1 :] = sum(p[0] for p in last) / sum(p[1] for p in last)

    full = np.zeros((n, len(districts)))
    for m, idx in grid.items():
        known = np.isfinite(seen[idx, 0])
        enough = known.mean() >= MIN_SHARE
        if m not in months and not enough:
            raise ValueError(f"{m}: no monthly total and only {known.sum()} daily reports")
        for j, d in enumerate(districts):
            v = seen[idx, j].copy()
            if enough and np.nansum(v) > 0:
                v[~known] = np.nanmean(v)
                v *= months[m][d] / v.sum() if m in months else ratio[idx[0]]
            else:
                v[:] = months[m][d] / len(idx) if m in months else 0.0
            full[idx, j] = v
    return DailyRecord(first, districts, full, seen, ratio)
