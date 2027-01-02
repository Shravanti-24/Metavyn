"""Load the Tamil Nadu HMIS district-month table into a :class:`Panel`.

Expected CSV columns: ``month`` (YYYY-MM), ``district``, ``indicator``,
``value`` (a single month's count; empty means NA), plus anything else, which
is ignored. Values are per-month counts, not running totals, so nothing is
differenced.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .panel import Panel, SeriesKey


def load_hmis_csv(
    path: str | Path,
    *,
    start: str | None = None,
    end: str | None = None,
    indicators: tuple[str, ...] | None = None,
    drop_incomplete: bool = True,
) -> tuple[Panel, list[str]]:
    """Read the long-format CSV and pivot it to a ``(months, district x indicator)`` panel.

    Args:
        path: the CSV.
        start, end: inclusive ``YYYY-MM`` bounds.
        indicators: keep only these, in this order.
        drop_incomplete: drop any indicator with a missing value inside the
            window. The forecaster needs every month filled, and guessing a
            missing month would put made-up numbers into a real-data result.

    Returns:
        The panel and its month labels (``YYYY-MM``), one per row.
    """
    cells: dict[tuple[str, str, str], float] = {}
    months: set[str] = set()
    districts: dict[str, None] = {}
    found: dict[str, None] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            m = row["month"].strip()
            if (start and m < start) or (end and m > end):
                continue
            ind = row["indicator"].strip()
            if indicators is not None and ind not in indicators:
                continue
            d = row["district"].strip()
            months.add(m)
            districts.setdefault(d, None)
            found.setdefault(ind, None)
            raw = (row.get("value") or "").strip()
            cells[(m, d, ind)] = float(raw) if raw else np.nan

    month_list = sorted(months)
    ind_list = [i for i in (indicators or tuple(found)) if i in found]
    dist_list = sorted(districts)

    def column(d: str, ind: str) -> np.ndarray:
        return np.array([cells.get((m, d, ind), np.nan) for m in month_list])

    if drop_incomplete:
        ind_list = [
            ind
            for ind in ind_list
            if not any(np.isnan(column(d, ind)).any() for d in dist_list)
        ]
    if not ind_list:
        raise ValueError("no indicator is complete over the requested window")

    series = [SeriesKey(district=d, indicator=ind) for d in dist_list for ind in ind_list]
    values = np.column_stack([column(k.district, k.indicator) for k in series])
    if np.isnan(values).any():
        raise ValueError("missing values remain; pass drop_incomplete=True")
    month_of_year = np.array([int(m[5:7]) - 1 for m in month_list])
    return Panel(values=values, series=series, month=month_of_year), month_list


def append_months(
    panel: Panel, months: list[str], newer: Panel, newer_months: list[str]
) -> tuple[Panel, list[str]]:
    """Put a later table after an earlier one, leaving months in between as NaN.

    Only models that can skip unknown months (Moirai's ``predict_ahead``) may be
    given a panel with such a gap.
    """
    if newer_months[0] <= months[-1]:
        raise ValueError("the newer table must start after the older one ends")
    if set(newer.series) != set(panel.series):
        raise ValueError("the two tables cover different districts or services")
    labels = list(months)
    while labels[-1] < newer_months[-1]:
        year, month = int(labels[-1][:4]), int(labels[-1][5:7])
        labels.append(f"{year + month // 12:04d}-{month % 12 + 1:02d}")
    values = np.full((len(labels), panel.N), np.nan)
    values[: panel.T] = panel.values
    order = [newer.series.index(k) for k in panel.series]
    for row, label in zip(newer.values, newer_months):
        values[labels.index(label)] = row[order]
    month = np.array([int(m[5:7]) - 1 for m in labels])
    return Panel(values=values, series=list(panel.series), month=month), labels
