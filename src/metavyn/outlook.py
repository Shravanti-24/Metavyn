"""The next-30-days outlook: what the website shows for any date you pick.

The engine guesses whole months, because the records are whole months. A 30-day
window usually straddles two of them, so the website adds up the matching share
of each month's guess (:func:`window_total`).

How far ahead a month is decides how it is guessed:

* one or two months ahead: Moirai alone;
* three or more: halfway between Moirai and the usual count for that calendar
  month (the median of its last five years). Moirai drifts toward "same as
  lately" when it looks far ahead, and the calendar pulls it back.

That rule was chosen on forecasts made in 2020-2022 and then checked on
2023-2025. The likely range is stretched or shrunk until it would have held the
truth 80% of the time, using only months already known at that point.
"""

from __future__ import annotations

import calendar
from datetime import date, timedelta

import numpy as np

from .panel import Panel

OUTLOOK_VERSION = 1
WINDOW_DAYS = 30
BLEND_FROM = 2  # index of the first month ahead that is blended (0 = next month)
TYPICAL_YEARS = 5
COVERAGE = 0.8
MIN_ORIGINS = 12  # past guesses needed before the range is adjusted
MIN_SPREAD = 0.1  # smallest half-range, in log1p units, before adjusting


def month_index(first_month: str, day: date) -> int:
    """How many months ``day`` is after ``first_month`` (``YYYY-MM``)."""
    return (day.year - int(first_month[:4])) * 12 + day.month - int(first_month[5:7])


def window_shares(start: date, days: int = WINDOW_DAYS) -> list[tuple[int, int, float]]:
    """``(year, month, share of that month)`` for the window beginning on ``start``."""
    out: list[tuple[int, int, float]] = []
    day, left = start, days
    while left > 0:
        length = calendar.monthrange(day.year, day.month)[1]
        used = min(left, length - day.day + 1)
        out.append((day.year, day.month, used / length))
        day, left = day + timedelta(days=used), left - used
    return out


def window_total(first_month: str, start: date, by_month: dict[int, float]) -> float | None:
    """Add up the window's share of each month; ``None`` if a month is missing."""
    total = 0.0
    for year, month, share in window_shares(start):
        value = by_month.get(month_index(first_month, date(year, month, 1)))
        if value is None:
            return None
        total += share * value
    return total


def typical(values: np.ndarray, t: int, target: int) -> np.ndarray:
    """Median of the same calendar month over its last known years before ``t``."""
    past = values[[s for s in range(target % 12, min(t, len(values)), 12)]]
    out = np.full(values.shape[1], np.nan)
    for j in range(values.shape[1]):
        known = past[np.isfinite(past[:, j]), j][-TYPICAL_YEARS:]
        if known.size:
            out[j] = np.median(known)
    return out


def _log(a: np.ndarray) -> np.ndarray:
    return np.log1p(np.maximum(a, 0.0))


def build_outlook(
    panel: Panel,
    months: list[str],
    model,
    *,
    first_origin: int,
    show_from: int,
    horizon: int = 24,
    test_until: int,
    source: str = "",
    whole: str = "Kerala",
) -> dict:
    """Guess ahead from every month, so the website can answer for any date.

    Args:
        panel: counts; months with no record are NaN rows.
        model: anything with ``predict_ahead(panel, t, horizon, quantiles)``.
        first_origin: earliest month guesses are made from (they feed the range).
        show_from: earliest month the website offers.
        test_until: accuracy is reported on guesses made in
            ``show_from .. test_until - 1`` for months before ``test_until``.
        whole: name for the sum of all districts.
    """
    T, N = panel.values.shape
    districts, indicators = panel.districts(), panel.indicators()
    places = [whole, *districts]
    keys = [(p, i) for p in places for i in indicators]
    # One row per shown series, saying which panel columns it adds up.
    adds = np.array(
        [[k.indicator == i and p in (whole, k.district) for k in panel.series] for p, i in keys],
        dtype=float,
    )
    actual = panel.values @ adds.T  # NaN wherever a month is missing

    # Guess only from months whose previous month is known. Dates inside a gap in
    # the records use the last guess made before the gap.
    known = np.isfinite(panel.values).all(axis=1)
    origins = [t for t in range(first_origin, T + 1) if known[t - 1]]
    shape = (len(origins), horizon, len(keys))
    mid, low, high, moirai, usual = (np.full(shape, np.nan) for _ in range(5))
    for a, t in enumerate(origins):
        q = model.predict_ahead(panel, t, horizon, (0.1, 0.5, 0.9))  # (H, N, 3)
        usual_t = np.stack([typical(panel.values, t, t + h) for h in range(horizon)])
        ours = q[:, :, 1].copy()
        ours[BLEND_FROM:] = (ours[BLEND_FROM:] + usual_t[BLEND_FROM:]) / 2
        moirai[a], usual[a] = q[:, :, 1] @ adds.T, usual_t @ adds.T
        mid[a] = ours @ adds.T
        centre = _log(moirai[a])
        # Adding the districts' ranges assumes they all miss the same way, which
        # is too wide for the state; the adjustment below corrects that.
        low[a] = np.maximum(centre - _log(q[:, :, 0] @ adds.T), MIN_SPREAD)
        high[a] = np.maximum(_log(q[:, :, 2] @ adds.T) - centre, MIN_SPREAD)

    # How many half-ranges away the truth fell, for every past guess.
    missed = np.full(shape, np.nan)
    for a, t in enumerate(origins):
        for h in range(min(horizon, T - t)):
            gap = _log(actual[t + h]) - _log(mid[a, h])
            missed[a, h] = np.where(gap >= 0, gap / high[a, h], -gap / low[a, h])

    group = np.array([(p == whole, i) for p, i in keys], dtype=object)
    groups = [
        np.flatnonzero([bool(g[0]) == state and g[1] == i for g in group])
        for state in (True, False)
        for i in indicators
    ]
    lo, hi = np.full(shape, np.nan), np.full(shape, np.nan)
    for a, t in enumerate(origins):
        for h in range(horizon):
            usable = [b for b, s in enumerate(origins) if s + h < t]
            for cols in groups:
                seen = missed[np.ix_(usable, [h], cols)] if usable else np.empty(0)
                seen = seen[np.isfinite(seen)]
                enough = seen.size >= MIN_ORIGINS * len(cols)
                stretch = np.quantile(seen, COVERAGE) if enough else 1.0
                c = _log(mid[a, h, cols])
                lo[a, h, cols] = np.expm1(np.maximum(c - stretch * low[a, h, cols], 0))
                hi[a, h, cols] = np.expm1(c + stretch * high[a, h, cols])

    def score(indicator: str, h: int) -> dict:
        """Accuracy on the test months, as a share of the patients who came."""
        rows = [a for a, t in enumerate(origins) if show_from <= t and t + h < test_until]
        d = [j for j, (p, i) in enumerate(keys) if i == indicator and p != whole]
        s = keys.index((whole, indicator))
        truth = np.stack([actual[origins[a] + h] for a in rows])
        last = np.stack([actual[origins[a] - 1] for a in rows])

        def miss(guess: np.ndarray, cols) -> float:
            return round(float(np.abs(guess[:, cols] - truth[:, cols]).sum() / truth[:, cols].sum()), 3)

        ours = mid[rows, h]
        inside = (truth >= lo[rows, h]) & (truth <= hi[rows, h])
        return {
            "guesses": len(rows),
            "ours": miss(ours, d),
            "moirai_alone": miss(moirai[rows, h], d),
            "copy_last_month": miss(last, d),
            "usual_for_month": miss(usual[rows, h], d),
            "state_ours": miss(ours, [s]),
            "state_copy_last_month": miss(last, [s]),
            "inside_range": round(float(inside[:, d].mean()), 3),
            "state_inside_range": round(float(inside[:, s].mean()), 3),
        }

    def column(a: np.ndarray) -> list:
        return [None if not np.isfinite(x) else round(float(x), 1) for x in a]

    guesses = {}
    for a, t in enumerate(origins):
        if t < show_from:
            continue
        # Needed until the next guess takes over, plus the month a window spills into.
        ahead = horizon if t == T else min(horizon, origins[a + 1] - t + 1)
        guesses[str(t)] = {
            f"{p}|{i}": {
                "mid": column(mid[a, :ahead, j]),
                "low": column(lo[a, :ahead, j]),
                "high": column(hi[a, :ahead, j]),
                "usual": column(usual[a, :ahead, j]),
            }
            for j, (p, i) in enumerate(keys)
        }

    return {
        "version": OUTLOOK_VERSION,
        "source": source,
        "whole": whole,
        "districts": districts,
        "indicators": indicators,
        "months": months,
        "missing_months": [m for m, row in zip(months, actual) if not np.isfinite(row).all()],
        "show_from": show_from,
        "newest_origin": T,
        "horizon": horizon,
        "test_period": [months[show_from], months[test_until - 1]],
        "actual": {f"{p}|{i}": column(actual[:, j]) for j, (p, i) in enumerate(keys)},
        "guesses": guesses,
        "tests": {i: [score(i, h) for h in range(min(12, horizon))] for i in indicators},
    }


def outlook_for(outlook: dict, start: date, place: str, indicator: str) -> dict:
    """The 30 days from ``start``: guess, likely range, usual count, and truth if known.

    Raises:
        ValueError: if the window runs outside what the file covers.
    """
    first = outlook["months"][0]
    m = month_index(first, start)
    last_needed = month_index(first, start + timedelta(days=WINDOW_DAYS - 1))
    origin = max((int(t) for t in outlook["guesses"] if int(t) <= m), default=m)
    if m < outlook["show_from"] or last_needed >= outlook["newest_origin"] + outlook["horizon"]:
        raise ValueError(f"{start} is outside the dates this outlook covers")
    key = f"{place}|{indicator}"
    g = outlook["guesses"][str(origin)][key]
    actual = {i: v for i, v in enumerate(outlook["actual"][key]) if v is not None}
    return {
        **{
            name: window_total(first, start, {origin + i: v for i, v in enumerate(g[name])})
            for name in ("mid", "low", "high", "usual")
        },
        "happened": window_total(first, start, actual),
        "known_until": outlook["months"][origin - 1],
        "months_ahead": last_needed - origin + 1,
    }
