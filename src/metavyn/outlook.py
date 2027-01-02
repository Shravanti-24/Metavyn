"""The next-30-days outlook: one file that answers for any date the website offers.

Guesses are made ahead of time (:mod:`metavyn.next30`) from a fresh start every
week, and stored with a likely range and the chance of passing the usual level.
Each start uses only records older than itself, so every past guess is a fair
test and doubles as the track record.

:func:`outlook_for` reads the file without running any model, so the free host
only needs numpy.
"""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np

from .daily import DailyRecord
from .next30 import (
    MIN_PAST, WINDOW, chance_above, combine, likely_range, past_misses, run_members,
)

OUTLOOK_VERSION = 2
WINDOW_DAYS = WINDOW
EVERY = 7  # days between two starts; the first of each month is added
PAST_GAPS = (0, 15)  # windows opening 0 and 15 days after a past start
AHEAD_STEP = 15
CALIBRATED = (0, 15, 30, 60, 90, 120, 180, 270, 365)  # gaps whose past misses are measured
HIGH_SHARE = 0.75  # "high" is a level passed in only one of four recent years
FIELDS = ("mid", "low", "high", "usual", "high_level", "chance_usual", "chance_high")


def _nearest(gap: int) -> int:
    return min(range(len(CALIBRATED)), key=lambda i: abs(CALIBRATED[i] - gap))


def _levels(f, e: int, start: int) -> np.ndarray:
    """``(2, districts + state)``: usual (middle year) and high (upper-quarter) level."""
    past = f.usual(e, start)
    past = np.column_stack([past, past.sum(1)])
    return np.array([np.median(past, axis=0), np.quantile(past, HIGH_SHARE, axis=0)])


def _with_state(a: np.ndarray) -> np.ndarray:
    return np.concatenate([a, a.sum(-1, keepdims=True)], axis=-1)


def illness_outlook(
    record: DailyRecord, model, *, learn_from: int, show_from: int, ahead_days: int = 730
) -> dict:
    """Guesses, ranges, chances and the track record for one illness.

    Args:
        learn_from: first day with about six weeks of daily reports behind it.
        show_from: first day the website offers.
        ahead_days: how far past the newest record the last window may open.
    """
    from .next30 import Features

    f = Features(record)
    now = record.days
    firsts = [i for i in range(learn_from, now) if record.day(i).day == 1]
    origins = sorted({*range(now, learn_from, -EVERY), *firsts})
    origins = [
        e for e in origins
        if e == now or (record.reported(e - 14, e) >= 0.5 and record.reported(e - 30, e) >= 0.5)
    ]
    ends = np.array(origins)
    mids = combine(run_members(record, model, origins, CALIBRATED, learn_from=learn_from), CALIBRATED)
    mids = _with_state(mids)
    truth = np.full_like(mids, np.nan)
    for a, e in enumerate(origins):
        for b, g in enumerate(CALIBRATED):
            if e + g + WINDOW <= now:
                truth[a, b] = _with_state(f.window(e + g))

    N = mids.shape[-1]
    groups = (np.arange(N - 1), np.array([N - 1]))  # districts together, the state alone

    def finish(e: int, gap: int, mid: np.ndarray) -> np.ndarray:
        b = _nearest(gap)
        usual, high = _levels(f, e, e + gap)
        out = np.full((len(FIELDS), N), np.nan)
        out[0], out[3], out[4] = mid, usual, high
        for cols in groups:
            z = past_misses(mids[:, b][:, cols], truth[:, b][:, cols], ends + CALIBRATED[b] + WINDOW, e)
            if z.size < MIN_PAST * len(cols):
                continue
            out[1, cols], out[2, cols] = likely_range(mid[cols], z)
            out[5, cols] = chance_above(mid[cols], usual[cols], z)
            out[6, cols] = chance_above(mid[cols], high[cols], z)
        return out

    shown = [a for a, e in enumerate(origins) if e >= show_from]
    held = []
    for b, g in enumerate(CALIBRATED):
        inside = []
        for a in shown:
            if np.isfinite(truth[a, b]).all():
                got = finish(origins[a], g, mids[a, b])
                ok = (truth[a, b] >= np.floor(got[1])) & (truth[a, b] <= np.ceil(got[2]))
                inside.append(np.where(np.isfinite(got[1]), ok, np.nan))
        inside = np.array(inside) if inside else np.full((1, N), np.nan)
        pair = [inside[:, :-1], inside[:, -1]]
        held.append([round(float(np.nanmean(x)), 3) if np.isfinite(x).any() else None for x in pair])
    past = np.stack([
        [finish(origins[a], g, mids[a, CALIBRATED.index(g)]) for g in PAST_GAPS] for a in shown
    ])  # (starts, gaps, fields, places)
    gaps = tuple(range(0, ahead_days + 1, AHEAD_STEP))
    far = _with_state(combine(run_members(record, model, [now], gaps, learn_from=learn_from), gaps))[0]
    ahead = np.stack([finish(now, g, far[i]) for i, g in enumerate(gaps)])
    return {
        "origins": [origins[a] for a in shown], "gaps": gaps, "past": past, "ahead": ahead,
        "all_origins": origins, "mids": mids, "truth": truth, "held": held, "features": f,
    }


def track_record(r: dict, record: DailyRecord, first: int, last: int) -> dict:
    """How the guesses did for windows opening from day ``first`` and closing by ``last``."""
    a = [i for i, e in enumerate(r["origins"]) if e >= first and e + WINDOW <= last]
    f = r["features"]
    start = [r["origins"][i] for i in a]
    truth = np.stack([_with_state(f.window(e)) for e in start])
    copy = np.stack([_with_state(f.recent(e)["d30"]) for e in start])
    g = {name: r["past"][a, 0, k] for k, name in enumerate(FIELDS)}

    def miss(x, cols) -> float:
        return round(float(np.abs(x[:, cols] - truth[:, cols]).sum() / truth[:, cols].sum()), 3)

    N = truth.shape[1]
    out = {"from": str(record.day(start[0])), "to": str(record.day(start[-1] + WINDOW - 1)), "guesses": len(a)}
    for name, cols in (("district", slice(0, N - 1)), ("state", slice(N - 1, N))):
        y, p = truth[:, cols], g["chance_usual"][:, cols]
        above = y > g["usual"][:, cols]
        high, ph = y > g["high_level"][:, cols], g["chance_high"][:, cols]
        out[name] = {
            "ours": miss(g["mid"], cols),
            "copy_last_30_days": miss(copy, cols),
            "usual": miss(g["usual"], cols),
            "inside_range": round(float(((y >= np.floor(g["low"][:, cols])) & (y <= np.ceil(g["high"][:, cols]))).mean()), 3),
            "above_usual_called_right": round(float(((p > 0.5) == above).mean()), 3),
            "above_usual_if_copied": round(float(((copy[:, cols] > g["usual"][:, cols]) == above).mean()), 3),
            # Of the times we said 0-20%, 20-40% ... how often it happened.
            "chances": [
                [round(float(p[k].mean()), 3), round(float(above[k].mean()), 3), int(k.sum())]
                for lo in (0, 0.2, 0.4, 0.6, 0.8)
                for k in [(p >= lo) & (p < lo + 0.2 + (lo == 0.8))] if k.any()
            ],
            "brier": round(float(((p - above) ** 2).mean()), 3),
            "high_brier": round(float(((ph - high) ** 2).mean()), 3),
            "high_brier_base": round(float(high.mean() * (1 - high.mean())), 3),
        }
    return out


def by_days_ahead(r: dict, record: DailyRecord, first: int) -> list[dict]:
    """Average miss by how many days after the newest count the window opens."""
    out = []
    for b, g in enumerate(CALIBRATED):
        a = [i for i, e in enumerate(r["all_origins"]) if e >= first and e + g + WINDOW <= record.days]
        if not a:
            continue
        mid, truth = r["mids"][a, b], r["truth"][a, b]
        miss = [
            round(float(np.abs(mid[:, c] - truth[:, c]).sum() / truth[:, c].sum()), 3)
            for c in (slice(0, -1), slice(-1, None))
        ]
        years = f"{record.day(first).year} to {record.day(record.days - 1).year}"
        held = r["held"][b]
        out.append({
            "days_ahead": g, "years": years, "district": miss[0], "state": miss[1],
            "district_in_range": held[0], "state_in_range": held[1],
        })
    return out


def monthly_track(r: dict, record: DailyRecord, name: str, whole: str, exam_from: int) -> list[dict]:
    """One finished prediction a month (from the 1st) for every place, against the truth."""
    places, f, rows = [*record.districts, whole], r["features"], []
    for a, e in enumerate(r["origins"]):
        if record.day(e).day != 1 or e + WINDOW > record.days:
            continue
        actual, copied = _with_state(f.window(e)), _with_state(f.recent(e)["d30"])
        for j, place in enumerate(places):
            g = dict(zip(FIELDS, r["past"][a, 0, :, j]))
            rows.append({
                "start": str(record.day(e)), "place": place, "indicator": name,
                **{k: round(float(g[k]), 1) for k in ("mid", "low", "high", "usual")},
                "copy_last": round(float(copied[j]), 1), "actual": round(float(actual[j]), 1),
                "exam": e >= exam_from,
            })
    return rows


WATCH = 4  # districts missed the same way before the alarm rings (chance gives 1 or 2)
SMALL_MISS = 10  # patients; smaller misses never count


def diary(track: list[dict], whole: str) -> list[dict]:
    """What the alarm says each month, from that month's finished predictions.

    ``severity`` is the largest share of districts that missed in one direction.
    The engine is not corrected after a miss: tried on 2022-2025, that made the
    next guesses slightly worse. So the decision is ``none`` or ``watch``.
    """
    by_month: dict[str, list[dict]] = {}
    for row in track:
        by_month.setdefault(row["start"][:7], []).append(row)
    out = []
    for month, rows in sorted(by_month.items()):
        state = next(x for x in rows if x["place"] == whole)
        rows = [x for x in rows if x["place"] != whole]
        big = [x for x in rows if abs(x["actual"] - x["mid"]) >= SMALL_MISS]
        over = [x["place"] for x in big if x["actual"] > x["high"]]
        under = [x["place"] for x in big if x["actual"] < x["low"]]
        moved, word = (over, "more") if len(over) >= len(under) else (under, "fewer")
        outside = not state["low"] <= state["actual"] <= state["high"]
        rings = len(moved) >= WATCH or outside
        why = (
            f"{len(moved)} of {len(rows)} districts had {word} patients than the likely range"
            if moved else "no district was far outside its likely range"
        )
        if outside:
            why += f"; so did {whole} as a whole" if moved and (
                (state["actual"] > state["high"]) == (word == "more")
            ) else f"; {whole} as a whole fell outside its range"
        out.append({
            "month": month, "indicator": state["indicator"], "severity": round(len(moved) / len(rows), 2),
            "districts_moved": moved, "tier": "watch" if rings else "none", "why": why,
        })
    return out


def _clean(a: np.ndarray, digits: int) -> list:
    return [None if not math.isfinite(x) else round(float(x), digits) for x in a]


def write_outlook(
    results: dict[str, tuple[DailyRecord, dict]], *, source: str, whole: str, tests: dict,
    exam_from: date = date.max,
) -> dict:
    """The JSON the website reads, from one result per illness."""
    record = next(iter(results.values()))[0]
    places = [*record.districts, whole]
    guesses, daily = {}, {}
    show = min(r["origins"][0] for _, r in results.values()) - 366
    for name, (rec, r) in results.items():
        every = _with_state(rec.full)[show:]
        for j, p in enumerate(places):
            digits = [1, 1, 1, 1, 1, 3, 3]
            daily[f"{p}|{name}"] = _clean(every[:, j], 1)
            guesses[f"{p}|{name}"] = {
                "past": [[_clean_row(r["past"][a, b, :, j], digits) for b in range(len(PAST_GAPS))]
                         for a in range(len(r["origins"]))],
                "ahead": [_clean_row(row[:, j], digits) for row in r["ahead"]],
            }
    first = next(iter(results.values()))[1]
    track, diaries = [], []
    for name, (rec, r) in results.items():
        rows = monthly_track(r, rec, name, whole, (exam_from - rec.first).days)
        track += rows
        diaries += diary(rows, whole)
    return {
        "version": OUTLOOK_VERSION, "source": source, "whole": whole,
        "districts": record.districts, "indicators": list(results),
        "fields": FIELDS, "known_until": str(record.day(record.days - 1)),
        "daily_from": str(record.day(show)), "daily": daily,
        "first_start": str(record.day(first["origins"][0])),
        "last_start": str(record.day(record.days + first["gaps"][-1])),
        "track": track, "diary": diaries,
        "starts": [str(record.day(e)) for e in first["origins"]],
        "past_gaps": PAST_GAPS, "ahead_gaps": first["gaps"], "guesses": guesses, "tests": tests,
    }


def _clean_row(row, digits) -> list:
    return [None if not math.isfinite(x) else round(float(x), d) for x, d in zip(row, digits)]


# ------------------------------------------------------------ reading the file


def offered_dates(outlook: dict) -> tuple[date, date]:
    """First and last start date the file can answer for."""
    newest = date.fromisoformat(outlook["starts"][-1])
    return date.fromisoformat(outlook["starts"][0]), newest + timedelta(days=outlook["ahead_gaps"][-1])


def _between(rows, gaps, gap: int) -> list:
    """Read off a guess for a gap that falls between two stored ones."""
    hi = next(i for i, g in enumerate(gaps) if g >= gap)
    if gaps[hi] == gap:
        return rows[hi]
    lo = hi - 1
    w = (gap - gaps[lo]) / (gaps[hi] - gaps[lo])
    return [None if a is None or b is None else a + w * (b - a) for a, b in zip(rows[lo], rows[hi])]


def actual_total(outlook: dict, start: date, place: str, indicator: str) -> float | None:
    """Patients counted in the 30 days from ``start``; ``None`` if they aren't over yet."""
    i = (start - date.fromisoformat(outlook["daily_from"])).days
    days = outlook["daily"][f"{place}|{indicator}"]
    if i < 0 or i + WINDOW_DAYS > len(days):
        return None
    return sum(days[i : i + WINDOW_DAYS])


def outlook_for(outlook: dict, start: date, place: str, indicator: str) -> dict:
    """The 30 days from ``start``: guess, range, usual level, chances, and truth if known.

    Raises:
        ValueError: if ``start`` is outside the dates the file covers.
    """
    first, last = offered_dates(outlook)
    if not first <= start <= last:
        raise ValueError(f"{start} is outside the dates this outlook covers")
    stored = outlook["guesses"][f"{place}|{indicator}"]
    starts = [date.fromisoformat(s) for s in outlook["starts"]]
    a = max(i for i, s in enumerate(starts) if s <= start)
    gap = (start - starts[a]).days
    newest = a == len(starts) - 1
    # A hole in the daily reports can leave more than two weeks between starts.
    gaps = outlook["ahead_gaps"] if newest else outlook["past_gaps"]
    rows = stored["ahead"] if newest else stored["past"][a]
    row = _between(rows, gaps, min(gap, gaps[-1]))
    return {
        **dict(zip(outlook["fields"], row)),
        "happened": actual_total(outlook, start, place, indicator),
        "known_until": starts[a] - timedelta(days=1),
        "days_ahead": gap,
    }
