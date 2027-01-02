"""The prediction engine: patients per district in any 30-day window ahead.

Four guessers look at the same records, and the answer is their average on a log
scale:

* ``season``: the last two to four weeks, moved by how much this time of year
  usually rises or falls;
* ``learner``: a small regression trained on Kerala's own past windows;
* ``weeks`` and ``months``: Moirai, the pretrained transformer, reading the last
  128 weeks and the last 64 thirty-day blocks. The usual shape of the year is
  taken out before Moirai looks and put back afterwards.

For windows opening later, a fifth joins in: ``usual``, the middle of the same
dates in the last five years.

Everything is re-estimated from records older than the day the guess is made.
Days are counted from the start of the record. ``e`` is always the first
unknown day, ``gap`` how many days after ``e`` the window opens.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .daily import DailyRecord
from .panel import Panel, SeriesKey

WINDOW = 30
YEAR = 365.25
USUAL_YEARS = 5
PULL = 0.5  # how much of the usual seasonal change is applied
GAPS = (0, 15, 30, 60, 90, 120, 180, 270, 365)


def log(x):
    return np.log1p(np.maximum(x, 0.0))


class Features:
    """What can be read off a record at each day, cached because it is reused."""

    def __init__(self, record: DailyRecord):
        self.r = record
        self.state = record._sum_full.sum(1)
        self.year_day = np.array([record.day(i).timetuple().tm_yday - 1 for i in range(record.days + 800)])
        smooth = np.convolve(record.full.sum(1), np.ones(WINDOW), "same")
        self.smooth = log(smooth)
        self.recent = lru_cache(maxsize=None)(self._recent)
        self.shape = lru_cache(maxsize=None)(self._shape)

    def window(self, a: int, n: int = WINDOW) -> np.ndarray:
        return self.r.total(a, a + n)

    def _past(self, e: int, start: int) -> list[int]:
        """Starts of the same window in earlier years, wholly before ``e``."""
        out, y = [], 1
        while start - round(YEAR * y) >= 0:
            s = start - round(YEAR * y)
            if s + WINDOW <= e:
                out.append(s)
            y += 1
        return out

    def usual(self, e: int, start: int) -> np.ndarray:
        """``(5 years, districts)``: the same 30 days in the latest known years."""
        return np.array([self.window(s) for s in self._past(e, start)[:USUAL_YEARS]])

    def growth(self, e: int, gap: int) -> tuple[float, float]:
        """Usual log change from the last 14 and 30 days to the window, state-wide."""
        a, b = [], []
        y = 1
        while e - round(YEAR * y) - WINDOW >= 0:
            s = e - round(YEAR * y)
            y += 1
            if s + gap + WINDOW > e:
                continue
            ahead = log(self.state[s + gap + WINDOW] - self.state[s + gap])
            a.append(ahead - log((self.state[s] - self.state[s - 14]) / 14 * WINDOW))
            b.append(ahead - log(self.state[s] - self.state[s - WINDOW]))
        return float(np.mean(a)), float(np.mean(b))

    def _shape(self, e: int) -> np.ndarray:
        """Usual log shape of the year (366 values around 0) from years before ``e``."""
        total, count, hi = np.zeros(366), np.zeros(366), e - WINDOW // 2 - 1
        while hi - 365 >= 0:
            v, at = self.smooth[hi - 365 : hi], self.year_day[hi - 365 : hi]
            np.add.at(total, at, v - v.mean())
            np.add.at(count, at, 1)
            hi -= 365
        total /= np.maximum(count, 1)
        total[365] = total[364]
        return total

    def _recent(self, e: int) -> dict[str, np.ndarray]:
        rate = lambda a, b: self.r.rate(e - a, e - b) * WINDOW  # noqa: E731
        return {
            "d7": rate(7, 0), "d14": rate(14, 0), "d30": rate(30, 0),
            "before": rate(60, 30), "quarter": rate(120, 30),
            "year": self.r.total(e - 365, e) / 365 * WINDOW,
        }

    def table(self, e: int, gap: int) -> np.ndarray:
        """Inputs of the learner, one row per district. Column 0 is its anchor."""
        q, n = self.recent(e), len(self.r.districts)
        g14, g30 = self.growth(e, gap)
        usual = log(np.median(self.usual(e, e + gap), axis=0))
        anchor = log(q["d30"])
        s = {k: log(v.sum()) for k, v in q.items()}
        at = 2 * np.pi * self.year_day[e + gap] / 365
        own = [
            anchor, log(q["d7"]) - log(q["d14"]), log(q["d14"]) - anchor,
            anchor - log(q["before"]), log(q["quarter"]) - anchor, log(q["year"]) - anchor,
            usual - anchor,
        ]
        shared = [
            g14, g30, s["d7"] - s["d14"], s["d14"] - s["d30"], s["d30"] - s["before"],
            log(np.expm1(usual).sum()) - s["d30"], np.sin(at), np.cos(at),
        ]
        return np.column_stack([*own, *(np.full(n, x) for x in shared)])


def season_guess(f: Features, e: int, gap: int, pull: float = PULL) -> np.ndarray:
    q = f.recent(e)
    g14, g30 = f.growth(e, gap)
    return np.expm1(0.7 * (log(q["d14"]) + pull * g14) + 0.3 * (log(q["d30"]) + pull * g30))


class Learner:
    """Ridge regression on log change, pooled over districts."""

    def __init__(self, strength: float = 3000.0):
        self.strength = strength

    def fit(self, f: Features, origins, e: int, gap: int) -> "Learner":
        use = [t for t in origins if t + gap + WINDOW <= e]
        x = np.vstack([f.table(t, gap) for t in use])
        y = np.concatenate([log(f.window(t + gap)) for t in use]) - x[:, 0]
        self.mean, self.sd = x.mean(0), x.std(0) + 1e-6
        z = (x - self.mean) / self.sd
        self.base = y.mean()
        self.w = np.linalg.solve(z.T @ z + self.strength * np.eye(z.shape[1]), z.T @ (y - self.base))
        return self

    def guess(self, f: Features, e: int, gap: int) -> np.ndarray:
        x = f.table(e, gap)
        return np.maximum(np.expm1(x[:, 0] + self.base + (x - self.mean) / self.sd @ self.w), 0)


def moirai_guess(
    model, f: Features, e: int, gaps, *, days: int, blocks: int, pull: float = PULL
) -> np.ndarray:
    """``(gaps, districts)``: Moirai reading ``blocks`` past steps of ``days`` days."""
    r, n = f.r, min(blocks, e // days)
    shape = f.shape(e)
    edges = e - days * np.arange(n, -1, -1)
    season = np.exp(pull * np.array([shape[f.year_day[a : a + days]].mean() for a in edges[:-1]]))
    values = np.array([r.rate(a, a + days) * days for a in edges[:-1]])
    steps = -(-(max(gaps) + WINDOW) // days)
    panel = Panel(values / season[:, None], [SeriesKey(d, "x") for d in r.districts])
    q = model.predict_ahead(panel, n, steps, (0.5,))[:, :, 0]
    ahead = np.array([shape[f.year_day[e + h * days : e + (h + 1) * days]].mean() for h in range(steps)])
    per_day = np.repeat(q * np.exp(pull * ahead)[:, None] / days, days, axis=0)
    return np.array([per_day[g : g + WINDOW].sum(0) for g in gaps])


# ------------------------------------------------- putting the guesses together

MEMBERS = ("season", "learner", "weeks", "months", "usual")
LEARN_UP_TO = 60  # the learner has too few past examples to look further ahead
REFIT_DAYS = 30
MIN_PAST = 20  # past guesses needed before a range is trusted


def blend_weights(gap: int) -> np.ndarray:
    """How much each of :data:`MEMBERS` counts, by how far ahead the window opens.

    The first four always count the same. The calendar's say grows from nothing to
    30% for windows opening three months out: nearby, the last weeks know better.
    """
    calendar = 0.3 * min(1.0, gap / 90)
    return np.array([(1 - calendar) / 4] * 4 + [calendar])


def run_members(record: DailyRecord, model, origins, gaps, *, learn_from: int) -> np.ndarray:
    """Every guesser at every origin: ``(members, origins, gaps, districts)``.

    ``learn_from`` is the first day with enough daily reports behind it. A member
    that can't answer (too little history) is left as NaN.
    """
    f = Features(record)
    ready = [
        t for t in range(learn_from, record.days - WINDOW, 3)
        if record.reported(t - 14, t) >= 0.5 and record.reported(t - WINDOW, t) >= 0.5
    ]
    out = np.full((len(MEMBERS), len(origins), len(gaps), len(record.districts)), np.nan)
    fitted: dict[int, tuple[int, Learner]] = {}
    for a, e in enumerate(origins):
        for b, g in enumerate(gaps):
            out[0, a, b] = season_guess(f, e, g)
            out[4, a, b] = np.median(f.usual(e, e + g), axis=0)
            if g > LEARN_UP_TO:
                continue
            if g not in fitted or e - fitted[g][0] >= REFIT_DAYS:
                if sum(t + g + WINDOW <= e for t in ready) >= 60:
                    fitted[g] = (e, Learner().fit(f, ready, e, g))
            if g in fitted:
                out[1, a, b] = fitted[g][1].guess(f, e, g)
        out[2, a] = moirai_guess(model, f, e, gaps, days=7, blocks=128)
        out[3, a] = moirai_guess(model, f, e, gaps, days=WINDOW, blocks=64)
    return out


def combine(members: np.ndarray, gaps) -> np.ndarray:
    """Weighted middle of the guessers on the log scale: ``(origins, gaps, districts)``."""
    w = np.stack([blend_weights(g) for g in gaps], axis=1)[:, None, :, None]
    w = np.where(np.isfinite(members), w, 0.0)
    return np.expm1((w * log(np.nan_to_num(members))).sum(0) / w.sum(0))


SMALL = 5.0


def spread(mid: np.ndarray) -> np.ndarray:
    """Small counts bounce around more than big ones, so their misses are judged wider."""
    return np.sqrt(1.0 + SMALL / (mid + 1.0))


def past_misses(mid, truth, ends, e: int) -> np.ndarray:
    """Standardised log misses of guesses whose window had closed before day ``e``."""
    done = ends <= e
    z = (log(truth[done]) - log(mid[done])) / spread(mid[done])
    return z[np.isfinite(z)]


def likely_range(mid: np.ndarray, misses: np.ndarray, coverage: float = 0.8):
    """Low and high ends that held ``coverage`` of the past misses."""
    lo, hi = np.quantile(misses, [(1 - coverage) / 2, (1 + coverage) / 2])
    c, s = log(mid), spread(mid)
    return np.maximum(np.expm1(c + lo * s), 0), np.maximum(np.expm1(c + hi * s), 0)


def chance_above(mid: np.ndarray, level: np.ndarray, misses: np.ndarray) -> np.ndarray:
    """Share of past misses that would have carried the count above ``level``."""
    need = (log(np.floor(level) + 0.5) - log(mid)) / spread(mid)
    above = np.array([(misses > x).sum() for x in np.atleast_1d(need)])
    return (above + 0.5) / (misses.size + 1)
