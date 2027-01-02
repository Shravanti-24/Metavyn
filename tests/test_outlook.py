from datetime import date

import numpy as np
import pytest

from metavyn.hmis import append_months
from metavyn.outlook import build_outlook, outlook_for, typical, window_shares, window_total
from metavyn.panel import Panel, SeriesKey

SERIES = [SeriesKey(d, "cases") for d in ("A", "B")]


def labels(first_year: int, n: int) -> list[str]:
    return [f"{first_year + i // 12}-{i % 12 + 1:02d}" for i in range(n)]


class LastKnown:
    """Stands in for Moirai: repeats the last known month."""

    def __init__(self):
        self.asked = []

    def predict_ahead(self, panel, t, horizon, quantiles):
        self.asked.append(t)
        last = panel.values[t - 1]
        assert np.isfinite(last).all()
        q = np.stack([last * 0.5, last, last * 1.5], axis=-1)
        return np.repeat(q[None], horizon, axis=0)


def make(values: np.ndarray, horizon: int = 8):
    months = labels(2016, len(values))
    return build_outlook(
        Panel(values=values, series=SERIES), months, LastKnown(),
        first_origin=24, show_from=36, horizon=horizon, test_until=60,
    )


def counts(n: int = 66) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.poisson(50, size=(n, 2)).astype(float)


def test_a_window_always_covers_thirty_days():
    for start in (date(2027, 1, 2), date(2027, 1, 31), date(2028, 2, 1), date(2027, 2, 1)):
        shares = window_shares(start)
        import calendar
        days = sum(s * calendar.monthrange(y, m)[1] for y, m, s in shares)
        assert days == pytest.approx(30)
    # A whole February plus two days of March.
    assert [(y, m) for y, m, _ in window_shares(date(2027, 2, 1))] == [(2027, 2), (2027, 3)]
    assert len(window_shares(date(2027, 1, 31))) == 3


def test_window_total_needs_every_month():
    assert window_total("2027-01", date(2027, 1, 2), {0: 31.0, 1: 28.0}) == pytest.approx(30)
    assert window_total("2027-01", date(2027, 1, 31), {0: 31.0, 1: 28.0}) is None


def test_typical_ignores_unknown_years_and_the_future():
    v = np.arange(48, dtype=float)[:, None]
    v[24] = np.nan
    assert typical(v, 36, 36)[0] == np.median([0, 12])  # month 36 itself is not used


def test_every_offered_date_gets_an_answer_even_inside_a_gap():
    v = counts()
    v[60:63] = np.nan  # three months nobody has
    o = make(v)
    assert o["missing_months"] == ["2021-01", "2021-02", "2021-03"]
    assert "61" not in o["guesses"] and "62" not in o["guesses"]
    for m in range(36, 66 + 8 - 2):
        for d in (1, 15, 28):
            g = outlook_for(o, date(2016 + m // 12, m % 12 + 1, d), "Kerala", "cases")
            assert 0 <= g["low"] <= g["mid"] <= g["high"]
    inside = outlook_for(o, date(2021, 3, 10), "A", "cases")
    assert inside["known_until"] == "2020-12" and inside["months_ahead"] == 4
    with pytest.raises(ValueError):
        outlook_for(o, date(2018, 12, 1), "A", "cases")
    with pytest.raises(ValueError):
        outlook_for(o, date(2022, 2, 1), "A", "cases")


def test_guesses_never_use_later_months():
    v = counts()
    later = v.copy()
    later[50:] *= 9
    a, b = make(v), make(later)
    for t in range(36, 50):
        assert a["guesses"][str(t)] == b["guesses"][str(t)]
    assert a["guesses"]["51"] != b["guesses"]["51"]


def test_districts_add_up_to_the_state():
    o = make(counts())
    for g in o["guesses"].values():
        total = np.array(g["A|cases"]["mid"]) + np.array(g["B|cases"]["mid"])
        assert np.allclose(total, g["Kerala|cases"]["mid"], atol=0.2)


def test_append_months_leaves_the_gap_blank():
    old = Panel(values=counts(12), series=SERIES)
    new = Panel(values=np.array([[1.0, 2.0]]), series=SERIES[::-1])
    panel, months = append_months(old, labels(2016, 12), new, ["2017-03"])
    assert months[-3:] == ["2017-01", "2017-02", "2017-03"]
    assert np.isnan(panel.values[12:14]).all()
    assert panel.values[14].tolist() == [2.0, 1.0]  # columns matched by name
    with pytest.raises(ValueError):
        append_months(old, labels(2016, 12), new, ["2016-12"])
