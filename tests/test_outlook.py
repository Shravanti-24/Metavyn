import csv
import json
from datetime import date, timedelta

import numpy as np
import pytest

from metavyn.daily import DailyRecord, load_daily_record
from metavyn.next30 import (
    WINDOW, Features, chance_above, combine, likely_range, past_misses, run_members,
)
from metavyn.outlook import actual_total, diary, illness_outlook, offered_dates, outlook_for, write_outlook

FIRST = date(2016, 1, 1)
LEARN = 1700


class LastStep:
    """Stands in for Moirai: repeats the last known step."""

    def predict_ahead(self, panel, t, horizon, quantiles):
        last = panel.values[t - 1]
        assert np.isfinite(panel.values).all() and panel.T == t
        return np.repeat(last[None, :, None], horizon, axis=0)


def record(days: int = 2600, seed: int = 0) -> DailyRecord:
    rng = np.random.default_rng(seed)
    wave = 1 + 0.8 * np.sin(2 * np.pi * np.arange(days) / 365.25)
    full = rng.poisson(np.outer(wave, [2.0, 6.0])).astype(float)
    seen = full.copy()
    seen[:1600] = np.nan
    return DailyRecord(FIRST, ["A", "B"], full, seen)


def result(r: DailyRecord, ahead: int = 60):
    return illness_outlook(r, LastStep(), learn_from=LEARN, show_from=2200, ahead_days=ahead)


@pytest.fixture(scope="module")
def outlook():
    r = record()
    data = write_outlook({"cases": (r, result(r))}, source="made up", whole="All", tests={})
    return json.loads(json.dumps(data, allow_nan=False))


def test_guesses_never_use_later_days():
    r = record()
    changed = record()
    changed.full[2400:] *= 9
    changed.seen[2400:] *= 9
    changed = DailyRecord(FIRST, r.districts, changed.full, changed.seen)
    origins = [2300, 2393, 2400, 2430]
    a, b = (run_members(x, LastStep(), origins, (0, 30), learn_from=LEARN) for x in (r, changed))
    assert np.array_equal(a[:, :3], b[:, :3])
    assert not np.allclose(a[:, 3], b[:, 3])


def test_ranges_and_chances_never_use_later_days():
    r, changed = record(), record()
    changed.full[2400:] *= 9
    changed = DailyRecord(FIRST, r.districts, changed.full, changed.seen)
    a, b = result(r), result(changed)
    early = [i for i, e in enumerate(a["origins"]) if e <= 2400]
    assert len(early) > 20
    assert np.array_equal(a["past"][early], b["past"][early])


def test_every_offered_date_gets_a_sensible_answer(outlook):
    first, last = offered_dates(outlook)
    assert (last - date.fromisoformat(outlook["known_until"])).days == 61
    day = first
    while day <= last:
        for place in ("All", "A", "B"):
            g = outlook_for(outlook, day, place, "cases")
            assert 0 <= g["low"] <= g["mid"] <= g["high"]
            assert 0 < g["chance_high"] <= g["chance_usual"] < 1
            assert g["known_until"] < day and g["days_ahead"] >= 0
        day += timedelta(days=5)
    for outside in (first - timedelta(days=1), last + timedelta(days=1)):
        with pytest.raises(ValueError):
            outlook_for(outlook, outside, "A", "cases")


def test_districts_add_up_to_the_state(outlook):
    day = offered_dates(outlook)[1]
    mid = {p: outlook_for(outlook, day, p, "cases")["mid"] for p in ("All", "A", "B")}
    assert mid["All"] == pytest.approx(mid["A"] + mid["B"], abs=0.2)


def test_truth_is_shown_only_when_the_thirty_days_are_over(outlook):
    known = date.fromisoformat(outlook["known_until"])
    r = record()
    closed = known - timedelta(days=WINDOW - 1)
    assert actual_total(outlook, closed, "A", "cases") == pytest.approx(r.full[-WINDOW:, 0].sum())
    assert actual_total(outlook, closed + timedelta(days=1), "A", "cases") is None


def test_range_holds_the_share_it_promises():
    rng = np.random.default_rng(1)
    mid = np.full((4000, 1), 50.0)
    truth = np.expm1(np.log1p(mid) + rng.normal(0, 0.4, mid.shape))
    misses = past_misses(mid, truth, np.zeros(4000), 0)
    lo, hi = likely_range(mid[0], misses)
    assert ((truth >= lo) & (truth <= hi)).mean() == pytest.approx(0.8, abs=0.01)
    assert chance_above(mid[0], np.array([50.0]), misses)[0] == pytest.approx(0.5, abs=0.03)
    assert chance_above(mid[0], np.array([500.0]), misses)[0] < 0.01


def test_a_missing_guesser_is_left_out_of_the_blend():
    members = np.full((5, 1, 1, 1), 10.0)
    members[1] = np.nan
    assert combine(members, (0,))[0, 0, 0] == pytest.approx(10.0)


def test_usual_level_uses_past_years_only():
    r = record()
    f = Features(r)
    e = 2000
    assert len(f.usual(e, e)) == 5
    assert f.usual(e, e)[0].tolist() == r.total(e - 365, e - 335).tolist()
    assert np.array_equal(f.usual(e, e + 400)[0], r.total(e + 400 - 730, e + 430 - 730))


def test_daily_and_monthly_tables_are_joined(tmp_path):
    monthly, daily = tmp_path / "m.csv", tmp_path / "d.csv"
    with open(monthly, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["month", "district", "indicator", "value"])
        w.writerows([["2020-01", "A", "x", 31], ["2020-02", "A", "x", 58], ["2020-02", "A", "other", 9]])
    with open(daily, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["date", "district", "indicator", "value"])
        w.writerows([[f"2020-02-{d:02d}", "A", "x", 1] for d in range(1, 29)])  # the 29th is missing
    r = load_daily_record([monthly], [daily], "x")
    assert r.days == 60
    assert r.full[:31, 0].tolist() == [1.0] * 31  # no reports: the month is shared out evenly
    assert r.total(31, 60)[0] == pytest.approx(58)  # scaled to the official total
    assert np.isnan(r.seen[59, 0]) and r.full[59, 0] == pytest.approx(2)
    assert r.rate(46, 60)[0] == pytest.approx(r.ratio[60])  # missing days aren't counted as zero


def test_track_record_has_one_finished_guess_a_month_for_every_place(outlook):
    starts = sorted({row["start"] for row in outlook["track"]})
    assert all(s.endswith("-01") for s in starts) and len(starts) >= 11
    assert len(outlook["track"]) == 3 * len(starts)
    for row in outlook["track"]:
        g = outlook_for(outlook, date.fromisoformat(row["start"]), row["place"], "cases")
        assert row["mid"] == g["mid"]
        assert row["actual"] == pytest.approx(g["happened"], abs=2)  # stored days are rounded


def test_alarm_needs_several_districts_or_the_whole_state():
    def month(actuals, state):
        rows = [{"place": f"D{i}", "actual": a} for i, a in enumerate(actuals)]
        rows.append({"place": "All", "actual": state})
        return [{"start": "2024-07-01", "indicator": "cases", "mid": 50, "low": 30, "high": 80, **r} for r in rows]

    quiet = diary(month([50] * 11 + [90] * 3, 60), "All")[0]
    assert quiet["tier"] == "none" and quiet["districts_moved"] == ["D11", "D12", "D13"]
    rings = diary(month([50] * 10 + [90] * 4, 60), "All")[0]
    assert rings["tier"] == "watch" and "4 of 14 districts had more" in rings["why"]
    assert diary(month([50] * 14, 20), "All")[0]["tier"] == "watch"
