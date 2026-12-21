import json

from metavyn.recap import RecapSpec, build_recap, write_recap
from metavyn.synthetic import regime_scenario
from datetime import date


def test_recap_round_trips_and_lines_up(tmp_path):
    panel, truth = regime_scenario(seed=1, n_periods=72)
    spec = RecapSpec(title="t", data_note="n", first_month=date(2010, 1, 1), train_end=48)
    recap = build_recap(panel, spec)
    path = write_recap(recap, tmp_path / "r.json")
    loaded = json.loads(path.read_text())

    assert loaded["months"][0] == "2010-01" and loaded["months"][12] == "2011-01"
    assert len(loaded["months"]) == panel.T
    assert [row["t"] for row in loaded["log"]] == list(range(48, panel.T))
    one = next(iter(loaded["series"].values()))
    assert len(one["actual"]) == panel.T
    assert len(one["metavyn"]) == len(one["frozen"]) == panel.T - 48
    assert all(lo <= hi for lo, hi in zip(one["low"], one["high"]))
    assert loaded["is_real_data"] is False
