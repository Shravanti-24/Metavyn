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


def test_hmis_loader_pivots_and_drops_incomplete(tmp_path):
    from metavyn.hmis import load_hmis_csv

    rows = ["month,district,indicator,value,source_resource_id"]
    for m in ("2015-11", "2015-12", "2016-01"):
        for d in ("B", "A"):
            rows.append(f"{m},{d},good,{10 if d == 'A' else 20},1")
            rows.append(f"{m},{d},gappy,{'' if m == '2015-12' else 5},1")
    path = tmp_path / "h.csv"
    path.write_text("\n".join(rows))
    panel, months = load_hmis_csv(path)
    assert months == ["2015-11", "2015-12", "2016-01"]
    assert panel.indicators() == ["good"]
    assert panel.districts() == ["A", "B"]
    assert panel.values[:, 0].tolist() == [10, 10, 10]
    assert panel.month.tolist() == [10, 11, 0]


def test_every_replay_on_the_site_lines_up():
    from pathlib import Path

    for path in (Path(__file__).parents[1] / "app" / "recaps").glob("*.json"):
        r = json.loads(path.read_text())
        assert r["source"], path.name
        assert [x["t"] for x in r["log"]] == list(range(r["eval_start"], len(r["months"])))
        for d in r["districts"]:
            for i in r["indicators"]:
                assert len(r["series"][f"{d}|{i}"]["actual"]) == len(r["months"])
        for e in r["events"]:
            assert set(e["districts"]) <= set(r["districts"])
