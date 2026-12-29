"""The Moirai repair ladder, on a tiny randomly initialised Moirai.

No download: these check the mechanics (what moves, what must not), which do
not depend on the pretrained weights.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("uni2ts")
pytest.importorskip("peft")

from uni2ts.distribution import (  # noqa: E402
    LogNormalOutput, MixtureOutput, NegativeBinomialOutput, NormalFixedScaleOutput, StudentTOutput,
)
from uni2ts.model.moirai import MoiraiModule  # noqa: E402

from metavyn import AuditLog, NeverAdapt, make_panel, run_adaptive  # noqa: E402
from metavyn.moirai import MoiraiForecaster  # noqa: E402
from metavyn.router import MOIRAI_THRESHOLDS, AlwaysAdapt, SeverityRouter  # noqa: E402


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    out = MixtureOutput([
        StudentTOutput(), NormalFixedScaleOutput(1e-3), NegativeBinomialOutput(), LogNormalOutput(),
    ])
    return MoiraiModule(out, 64, 2, (8, 16), 64, 0.0, 0.0)


@pytest.fixture(scope="module")
def panel():
    return make_panel(n_districts=6, n_periods=60, seed=0)[0]


def make(tiny, **kw):
    return MoiraiForecaster(module=tiny, **{"steps": 3, "batch_size": 16, "n_samples": 50, **kw})


def z_for(panel, *districts):
    return np.array([5.0 if k.district in districts else 0.0 for k in panel.series])


def weights(module):
    return {k.replace(".base_layer", ""): v.clone() for k, v in module.state_dict().items()}


def test_short_forward_matches_the_library(tiny, panel):
    f = make(tiny)
    f.fit(panel, 50)
    batch, truth, _ = f._batch(panel, np.arange(5), np.full(5, 50), 58)
    ours = f._distribution(tiny, batch).log_prob(truth[:, None])[:, 0]
    padded = torch.zeros(*batch["target"].shape)
    padded[:, -1, :8] = truth
    theirs = tiny(**batch).log_prob(padded)[:, -1, :8]
    assert torch.allclose(ours, theirs, atol=1e-4)


def test_forecast_never_reads_the_future(tiny, panel):
    f = make(tiny)
    f.fit(panel, 50)
    before = f.predict_quantiles(panel, 50)
    changed = panel.slice_time()
    changed.values = panel.values.copy()
    changed.values[50:] = 1e6
    changed.exog = {k: np.where(np.arange(panel.T)[:, None] >= 50, 1e6, v) for k, v in panel.exog.items()}
    g = make(tiny)
    g.fit(changed, 50)
    assert np.array_equal(before, g.predict_quantiles(changed, 50))
    assert (np.diff(before, axis=1) >= 0).all()


def test_repair_never_reads_the_future(tiny, panel):
    changed = panel.slice_time()
    changed.values = panel.values.copy()
    changed.values[51:] = 1e6
    out = []
    for p in (panel, changed):
        f = make(tiny)
        f.fit(p, 50)
        f.adapt(p, 50, "lora", series_z=z_for(p, "D00"))
        out.append(f.predict(p, 51))
    assert np.array_equal(*out)


@pytest.mark.parametrize("tier, moves", [
    ("head", lambda n: n.startswith("param_proj.")),
    ("lora", lambda n: ".lora_" in n),
    ("lora_replay", lambda n: ".lora_" in n),
    ("full", lambda n: ".lora_" not in n),
])
def test_each_tier_moves_only_its_own_part(tiny, panel, tier, moves):
    pristine = weights(tiny)
    f = make(tiny)
    f.fit(panel, 50)
    start = weights(f._start_repair())
    result = f.adapt(panel, 50, tier, series_z=z_for(panel, "D00"))
    after = weights(f.repaired)
    changed = {n for n in after if not torch.equal(start[n], after[n])}
    assert changed and all(moves(n) for n in changed)
    assert result.n_params_updated > 0
    assert all(torch.equal(v, tiny.state_dict()[k]) for k, v in pristine.items())


def test_only_flagged_districts_get_a_different_forecast(tiny, panel):
    f = make(tiny)
    f.fit(panel, 50)
    before = f.predict(panel, 51)
    result = f.adapt(panel, 50, "lora", series_z=z_for(panel, "D01", "D04"))
    assert result.districts == ("D01", "D04")
    same = f.predict(panel, 51) == before
    hit = np.array([k.district in ("D01", "D04") for k in panel.series])
    assert same[~hit].all()
    assert not same[hit].all()


def test_replay_draws_on_older_months_but_skips_unusual_ones(tiny, panel):
    f = make(tiny, steps=8, batch_size=64)
    f.fit(panel, 50)
    f.unusual_months = {20}
    seen = []
    original = f._batch
    f._batch = lambda p, s, o, k: (seen.extend(o.tolist()), original(p, s, o, k))[1]
    f.adapt(panel, 50, "lora")
    assert min(seen) == 39
    seen.clear()
    f.adapt(panel, 50, "lora_replay")
    assert min(seen) < 39 and 20 not in seen


def test_full_loop_writes_every_decision_to_the_log(tiny, panel, tmp_path):
    log = AuditLog(tmp_path / "log.sqlite", "test", [f"m{t}" for t in range(panel.T)])
    policy = SeverityRouter(thresholds=((0.6, "lora_replay"), (0.4, "lora"), (0.2, "head")))
    run = run_adaptive(panel, make(tiny), policy, 50, audit=log)
    rows = log.rows()
    assert [r["month"] for r in rows] == [f"m{t}" for t in range(50, 60)]
    assert [r["tier"] for r in rows] == run.tiers
    assert set(run.tiers) - {"none"}
    for r in rows:
        assert (r["model_before"] != r["model_after"]) == (r["tier"] != "none")
    for a, b in zip(rows, rows[1:]):
        assert a["model_after"] == b["model_before"]


def test_runs_repeat_exactly_and_frozen_is_untouched(tiny, panel):
    a = run_adaptive(panel, make(tiny), AlwaysAdapt(tier="lora"), 55)
    b = run_adaptive(panel, make(tiny), AlwaysAdapt(tier="lora"), 55)
    assert np.array_equal(a.quantiles, b.quantiles)
    f = make(tiny)
    run_adaptive(panel, f, NeverAdapt(), 55)
    assert f.repaired is None


def test_default_ladder_uses_metavyns_three_tiers():
    assert [tier for _, tier in MOIRAI_THRESHOLDS] == ["lora_replay", "lora", "head"]


def test_district_scores_choose_what_gets_repaired(tiny, panel, tmp_path):
    import json

    from metavyn import DistrictDetector, inject_shock

    shocked = inject_shock(panel, ("D02",), 52, profile=(0.02,))
    log = AuditLog(tmp_path / "d.sqlite", "d")
    policy = SeverityRouter(thresholds=MOIRAI_THRESHOLDS)
    run = run_adaptive(shocked, make(tiny), policy, 50, detector=DistrictDetector(), audit=log)
    i = run.times.index(52)
    assert run.tiers[i] == "lora_replay" and "D02" in run.repaired_districts[i]
    scores = json.loads(log.rows()[i]["district_scores"])
    assert set(run.repaired_districts[i]) == {d for d, s in scores.items() if s >= 0.88}


def test_a_repair_is_switched_off_after_enough_calm_months(tiny, panel):
    f = make(tiny, calm_months=2)
    f.fit(panel, 50)
    own = np.array([k.district for k in panel.series])
    original = f.predict(panel, 51)
    f.adapt(panel, 50, "lora", affected=np.isin(own, ["D01", "D04"]))
    calm = own != "D04"
    assert f.stand_down(panel, calm) == ()
    assert f.stand_down(panel, calm) == ("D01",)
    now = f.predict(panel, 51)
    assert np.array_equal(now[own == "D01"], original[own == "D01"])
    assert not np.array_equal(now[own == "D04"], original[own == "D04"])
    everywhere = np.ones(panel.N, dtype=bool)
    f.stand_down(panel, everywhere)
    assert f.stand_down(panel, everywhere) == ("D04",)
    assert f.repaired is None and f.version == "pretrained"
    assert np.array_equal(f.predict(panel, 51), original)


def test_repairs_stay_on_by_default(tiny, panel):
    f = make(tiny)
    f.fit(panel, 50)
    f.adapt(panel, 50, "lora")
    for _ in range(5):
        assert f.stand_down(panel, np.ones(panel.N, dtype=bool)) == ()
    assert f.repaired_mask.all()
