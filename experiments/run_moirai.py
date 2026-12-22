"""Test Moirai and its repair ladder on a real monthly table.

    python experiments/run_moirai.py --csv path/to/tn_hmis_district_monthly.csv

Three cases:

``real``      the table as it is. Its December 2015 flood is not visible.
``temporary`` the same table with a pretend shock planted in four districts:
              demand collapses, overshoots, and settles within six months.
``lasting``   the same, but demand moves to a new level and stays there.

The planted cases are stress tests, not evidence about any real disaster.
Writes ``results/moirai.json`` and one decision log per case.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from metavyn.audit import AuditLog
from metavyn.backtest import run_adaptive, run_baseline
from metavyn.baselines import default_baselines
from metavyn.features import FeatureSpec
from metavyn.hmis import load_hmis_csv
from metavyn.inject import COLLAPSE_THEN_SPIKE, LASTING_RISE, inject_shock
from metavyn.metrics import seasonal_naive_scale
from metavyn.ridge import GlobalRidge
from metavyn.router import moirai_policy_suite, policy_suite

DISTRICTS = ("Chennai", "Kancheepuram", "Thiruvallur", "Cuddalore")
SHOCK, FIRST = "2015-12", "2015-11"
CASES = ("real", "temporary", "lasting")
# Months counted from the shock month; the plan reports these separately.
WINDOWS = {"all": (-99, 99), "shock month": (0, 1), "months 1-3": (1, 4), "months 4-6": (4, 7),
           "months 7+": (7, 99)}


def load(csv: str, case: str):
    panel, months = load_hmis_csv(csv, start="2013-04")
    shock = months.index(SHOCK)
    if case == "temporary":
        panel = inject_shock(panel, DISTRICTS, shock, COLLAPSE_THEN_SPIKE)
    elif case == "lasting":
        panel = inject_shock(panel, DISTRICTS, shock, LASTING_RISE, lasting=True)
    return panel, months


def run_one(job: tuple[str, str, str, str, str]) -> dict:
    csv, case, name, checkpoint, out = job
    panel, months = load(csv, case)
    first, shock = months.index(FIRST), months.index(SHOCK)
    if name.startswith("moirai/"):
        import torch

        from metavyn.moirai import MoiraiForecaster

        torch.set_num_threads(1)
        policy = name.split("/")[1]
        # The comparison policies repair every district, as current practice does.
        model = MoiraiForecaster(checkpoint, scope="district" if policy == "metavyn" else "all")
        audit = None
        if policy == "metavyn":
            path = Path(out) / f"decisions-{case}.sqlite"
            path.unlink(missing_ok=True)
            audit = AuditLog(path, case, months)
        run = run_adaptive(panel, model, moirai_policy_suite()[policy], first, audit=audit)
    elif name.startswith("ridge/"):
        model = GlobalRidge(spec=FeatureSpec(exog_names=()))
        run = run_adaptive(panel, model, policy_suite()[name.split("/")[1]], first)
    else:
        baseline = next(b for b in default_baselines() if b.name == name)
        run = run_baseline(panel, baseline, first)

    scale = seasonal_naive_scale(panel.values[:first], panel.season_length)
    err = np.abs(run.forecasts - run.actuals) / scale
    hit = np.array([k.district in DISTRICTS for k in panel.series])
    since = np.array(run.times) - shock
    errors = {}
    for label, (lo, hi) in WINDOWS.items():
        rows = (since >= lo) & (since < hi)
        errors[label] = {"struck": float(err[rows][:, hit].mean()),
                         "others": float(err[rows][:, ~hit].mean())}
    return {
        "case": case, "model": name, "mase": run.report.mase, "coverage_80": run.report.coverage_80,
        "errors": errors, "params_updated": run.total_params_updated,
        "repairs": run.n_adaptations, "seconds": run.adapt_seconds,
        "months": [months[t] for t in run.times], "tiers": run.tiers,
        "severity": [s.severity for s in run.signals],
        "districts": [list(d) for d in run.repaired_districts],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--checkpoint", default="Salesforce/moirai-1.1-R-small")
    parser.add_argument("--out", default="results")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    names = [b.name for b in default_baselines()] + ["ridge/frozen", "ridge/metavyn"]
    names = [f"moirai/{p}" for p in moirai_policy_suite()] + names
    jobs = [(args.csv, c, n, args.checkpoint, args.out) for n in names for c in CASES]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(run_one, jobs))
    (Path(args.out) / "moirai.json").write_text(json.dumps(results, indent=1))

    for case in CASES:
        print(f"\n{case}: error (1.0 = as good as repeating last year)")
        print(f"{'model':26}{'all':>7} | struck districts: "
              + "".join(f"{w:>13}" for w in list(WINDOWS)[1:]) + " | others  params   repairs  80% range")
        for r in results:
            if r["case"] != case:
                continue
            e = r["errors"]
            cov = f"{r['coverage_80']:.0%}"
            print(f"{r['model']:26}{r['mase']:7.3f} | {'':18}"
                  + "".join(f"{e[w]['struck']:13.3f}" for w in list(WINDOWS)[1:])
                  + f" | {e['all']['others']:.3f} {r['params_updated']:>10} {r['repairs']:>5} {cov:>8}")


if __name__ == "__main__":
    main()
