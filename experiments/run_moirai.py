"""Test Moirai and its repair ladder on a real monthly table.

    python experiments/run_moirai.py --csv path/to/tn_hmis_district_monthly.csv

Three cases:

``real``      the table as it is. Its December 2015 flood is not visible.
``temporary`` the same table with a pretend shock planted in four districts,
              repeated for several choices of the four:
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
from metavyn.drift import DistrictDetector
from metavyn.features import FeatureSpec
from metavyn.hmis import load_hmis_csv
from metavyn.inject import COLLAPSE_THEN_SPIKE, LASTING_RISE, inject_shock
from metavyn.metrics import seasonal_naive_scale
from metavyn.ridge import GlobalRidge
from metavyn.router import moirai_policy_suite, policy_suite

FLOODED_2015 = ("Chennai", "Kancheepuram", "Thiruvallur", "Cuddalore")
SHOCK, FIRST = "2015-12", "2015-11"
CASES = ("real", "temporary", "lasting")
# Months counted from the shock month; the plan reports these separately.
WINDOWS = {"all": (-99, 99), "shock month": (0, 1), "months 1-3": (1, 4), "months 4-6": (4, 7),
           "months 7+": (7, 99)}


def load(csv: str, case: str, placement: int):
    """The panel, its month labels, and the four districts of interest."""
    panel, months = load_hmis_csv(csv, start="2013-04")
    shock = months.index(SHOCK)
    struck = FLOODED_2015
    if placement:
        rng = np.random.default_rng(placement)
        struck = tuple(rng.choice(panel.districts(), 4, replace=False).tolist())
    if case == "temporary":
        panel = inject_shock(panel, struck, shock, COLLAPSE_THEN_SPIKE)
    elif case == "lasting":
        panel = inject_shock(panel, struck, shock, LASTING_RISE, lasting=True)
    return panel, months, struck


def run_one(job: tuple[str, str, int, str, str, str]) -> dict:
    csv, case, placement, name, checkpoint, out = job
    panel, months, struck = load(csv, case, placement)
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
            path = Path(out) / f"decisions-{case}-{placement}.sqlite"
            path.unlink(missing_ok=True)
            audit = AuditLog(path, f"{case}-{placement}", months)
        run = run_adaptive(
            panel, model, moirai_policy_suite()[policy], first,
            detector=DistrictDetector(), audit=audit,
        )
    elif name.startswith("ridge/"):
        model = GlobalRidge(spec=FeatureSpec(exog_names=()))
        run = run_adaptive(panel, model, policy_suite()[name.split("/")[1]], first)
    else:
        baseline = next(b for b in default_baselines() if b.name == name)
        run = run_baseline(panel, baseline, first)

    scale = seasonal_naive_scale(panel.values[:first], panel.season_length)
    err = np.abs(run.forecasts - run.actuals) / scale
    hit = np.array([k.district in struck for k in panel.series])
    since = np.array(run.times) - shock
    errors = {}
    for label, (lo, hi) in WINDOWS.items():
        rows = (since >= lo) & (since < hi)
        errors[label] = {"struck": float(err[rows][:, hit].mean()),
                         "others": float(err[rows][:, ~hit].mean())}
    return {
        "case": case, "placement": placement, "struck": struck, "model": name, "mase": run.report.mase, "coverage_80": run.report.coverage_80,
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
    parser.add_argument("--placements", type=int, default=5, help="choices of struck districts")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    names = [b.name for b in default_baselines()] + ["ridge/frozen", "ridge/metavyn"]
    names = [f"moirai/{p}" for p in moirai_policy_suite()] + names
    jobs = [
        (args.csv, c, p, n, args.checkpoint, args.out)
        for n in names for c in CASES for p in range(1 if c == "real" else args.placements)
    ]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(run_one, jobs))
    (Path(args.out) / "moirai.json").write_text(json.dumps(results, indent=1))

    shown = list(WINDOWS)[1:]
    for case in CASES:
        print(f"\n{case}: error, 1.0 = as good as repeating last year; mean over placements")
        print(f"{'model':26}{'all':>7} | struck:" + "".join(f"{w:>13}" for w in shown)
              + " | others      params  repairs  in 80% range")
        for name in names:
            rs = [r for r in results if r["case"] == case and r["model"] == name]

            def mean(get):
                return float(np.mean([get(r) for r in rs]))

            print(f"{name:26}{mean(lambda r: r['mase']):7.3f} |        "
                  + "".join(f"{mean(lambda r: r['errors'][w]['struck']):13.3f}" for w in shown)
                  + f" | {mean(lambda r: r['errors']['all']['others']):.3f}"
                  + f"{mean(lambda r: r['params_updated']):12.0f}{mean(lambda r: r['repairs']):9.1f}"
                  + f"{mean(lambda r: r['coverage_80']):14.0%}")

if __name__ == "__main__":
    main()
