"""Does switching a repair off once its district calms down make repairs pay?

    python experiments/check_off_switch.py

Three versions of the same model meet the same planted disasters: never
repaired, repaired for good, and repaired until the district has had one month
without an alarm. The one-month rule was chosen on Tamil Nadu HMIS 2013-2017
with eight planted disasters, where it did NOT beat keeping repairs on average
(both about 1.3% better than no repair) but had a milder worst case.

No real health records are left that were not used for adjusting, so the check
uses 24 made-up "steady" panels with seeds 40 to 63, never used before. Each has
one planted disaster whose size, shape, place and timing are drawn at random:
half are a collapse then a rebound, a quarter a surge that fades, a quarter a
lasting change.

Pass marks, fixed before the first run. Errors are in the struck districts, in
the months after the disaster month, as a share of the never-repaired model's:

1. Useful: at least 5% lower on average, and the 90% range stays below 1.
2. The switch does its job: in months 4 to 6, error no higher than when repairs
   are kept for good.
3. Harmless: at most 1% higher in the districts that were not struck.

All three must hold for the off switch to become the default. One run only.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

SEEDS = range(40, 64)
ARMS = {"never repaired": ("frozen", None), "repaired for good": ("metavyn", None),
        "off after 1 calm month": ("metavyn", 1)}
WINDOWS = {"months 1-3": (1, 4), "months 4-6": (4, 7), "all months after": (1, 99)}
TRAIN_END = 43


def drill(panel, seed: int):
    """A random disaster in four districts."""
    from metavyn.inject import inject_shock

    r = np.random.default_rng(1000 + seed)
    districts = tuple(r.choice(panel.districts(), 4, replace=False).tolist())
    start = int(r.integers(TRAIN_END + 1, panel.T - 10))
    kind, lasting = seed % 4, False
    if kind < 2:
        fade = np.linspace(r.uniform(0.3, 1.0), 0.1, int(r.integers(2, 5)))
        profile = [r.uniform(0.2, 0.7)] * int(r.integers(1, 3)) + [1 + x * r.uniform(0.8, 1) for x in fade]
    elif kind == 2:
        profile = [1 + x for x in np.linspace(r.uniform(0.6, 1.6), 0.1, int(r.integers(3, 7)))]
    else:
        profile, lasting = [r.choice([r.uniform(0.4, 0.65), r.uniform(1.5, 2.2)])], True
    return inject_shock(panel, districts, start, tuple(profile), lasting=lasting), districts, start


def run(job):
    seed, arm = job
    import torch

    torch.set_num_threads(1)
    from check_districts import steady_indicators
    from metavyn import make_panel
    from metavyn.backtest import run_adaptive
    from metavyn.drift import DistrictDetector
    from metavyn.metrics import seasonal_naive_scale
    from metavyn.moirai import MoiraiForecaster
    from metavyn.router import moirai_policy_suite

    policy, calm_months = ARMS[arm]
    panel, _ = make_panel(n_districts=24, n_periods=62, indicators=steady_indicators(), trend=0.002, seed=seed)
    panel, struck, start = drill(panel, seed)
    r = run_adaptive(panel, MoiraiForecaster(calm_months=calm_months), moirai_policy_suite()[policy],
                     TRAIN_END, detector=DistrictDetector())
    error = np.abs(r.forecasts - r.actuals) / seasonal_naive_scale(panel.values[:TRAIN_END])
    hit = np.array([k.district in struck for k in panel.series])
    since = np.array(r.times) - start
    out = {w: float(error[(since >= a) & (since < b)][:, hit].mean()) for w, (a, b) in WINDOWS.items()}
    out["districts not struck"] = float(error[since >= 1][:, ~hit].mean())
    return {"seed": seed, "arm": arm, "error": out,
            "tiers": [t for t, s in zip(r.tiers, since) if s >= 0][:6],
            "switched_off": sum(len(x) for x in r.stood_down)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out")
    args = parser.parse_args()
    jobs = [(s, a) for a in ARMS for s in args.seeds]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        rows = []
        for row in pool.map(run, jobs):
            rows.append(row)
            print(len(rows), "of", len(jobs), row["arm"], row["seed"], row["tiers"], row["switched_off"], flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=1)

    error = {(r["arm"], r["seed"]): r["error"] for r in rows}
    pick = np.random.default_rng(0).integers(0, len(args.seeds), (10_000, len(args.seeds)))

    def ratio(a, b, window):
        """Typical error of ``a`` over ``b`` across drills, with its 90% range."""
        logs = np.array([np.log(error[a, s][window] / error[b, s][window]) for s in args.seeds])
        low, high = np.quantile(logs[pick].mean(1), [0.05, 0.95])
        return np.exp([logs.mean(), low, high]), float((logs < 0).mean())

    never, keep, off = ARMS
    for a, b in ((keep, never), (off, never), (off, keep)):
        print(f"\n{a.upper()} against {b}: below 1 is better")
        for w in [*WINDOWS, "districts not struck"]:
            (m, low, high), wins = ratio(a, b, w)
            print(f"  {w:22} {m:.3f}  (90% range {low:.3f} to {high:.3f}), better in {wins:.0%} of drills")
    useful = ratio(off, never, "all months after")[0]
    marks = {"1 useful": useful[0] <= 0.95 and useful[2] < 1,
             "2 switch does its job": ratio(off, keep, "months 4-6")[0][0] <= 1,
             "3 harmless": ratio(off, never, "districts not struck")[0][0] <= 1.01}
    print()
    for name, ok in marks.items():
        print(f"  pass mark {name}: {'MET' if ok else 'NOT MET'}")


if __name__ == "__main__":
    main()
