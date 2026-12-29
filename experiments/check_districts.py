"""One score for the whole panel, or one per district? Same months, same shocks.

    python experiments/check_districts.py --brazil path/to/brazil_dengue_state_monthly.csv

The district score was adjusted on Tamil Nadu HMIS 2013-2017, Jammu & Kashmir
HMIS 2011-2017 and made-up panels with seeds 0 and 1. It is checked here on
made-up panels with new seeds, in two versions: ``steady`` (forecasts typically
miss by about 30%, against 15% in the J&K records and 6% in the Tamil Nadu ones,
measured after the run) and ``jumpy`` (about 75%). No real health
records are left that were not used for adjusting, so Brazil's dengue counts are
the only real data here. Brazil was used once before, to check the panel score.

Pass marks for the district score, fixed before the first run:

1. False alarms: at most 12% of ordinary months have any district at 0.88 or
   above, and at most 3% at 0.97, in steady and jumpy panels separately.
2. Steady panels: demand cut to 40% in ONE district is caught in at least 80%
   of cases, and the struck district is among those flagged.
3. In both kinds, it catches more one-district 40% cuts than the panel score.
4. Brazil: some state reaches 0.97 in January to March 2024.
"""

from __future__ import annotations

import argparse
import copy

import numpy as np

from metavyn import make_panel
from metavyn.drift import DistrictDetector, SeverityDetector
from metavyn.features import FeatureBuilder, FeatureSpec
from metavyn.hmis import load_hmis_csv
from metavyn.moirai import MoiraiForecaster
from metavyn.synthetic import DEFAULT_INDICATORS

ALARM, DEEP = 0.88, 0.97
VERSIONS = {"one score": SeverityDetector, "per district": DistrictDetector}
SHOCKS = [("one", 0.4), ("one", 0.7), ("one", 1.6), ("one", 2.5),
          ("eighth", 0.4), ("eighth", 0.7), ("half", 0.7), ("half", 1.6)]


def steady_indicators():
    """The usual services with far less month-to-month noise and no rare ones."""
    return tuple((n, lvl, amp, 40.0, fl, beta * 0.3)
                 for n, lvl, amp, _, fl, beta in DEFAULT_INDICATORS if lvl > 10)


def replay(panel, errors, first: int, make, months: int = 12) -> dict:
    builder = FeatureBuilder(FeatureSpec(exog_names=tuple(panel.exog)))
    builder.freeze_scale(panel, first)
    quiet = list(range(first - min(36, first - 19), first))
    detector = make()
    detector.calibrate(panel, builder, {t: errors[t] for t in quiet}, quiet)
    own = np.array([k.district for k in panel.series])
    names = panel.districts()
    rng = np.random.default_rng(first)
    ordinary, flagged, caught, right, extra = [], [], {}, {}, {}
    for t in range(first, min(first + months, panel.T)):
        X = builder.row(panel, t)
        if t == first + 2:
            for shock in SHOCKS:
                n = {"one": 1, "eighth": max(2, round(len(names) / 8)), "half": len(names) // 2}[shock[0]]
                struck = rng.choice(names, n, replace=False)
                # Scaling the month's demand shifts its log error by log(factor).
                hit = errors[t] + np.log(shock[1]) * np.isin(own, struck)
                s = copy.deepcopy(detector).update(t, X, hit)
                caught[shock] = s.severity >= ALARM
                if s.district_severity:
                    up = {d for d, v in s.district_severity.items() if v >= ALARM}
                    caught[shock] = bool(up & set(struck))
                    extra[shock] = len(up - set(struck))
        s = detector.update(t, X, errors[t])
        ordinary.append(s.severity)
        flagged.append(sorted((s.district_severity or {}).items(), key=lambda x: -x[1])[:3])
    return {"calm": len(quiet), "ordinary": ordinary, "caught": caught, "extra": extra, "top": flagged}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--brazil", required=True)
    args = parser.parse_args()
    model = MoiraiForecaster()

    def errors(panel):
        model.fit(panel, 31)
        return {t: np.log1p(panel.values[t]) - model._predict_log(panel, t) for t in range(13, panel.T)}

    for kind, indicators in (("steady", steady_indicators()), ("jumpy", DEFAULT_INDICATORS)):
        runs = {v: [] for v in VERSIONS}
        for seed in range(20, 28):
            panel, _ = make_panel(n_districts=24, n_periods=74, indicators=indicators, trend=0.002, seed=seed)
            e = errors(panel)
            for v, make in VERSIONS.items():
                runs[v] += [replay(panel, e, first, make) for first in range(31, 68, 3)]
        print(f"\n{kind.upper()} made-up panels, 24 districts, new seeds")
        print(f"  {'':34}" + "".join(f"{v:>14}" for v in VERSIONS))

        def line(label, get):
            print(f"  {label:34}" + "".join(f"{get(runs[v]):>14.1%}" for v in VERSIONS))

        def ordinary(rs, lo=0, hi=99):
            return np.array([x for r in rs if lo <= r["calm"] < hi for x in r["ordinary"]])

        line("false alarms, months >= 0.88", lambda rs: np.mean(ordinary(rs) >= ALARM))
        line("   with 12-17 calm months", lambda rs: np.mean(ordinary(rs, 12, 18) >= ALARM))
        line("false deep alarms, months >= 0.97", lambda rs: np.mean(ordinary(rs) >= DEEP))
        for shock in SHOCKS:
            line(f"MISSED: {shock[0]} district(s), x{shock[1]}",
                 lambda rs, s=shock: 1 - np.mean([r["caught"][s] for r in rs]))
        extra = np.mean([r["extra"][("one", 0.4)] for r in runs["per district"]])
        print(f"  unstruck districts flagged alongside a one-district cut: {extra:.2f} on average")

    panel, months = load_hmis_csv(args.brazil)
    e = errors(panel)
    first = months.index("2023-07")
    print("\nBRAZIL DENGUE")
    for v, make in VERSIONS.items():
        r = replay(panel, e, first, make)
        print(f"  {v:13}", " ".join(f"{m[2:]}:{s:.2f}" for m, s in zip(months[first:], r["ordinary"])))
        if v == "per district":
            for m, top in list(zip(months[first:], r["top"]))[6:9]:
                print("     ", m, ", ".join(f"{d} {s:.2f}" for d, s in top))
        every = [s for a in range(31, panel.T - 6, 12) for s in replay(panel, e, a, make)["ordinary"]]
        print(f"      all years, months at or above 0.88: {np.mean(np.array(every) >= ALARM):.0%} (real epidemics included)")


if __name__ == "__main__":
    main()
