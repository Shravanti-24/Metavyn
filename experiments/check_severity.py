"""One-time check of the severity score on data it was not adjusted on.

    python experiments/check_severity.py --brazil path/to/brazil_dengue_state_monthly.csv

Adjusted on: Tamil Nadu HMIS 2013-2017, Jammu & Kashmir HMIS 2011-2017, and
made-up panels with seeds 0 and 1. Checked here on: made-up panels with new
seeds and a different layout, and Brazil's monthly dengue counts. Brazil is used
only to test the score; it is not the project's demo.

Pass marks, fixed before the first run. The cut points promise that ordinary
months cross 0.88 about 12% of the time and 0.97 about 3%.

1. Made-up panels, no shock: at most 12% of months reach 0.88 and at most 3%
   reach 0.97, overall and with only 12 to 17 calm months to learn from.
2. Made-up panels, demand cut to 40% in an eighth of districts: at least 70% of
   the shock months reach 0.88.
3. Brazil: the record 2024 epidemic reaches 0.97 at least once in January to
   March 2024.

Brazil's other alarms are reported but have no pass mark, because dengue has
real epidemics in many years and nobody has labelled the ordinary months.
"""

from __future__ import annotations

import argparse
import copy

import numpy as np

from metavyn import make_panel
from metavyn.drift import SeverityDetector
from metavyn.features import FeatureBuilder, FeatureSpec
from metavyn.hmis import load_hmis_csv
from metavyn.moirai import MoiraiForecaster

FACTORS = (0.4, 0.7, 1.6, 2.5)


def replay(panel, errors, first: int, months: int = 12):
    """Severity for the months from ``first``, plus one planted month per factor."""
    builder = FeatureBuilder(FeatureSpec(exog_names=tuple(panel.exog)))
    builder.freeze_scale(panel, first)
    quiet = list(range(first - min(36, first - 19), first))
    detector = SeverityDetector()
    detector.calibrate(panel, builder, {t: errors[t] for t in quiet}, quiet)
    district = np.array([k.district for k in panel.series])
    names = panel.districts()
    rng = np.random.default_rng(first)
    scores, planted = [], {}
    for t in range(first, min(first + months, panel.T)):
        if t == first + 2:
            for f in FACTORS:
                hit = np.isin(district, rng.choice(names, max(2, round(len(names) / 8)), replace=False))
                # Scaling the month's demand shifts its log error by log(f).
                shocked = errors[t] + np.log(f) * hit
                planted[f] = copy.deepcopy(detector).update(t, builder.row(panel, t), shocked).severity
        scores.append(detector.update(t, builder.row(panel, t), errors[t]).severity)
    return len(quiet), scores, planted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--brazil", required=True)
    args = parser.parse_args()
    model = MoiraiForecaster()

    def errors(panel):
        model.fit(panel, 31)
        return {t: np.log1p(panel.values[t]) - model._predict_log(panel, t) for t in range(13, panel.T)}

    runs = []
    for seed in range(10, 18):
        panel, _ = make_panel(n_districts=16, n_periods=78, trend=0.003, seed=seed)
        e = errors(panel)
        runs += [replay(panel, e, first) for first in range(31, 72, 2)]
    print("MADE-UP PANELS, new seeds")
    for label, lo, hi in (("12-17", 12, 18), ("18-23", 18, 24), ("24+", 24, 99), ("all", 0, 99)):
        s = np.array([x for n, scores, _ in runs if lo <= n < hi for x in scores])
        print(f"  calm months {label:6} false alarms >=0.88 {np.mean(s >= .88):5.1%}   >=0.97 {np.mean(s >= .97):5.1%}   ({s.size} months)")
    for f in FACTORS:
        s = np.array([p[f] for _, _, p in runs])
        print(f"  demand x{f}: caught (>=0.88) {np.mean(s >= .88):4.0%}, deepest tier (>=0.97) {np.mean(s >= .97):4.0%}")

    panel, months = load_hmis_csv(args.brazil)
    e = errors(panel)
    first = months.index("2023-07")
    _, scores, _ = replay(panel, e, first)
    print("BRAZIL DENGUE, replay from 2023-07")
    print("  " + " ".join(f"{m[2:]}:{s:.2f}" for m, s in zip(months[first:], scores)))
    every = [(months[a + i], s) for a in range(31, panel.T - 6, 12) for i, s in enumerate(replay(panel, e, a)[1])]
    print(f"  all years: {np.mean([s >= .88 for _, s in every]):.0%} of months at or above 0.88:",
          " ".join(m for m, s in every if s >= .88))


if __name__ == "__main__":
    main()
