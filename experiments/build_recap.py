"""Write the files the web app plays back, one per data source.

    python experiments/build_recap.py kerala --csv path/to/kerala_dengue_leptospirosis_district_monthly.csv
    python experiments/build_recap.py hmis --csv path/to/tn_hmis_district_monthly.csv
    python experiments/build_recap.py hmis --model moirai --csv ...   # needs the moirai extra

``hmis``: the real Tamil Nadu HMIS district-month table, April 2013 onward
(the clean stretch). Only services with no missing month are used. It is no
longer on the website, so it is written to ``experiments/output/`` instead of
``app/recaps/``.

``kerala``: confirmed dengue and leptospirosis cases, 14 districts, January 2016
onward. This is the site's main replay. It uses Moirai unless told otherwise.

    python experiments/build_recap.py outlook --monthly 2016_2025.csv 2026.csv --daily 2020_2025.csv 2026.csv

``outlook``: the next-30-days predictions, for any date the website offers. Needs
Moirai. Daily counts come from ``read_daily_reports.py --daily-out``.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np

from metavyn.daily import load_daily_record
from metavyn.drift import DistrictDetector
from metavyn.features import FeatureSpec
from metavyn.hmis import load_hmis_csv
from metavyn.outlook import by_days_ahead, illness_outlook, track_record, write_outlook
from metavyn.recap import RecapEvent, RecapSpec, build_recap, write_recap
from metavyn.ridge import GlobalRidge
from metavyn.router import moirai_policy_suite

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "app" / "recaps"
OFF_SITE = ROOT / "experiments" / "output"  # replays kept for study, not shown on the site
FLOODED = ("Chennai", "Kancheepuram", "Thiruvallur", "Cuddalore")


def _replay(panel, spec: RecapSpec, model: str) -> dict:
    if model == "moirai":
        from metavyn.moirai import MoiraiForecaster

        pretrained = MoiraiForecaster()
        return build_recap(
            panel, spec, make_model=pretrained.clone, policy=moirai_policy_suite()["metavyn"],
            make_detector=DistrictDetector,
        )
    return build_recap(
        panel, spec, make_model=lambda: GlobalRidge(spec=FeatureSpec(exog_names=()))
    )


def hmis(csv: str, start: str, train_until: str, model: str) -> Path:
    panel, months = load_hmis_csv(csv, start=start)
    flood = months.index("2015-12")
    present = tuple(d for d in FLOODED if d in panel.districts())
    spec = RecapSpec(
        title="Real Tamil Nadu records: pregnancy-care services, 2013 to 2017",
        data_note=(
            "Real government numbers (HMIS, data.gov.in), one count per district per "
            "month. These are pregnancy-care services, which barely changed during the "
            "December 2015 floods, so this replay shows Metavyn on real data, not a "
            "flood shock."
        ),
        month_labels=months,
        train_end=months.index(train_until),
        events=[
            RecapEvent(
                "The Chennai floods hit",
                flood,
                present,
                note="Pregnancy-care numbers barely moved, even in flooded districts.",
            )
        ],
        is_real_data=True,
        source="HMIS, Ministry of Health and Family Welfare, via data.gov.in",
    )
    return write_recap(_replay(panel, spec, model), OFF_SITE / "hmis.json")


def kerala(csv: str, train_until: str, model: str) -> Path:
    panel, months = load_hmis_csv(csv)
    dengue = {
        k.district: panel.values[:, j]
        for j, k in enumerate(panel.series)
        if k.indicator == "dengue_confirmed_cases"
    }
    since = months.index("2018-01")

    def surge(month: str, name: str) -> RecapEvent:
        """Mark the districts at their highest dengue month since January 2018."""
        t = months.index(month)
        hit = [d for d in dengue if dengue[d][t] > dengue[d][since:t].max()]
        hit.sort(key=lambda d: -dengue[d][t])
        total = int(sum(v[t] for v in dengue.values()))
        return RecapEvent(
            name, t, tuple(hit),
            note=f"Kerala confirmed {total:,} dengue cases this month. The districts "
            "named had their highest month since January 2018.",
        )

    spec = RecapSpec(
        title="Dengue in Kerala: real district records, 2016 to 2025",
        data_note=(
            "Real confirmed cases of dengue and leptospirosis (rat fever) in Kerala's "
            "14 districts, one count per month. Only confirmed patients are "
            "counted, so the true number of sick people was higher."
        ),
        month_labels=months,
        train_end=months.index(train_until),
        events=[
            surge("2023-06", "The 2023 dengue wave took off"),
            surge("2024-07", "The 2024 dengue wave peaked"),
        ],
        is_real_data=True,
        source="Kerala Health Department disease prevalence dashboard",
    )
    return write_recap(_replay(panel, spec, model), OUT / "kerala.json")


CHECK = (date(2023, 1, 1), date(2025, 12, 31))  # years the method was compared on
EXAM = (date(2026, 1, 1), date(2026, 12, 31))  # kept out until the method was fixed


def outlook(monthly: list[str], daily: list[str], out: Path, samples: int) -> Path:
    from metavyn.moirai import MoiraiForecaster

    model = MoiraiForecaster(context=128, n_samples=samples)
    results, tests = {}, {}
    for name in ("dengue_confirmed_cases", "leptospirosis_confirmed_cases"):
        record = load_daily_record(monthly, daily, name)
        first_report = int(np.flatnonzero(np.isfinite(record.seen[:, 0]))[0])
        r = illness_outlook(
            record, model, learn_from=first_report + 45, show_from=record.index(CHECK[0]),
        )
        results[name] = (record, r)
        tests[name] = {
            "check": track_record(r, record, record.index(CHECK[0]), record.index(CHECK[1]) + 1),
            "exam": track_record(r, record, record.index(EXAM[0]), record.index(EXAM[1]) + 1),
            "by_days_ahead": by_days_ahead(r, record, record.index(CHECK[0])),
        }
        print(name, json.dumps(tests[name], indent=1))
    data = write_outlook(
        results, whole="Kerala", tests=tests, exam_from=EXAM[0],
        source="Kerala Directorate of Health Services daily reports (2022-2026) and "
        "Kerala Health Department disease dashboard (monthly, 2016-2025)",
    )
    out.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="source", required=True)
    h = sub.add_parser("hmis")
    h.add_argument("--csv", required=True)
    h.add_argument("--start", default="2013-04")
    h.add_argument(
        "--train-until",
        default="2015-11",
        help="first replayed month; the earliest the detector allows is about 31 months in",
    )
    h.add_argument("--model", choices=("ridge", "moirai"), default="ridge")
    k = sub.add_parser("kerala")
    k.add_argument("--csv", required=True)
    k.add_argument("--train-until", default="2023-01", help="first replayed month")
    k.add_argument("--model", choices=("ridge", "moirai"), default="moirai")
    o = sub.add_parser("outlook")
    o.add_argument("--monthly", nargs="+", required=True, help="month, district, indicator, value")
    o.add_argument("--daily", nargs="+", required=True, help="date, district, indicator, value")
    o.add_argument("--out", type=Path, default=ROOT / "app" / "outlook.json")
    o.add_argument("--samples", type=int, default=400)
    args = parser.parse_args()
    if args.source == "outlook":
        path = outlook(args.monthly, args.daily, args.out, args.samples)
    elif args.source == "kerala":
        path = kerala(args.csv, args.train_until, args.model)
    else:
        path = hmis(args.csv, args.start, args.train_until, args.model)
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
