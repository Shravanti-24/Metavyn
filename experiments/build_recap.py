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

    python experiments/build_recap.py outlook --csv ...2016-01_2025-12.csv --newer ...2026.csv

``outlook``: the next-30-days predictions, for any date the website offers. Needs
Moirai. Months between the two tables that nobody has are left blank.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from metavyn.drift import DistrictDetector
from metavyn.features import FeatureSpec
from metavyn.hmis import append_months, load_hmis_csv
from metavyn.outlook import build_outlook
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


def outlook(csv: str, newer: str | None) -> Path:
    from metavyn.moirai import MoiraiForecaster

    panel, months = load_hmis_csv(csv)
    test_until = panel.T
    if newer:
        panel, months = append_months(panel, months, *load_hmis_csv(newer))
    model = MoiraiForecaster()
    model.fit(panel, test_until)
    data = build_outlook(
        panel, months, model,
        first_origin=months.index("2020-01"),
        show_from=months.index("2023-01"),
        test_until=test_until,
        source="Kerala Health Department disease dashboard (2016-2025) and "
        "Kerala Directorate of Health Services daily reports (2026)",
    )
    path = ROOT / "app" / "outlook.json"
    path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    return path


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
    o.add_argument("--csv", required=True)
    o.add_argument("--newer", help="later months, same columns")
    args = parser.parse_args()
    if args.source == "outlook":
        path = outlook(args.csv, args.newer)
    elif args.source == "kerala":
        path = kerala(args.csv, args.train_until, args.model)
    else:
        path = hmis(args.csv, args.start, args.train_until, args.model)
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
