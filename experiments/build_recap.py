"""Write the files the web app plays back, one per data source.

    python experiments/build_recap.py practice
    python experiments/build_recap.py hmis --csv path/to/tn_hmis_district_monthly.csv
    python experiments/build_recap.py kashmir --csv path/to/jk_hmis_district_monthly.csv

``practice``: made-up data. Its flood lands at month 84, and the timeline is
labelled so that month reads as December 2015. The app says on every screen
that the numbers are not real.

``hmis``: the real Tamil Nadu HMIS district-month table, April 2013 onward
(the clean stretch). Only services with no missing month are used.

``kashmir``: the same HMIS table for Jammu & Kashmir, April 2010 onward, five
pregnancy-care services. The September 2014 floods hit Srinagar hard.
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from metavyn.features import FeatureSpec
from metavyn.hmis import load_hmis_csv
from metavyn.recap import RecapEvent, RecapSpec, build_recap, write_recap
from metavyn.ridge import GlobalRidge
from metavyn.synthetic import regime_scenario

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "app" / "recaps"
FLOODED = ("Chennai", "Kancheepuram", "Thiruvallur", "Cuddalore")


def practice(seed: int) -> Path:
    panel, truth = regime_scenario(seed=seed)
    events = [RecapEvent(s.name.title(), s.start, tuple(s.districts)) for s in truth["shocks"]]
    spec = RecapSpec(
        title="Practice run: a made-up flood placed in December 2015",
        data_note=(
            "Practice data: these numbers are made up by the computer, with a pretend "
            "flood, to show how Metavyn reacts when something big happens."
        ),
        first_month=date(2008, 12, 1),  # month 84 -> 2015-12
        train_end=int(panel.T * 0.6),
        events=events,
        is_real_data=False,
    )
    return write_recap(build_recap(panel, spec), OUT / "practice.json")


def hmis(csv: str, start: str, train_until: str) -> Path:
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
                "Chennai floods",
                flood,
                present,
                note="Pregnancy-care numbers barely moved, even in flooded districts.",
            )
        ],
        is_real_data=True,
    )
    recap = build_recap(
        panel, spec, make_model=lambda: GlobalRidge(spec=FeatureSpec(exog_names=()))
    )
    return write_recap(recap, OUT / "hmis.json")


KASHMIR_SERVICES = (
    "anc_registered", "anc_first_trimester", "anc_3_checkups", "tt1_given", "tt2_or_booster_given",
)


def kashmir(csv: str, train_until: str) -> Path:
    panel, months = load_hmis_csv(csv, start="2010-04", indicators=KASHMIR_SERVICES)
    spec = RecapSpec(
        title="Real Jammu & Kashmir records: the September 2014 floods",
        data_note=(
            "Real government numbers (HMIS, data.gov.in): pregnancy-care services in "
            "22 districts, every month. When the floods shut Srinagar's hospitals, "
            "its pregnancy registrations fell by about 82%, while the other districts "
            "together fell about 5%. Metavyn's alarm did not go off: it listens to "
            "all districts at once, so one flooded district gets drowned out. Fixing "
            "that is the team's next step."
        ),
        month_labels=months,
        train_end=months.index(train_until),
        events=[
            RecapEvent(
                "Kashmir floods",
                months.index("2014-09"),
                ("Srinagar",),
                note=(
                    "Services used in Srinagar collapsed this month and recovered by "
                    "November. Metavyn's alarm stayed below its trigger."
                ),
            )
        ],
        is_real_data=True,
    )
    recap = build_recap(
        panel, spec, make_model=lambda: GlobalRidge(spec=FeatureSpec(exog_names=()))
    )
    return write_recap(recap, OUT / "kashmir.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="source", required=True)
    p = sub.add_parser("practice")
    p.add_argument("--seed", type=int, default=0)
    h = sub.add_parser("hmis")
    h.add_argument("--csv", required=True)
    h.add_argument("--start", default="2013-04")
    h.add_argument(
        "--train-until",
        default="2015-11",
        help="first replayed month; the earliest the detector allows is about 31 months in",
    )
    k = sub.add_parser("kashmir")
    k.add_argument("--csv", required=True)
    k.add_argument("--train-until", default="2014-07", help="first replayed month")
    args = parser.parse_args()
    if args.source == "practice":
        path = practice(args.seed)
    elif args.source == "hmis":
        path = hmis(args.csv, args.start, args.train_until)
    else:
        path = kashmir(args.csv, args.train_until)
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
