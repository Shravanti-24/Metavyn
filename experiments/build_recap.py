"""Write the files the web app plays back, one per data source.

    python experiments/build_recap.py practice
    python experiments/build_recap.py hmis --csv path/to/tn_hmis_district_monthly.csv
    python experiments/build_recap.py hmis --model moirai --csv ...   # needs the moirai extra

``practice``: made-up data. Its flood lands at month 84, and the timeline is
labelled so that month reads as December 2015. The app says on every screen
that the numbers are not real.

``hmis``: the real Tamil Nadu HMIS district-month table, April 2013 onward
(the clean stretch). Only services with no missing month are used.
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from metavyn.drift import DistrictDetector
from metavyn.features import FeatureSpec
from metavyn.hmis import load_hmis_csv
from metavyn.recap import RecapEvent, RecapSpec, build_recap, write_recap
from metavyn.ridge import GlobalRidge
from metavyn.router import moirai_policy_suite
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
                "Chennai floods",
                flood,
                present,
                note="Pregnancy-care numbers barely moved, even in flooded districts.",
            )
        ],
        is_real_data=True,
    )
    if model == "moirai":
        from metavyn.moirai import MoiraiForecaster

        pretrained = MoiraiForecaster()
        recap = build_recap(
            panel, spec, make_model=pretrained.clone, policy=moirai_policy_suite()["metavyn"],
            make_detector=DistrictDetector,
        )
    else:
        recap = build_recap(
            panel, spec, make_model=lambda: GlobalRidge(spec=FeatureSpec(exog_names=()))
        )
    return write_recap(recap, OUT / "hmis.json")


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
    h.add_argument("--model", choices=("ridge", "moirai"), default="ridge")
    args = parser.parse_args()
    if args.source == "practice":
        path = practice(args.seed)
    else:
        path = hmis(args.csv, args.start, args.train_until, args.model)
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
