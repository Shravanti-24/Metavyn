"""Write app/recap.json, the file the web app plays back.

    python experiments/build_recap.py                # practice (made-up) data
    python experiments/build_recap.py --seed 3

The practice panel's flood lands at month 84. The timeline is labelled so that
month 84 reads as December 2015, the month of the Chennai floods, so the story
looks the way the real one will. The numbers are not real, and the app says so
on every screen.
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from metavyn.recap import RecapEvent, RecapSpec, build_recap, write_recap
from metavyn.synthetic import regime_scenario

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(ROOT / "app" / "recap.json"))
    args = parser.parse_args()

    panel, truth = regime_scenario(seed=args.seed)
    events = [RecapEvent(s.name.title(), s.start, tuple(s.districts)) for s in truth["shocks"]]
    spec = RecapSpec(
        title="Tamil Nadu floods, December 2015 (practice run)",
        data_note=(
            "Practice data: these numbers are made up by the computer so the "
            "replay can be built and tested. The real Tamil Nadu HMIS records "
            "will replace them."
        ),
        first_month=date(2008, 12, 1),  # month 84 -> 2015-12
        train_end=int(panel.T * 0.6),
        events=events,
        is_real_data=False,
    )
    path = write_recap(build_recap(panel, spec), args.out)
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
