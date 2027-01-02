"""What the website does with a prediction: rank districts, plan supplies, keep score.

Nothing here predicts anything. It turns the engine's numbers into answers to
"where first?", "how much do we need?" and "how often was it right?".
"""

from __future__ import annotations

from dataclasses import dataclass

LEVELS = ("Below usual", "About usual", "Above usual", "Far above usual")
ABOVE, FAR_ABOVE, BELOW = 1.25, 2.0, 0.8
MIN_EXTRA = 10  # "3 instead of 1" is three times the usual, but no reason to act
DAYS = 30


def level(mid: float, usual: float) -> int:
    """Index into :data:`LEVELS` for a prediction against the usual count."""
    if mid - usual >= MIN_EXTRA:
        if mid >= FAR_ABOVE * usual:
            return 3
        if mid >= ABOVE * usual:
            return 2
    if usual - mid >= MIN_EXTRA and mid <= BELOW * usual:
        return 0
    return 1


def reason(mid: float, usual: float) -> str:
    """One plain sentence on how a district compares with its usual count."""
    extra = round(mid) - round(usual)
    rank = level(mid, usual)
    if rank == 1:
        return f"close to the usual {usual:,.0f} for these dates"
    if rank == 0:
        return f"{-extra:,} fewer than the usual {usual:,.0f}"
    text = f"{extra:,} more than the usual {usual:,.0f} for these dates"
    return f"{text} ({mid / usual:.1f} times)" if usual >= 1 else text


@dataclass(frozen=True)
class Assumptions:
    """Shares are 0-1. ``None`` for fluids means we have no figure to plan with."""

    admitted: float
    days_in_hospital: float
    tests_positive: float
    need_fluids: float | None
    litres_each: float | None


# Where each number comes from is shown on the page and in docs/explained-supplies-planner.md.
DEFAULTS = {
    "dengue_confirmed_cases": Assumptions(0.33, 5.7, 0.38, 0.28, 5.3),
    "leptospirosis_confirmed_cases": Assumptions(1.0, 9.4, 0.28, None, None),
}


def supplies(patients: float, a: Assumptions) -> dict[str, float | None]:
    """What ``patients`` confirmed patients over 30 days would need."""
    admitted = patients * a.admitted
    fluids = None
    if a.need_fluids is not None and a.litres_each is not None:
        fluids = admitted * a.need_fluids * a.litres_each
    return {
        "admitted": admitted,
        # Patients arriving per day, times how long each one stays.
        "beds": admitted / DAYS * a.days_in_hospital,
        "tests": patients / a.tests_positive,
        "fluids": fluids,
    }


def scoreboard(rows: list[dict]) -> dict[str, float] | None:
    """Average miss of each method as a share of the patients who came.

    Each row has ``actual``, ``mid``, ``low``, ``high``, ``usual`` and ``copy_last``.
    Rows where any method or the truth is unknown are left out for all of them.
    """
    need = ("actual", "mid", "low", "high", "usual", "copy_last")
    rows = [r for r in rows if all(r[k] is not None for k in need)]
    came = sum(r["actual"] for r in rows)
    if not came:
        return None
    score = {
        k: sum(abs(r[k] - r["actual"]) for r in rows) / came for k in ("mid", "copy_last", "usual")
    }
    score["held"] = sum(r["low"] <= r["actual"] <= r["high"] for r in rows) / len(rows)
    score["guesses"] = len(rows)
    return score
