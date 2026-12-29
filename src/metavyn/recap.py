"""Build a month-by-month "past recap" of one backtest, for the web app.

The web app never runs a model. It plays back a file written here, ahead of
time, so it fits comfortably inside a free hosting tier and always shows
exactly the same story.

Any :class:`~metavyn.panel.Panel` works. Today that is the synthetic panel;
when the Tamil Nadu HMIS extract is loaded into a ``Panel`` the same function
produces the real recap with no change to the app.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

from .backtest import run_adaptive
from .base import DEFAULT_QUANTILES, AdaptiveForecaster
from .drift import DistrictDetector, SeverityDetector
from .metrics import seasonal_naive_scale
from .panel import Panel
from .ridge import GlobalRidge
from .router import NeverAdapt, Policy, SeverityRouter

RECAP_VERSION = 1

TIER_PLAIN = {
    "none": "Left the model alone",
    "bias": "Small nudge (per-series offsets)",
    "local_lowrank": "Targeted fix (only the districts that moved)",
    "lowrank": "Medium repair (small shared update)",
    "head": "Small repair (output layer only)",
    "lora": "Medium repair (small add-ons)",
    "lora_replay": "Deep repair (add-ons, while revising normal months)",
    "full": "Full refit with memory of the past",
}


@dataclass
class RecapEvent:
    """A disaster to mark on the timeline."""

    name: str
    start: int
    districts: tuple[str, ...] = ()
    note: str = ""


@dataclass
class RecapSpec:
    """What the recap is about, as it should be shown to a viewer."""

    title: str
    data_note: str
    train_end: int
    first_month: date | None = None
    month_labels: list[str] | None = None
    events: list[RecapEvent] = field(default_factory=list)
    is_real_data: bool = False
    source: str = ""


def _month_label(first: date, offset: int) -> str:
    total = first.year * 12 + (first.month - 1) + offset
    return f"{total // 12:04d}-{total % 12 + 1:02d}"


def _round(a: np.ndarray, digits: int = 2) -> list:
    return np.round(np.asarray(a, dtype=float), digits).tolist()


def build_recap(
    panel: Panel,
    spec: RecapSpec,
    *,
    horizon: int = 1,
    make_model: Callable[[], AdaptiveForecaster] | None = None,
    policy: Policy | None = None,
    make_detector: Callable[[], SeverityDetector | DistrictDetector] = SeverityDetector,
) -> dict:
    """Replay ``panel`` month by month with Metavyn and a frozen model.

    ``make_model`` returns a fresh, unfitted forecaster; the default is the
    standard ridge, which expects a ``rainfall`` driver on the panel. ``policy``
    must route to tiers that model has; the default suits the ridge.
    ``make_detector`` picks one score for the panel or one per district.
    """
    end = spec.train_end
    make_model = make_model or (lambda: GlobalRidge(horizon=horizon))
    frozen = run_adaptive(
        panel, make_model(), NeverAdapt(), end, label="frozen", detector=make_detector()
    )
    metavyn = run_adaptive(
        panel, make_model(), policy or SeverityRouter(), end, label="metavyn",
        detector=make_detector(),
    )
    scale = seasonal_naive_scale(panel.values[:end], panel.season_length)
    lo = DEFAULT_QUANTILES.index(0.1)
    hi = DEFAULT_QUANTILES.index(0.9)

    districts = panel.districts()
    indicators = panel.indicators()
    col = {(k.district, k.indicator): j for j, k in enumerate(panel.series)}

    def err_by_district(run) -> list[list[float]]:
        err = np.abs(run.forecasts - run.actuals) / scale[None, :]
        out = []
        for d in districts:
            idx = [j for j, k in enumerate(panel.series) if k.district == d]
            out.append(_round(err[:, idx].mean(axis=1), 3))
        return out  # [district][month]

    series = {}
    for d in districts:
        for ind in indicators:
            j = col[(d, ind)]
            series[f"{d}|{ind}"] = {
                "actual": _round(panel.values[:, j], 1),
                "metavyn": _round(metavyn.forecasts[:, j], 1),
                "frozen": _round(frozen.forecasts[:, j], 1),
                "low": _round(metavyn.quantiles[:, j, lo], 1),
                "high": _round(metavyn.quantiles[:, j, hi], 1),
            }

    log = []
    for i, (sig, tier, cost) in enumerate(
        zip(metavyn.signals, metavyn.tiers, metavyn.params_updated)
    ):
        flagged = sig.drifting_series()
        moved = list(metavyn.repaired_districts[i]) or (
            sorted({panel.series[j].district for j in np.flatnonzero(flagged)})
            if flagged is not None
            else []
        )
        log.append(
            {
                "t": int(sig.t),
                "severity": round(float(sig.severity), 3),
                "s_input": round(float(sig.s_input), 3),
                "s_residual": round(float(sig.s_residual), 3),
                "s_persistent": round(float(sig.s_persistent), 3),
                "tier": tier,
                "tier_plain": TIER_PLAIN.get(tier, tier),
                "params": int(cost),
                "districts_moved": moved,
                "mase_metavyn": round(float(np.mean(np.abs(metavyn.forecasts[i] - metavyn.actuals[i]) / scale)), 3),
                "mase_frozen": round(float(np.mean(np.abs(frozen.forecasts[i] - frozen.actuals[i]) / scale)), 3),
            }
        )

    return {
        "version": RECAP_VERSION,
        "title": spec.title,
        "data_note": spec.data_note,
        "is_real_data": spec.is_real_data,
        "source": spec.source,
        "months": spec.month_labels
        or [_month_label(spec.first_month, t) for t in range(panel.T)],
        "eval_start": end,
        "districts": districts,
        "indicators": indicators,
        "events": [
            {"name": e.name, "start": e.start, "districts": list(e.districts), "note": e.note}
            for e in spec.events
        ],
        "log": log,
        "district_error": {
            "metavyn": err_by_district(metavyn),
            "frozen": err_by_district(frozen),
        },
        "series": series,
        "totals": {
            "mase_metavyn": round(metavyn.report.mase, 4),
            "mase_frozen": round(frozen.report.mase, 4),
            "params_metavyn": metavyn.total_params_updated,
            "adaptations": metavyn.n_adaptations,
        },
    }


def write_recap(recap: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(recap, separators=(",", ":")))
    return path
