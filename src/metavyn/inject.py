"""Plant a pretend disaster in a real panel, for stress tests.

Real events come in whatever sizes they come in, so they can't show whether a
bigger disturbance gets a deeper repair. Planting shocks of chosen sizes can.
The result is **not** real data and must be labelled that way wherever shown.
"""

from __future__ import annotations

import numpy as np

from .panel import Panel

# Share of normal demand in each month from the disaster on: visits collapse
# while roads are cut, then overshoot as illness arrives, then settle.
COLLAPSE_THEN_SPIKE = (0.4, 1.6, 1.8, 1.5, 1.3, 1.15)
# A lasting change: demand settles at a new, higher level.
LASTING_RISE = (1.6,)


def inject_shock(
    panel: Panel,
    districts: tuple[str, ...],
    start: int,
    profile: tuple[float, ...] = COLLAPSE_THEN_SPIKE,
    size: float = 1.0,
    lasting: bool = False,
) -> Panel:
    """A copy of ``panel`` with demand in ``districts`` multiplied by ``profile``.

    Args:
        size: 0 leaves the panel unchanged, 1 applies the profile as given.
        lasting: hold the profile's last value to the end of the panel.
    """
    unknown = set(districts) - set(panel.districts())
    if unknown:
        raise ValueError(f"unknown districts: {sorted(unknown)}")
    months = panel.T - start
    factor = np.ones(months)
    n = min(len(profile), months)
    factor[:n] = profile[:n]
    if lasting:
        factor[n:] = profile[-1]
    factor = np.maximum(1.0 + size * (factor - 1.0), 0.0)
    values = panel.values.copy()
    hit = np.array([k.district in districts for k in panel.series])
    values[start:, hit] = np.round(values[start:, hit] * factor[:, None])
    return Panel(values, list(panel.series), dict(panel.exog), panel.month, panel.season_length)
