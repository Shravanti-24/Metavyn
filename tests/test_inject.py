import numpy as np
import pytest

from metavyn import inject_shock, make_panel


def test_shock_changes_only_the_chosen_districts_and_months():
    panel, _ = make_panel(n_districts=4, n_periods=40, seed=0)
    out = inject_shock(panel, ("D01",), 30, profile=(0.5, 2.0))
    hit = np.array([k.district == "D01" for k in panel.series])
    assert np.array_equal(out.values[:, ~hit], panel.values[:, ~hit])
    assert np.array_equal(out.values[:30], panel.values[:30])
    assert np.array_equal(out.values[31, hit], 2 * panel.values[31, hit])
    assert np.array_equal(out.values[32:], panel.values[32:])
    held = inject_shock(panel, ("D01",), 30, profile=(2.0,), lasting=True)
    assert np.array_equal(held.values[30:, hit], 2 * panel.values[30:, hit])
    assert np.array_equal(inject_shock(panel, ("D01",), 30, size=0).values, panel.values)
    with pytest.raises(ValueError):
        inject_shock(panel, ("nowhere",), 30)
