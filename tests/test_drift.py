import numpy as np
import pytest

from metavyn.backtest import calibrate_detector
from metavyn.drift import SeverityDetector, rank_severity
from metavyn.ridge import GlobalRidge
from metavyn.synthetic import default_scenario, regime_scenario


def test_rank_severity_is_the_empirical_cdf():
    null = np.arange(10.0)
    assert rank_severity(-1.0, null) == 0.0
    assert rank_severity(5.0, null) == pytest.approx(0.5)
    # Beyond the calibration range it saturates toward 1 without exceeding it.
    assert 0.9 < rank_severity(1000.0, null) <= 1.0


def test_rank_severity_handles_empty_and_degenerate_nulls():
    assert rank_severity(1.0, np.empty(0)) == 0.0
    assert rank_severity(5.0, np.ones(4)) == 1.0


def test_input_channel_is_silent_until_reference_fills():
    det = SeverityDetector()
    X = np.ones((5, 3))
    assert det.input_statistic(X) == 0.0


def test_residual_channel_tracks_the_tail_not_the_mean():
    det = SeverityDetector(tail_fraction=0.25)
    det._resid_scale = np.ones(8)
    quiet = np.zeros(8)
    # Two series blow up, six are fine: the mean barely moves, the tail does.
    localised = np.array([10.0, 10.0, 0, 0, 0, 0, 0, 0])
    assert det.residual_statistic(quiet) == 0.0
    assert det.residual_statistic(localised) == pytest.approx(10.0)


def test_calibrated_detector_separates_shock_from_quiet_months():
    panel, truth = default_scenario(seed=3)
    model = GlobalRidge()
    model.fit(panel, 72)
    det = SeverityDetector()
    calibrate_detector(panel, model, det, 72)

    severities = {}
    for t in range(72, panel.T):
        resid = np.log1p(np.maximum(panel.values[t], 0.0)) - model._predict_log(panel, t)
        severities[t] = det.update(t, model.builder.row(panel, t), resid).severity

    shock_start = truth["shocks"][0].start
    quiet = [s for t, s in severities.items() if not truth["shock_months"][t]]
    assert severities[shock_start] > np.mean(quiet)
    # A calibrated rank should not fire on most quiet months.
    assert np.mean([s >= 0.88 for s in quiet]) < 0.35


def test_drifting_series_flags_the_districts_that_were_hit():
    panel, truth = regime_scenario(seed=0)
    model = GlobalRidge()
    model.fit(panel, 72)
    det = SeverityDetector()
    calibrate_detector(panel, model, det, 72)

    hit = set(truth["shocks"][0].districts)
    affected = np.array([k.district in hit for k in panel.series])
    signal = None
    for t in range(72, 92):
        resid = np.log1p(np.maximum(panel.values[t], 0.0)) - model._predict_log(panel, t)
        signal = det.update(t, model.builder.row(panel, t), resid)

    flags = signal.drifting_series()
    assert flags is not None
    # Flagging should concentrate on the struck districts rather than spread
    # evenly across the panel.
    assert flags[affected].mean() > flags[~affected].mean()


def test_calibration_window_shrinks_to_fit_a_short_panel():
    panel, _ = default_scenario(seed=0)
    model = GlobalRidge()
    model.fit(panel, 40)
    # Asking for more months than exist should give back what fits, not fail:
    # a real HMIS extract is short, and a coarse null still beats none.
    times = calibrate_detector(panel, model, SeverityDetector(), 40, calibration_months=40)
    assert len(times) < 40
    assert min(times) >= 13 and max(times) == 39


def test_calibration_fails_when_the_panel_is_genuinely_too_short():
    panel, _ = default_scenario(seed=0)
    model = GlobalRidge()
    model.fit(panel, 25)
    with pytest.raises(ValueError, match="months to calibrate on"):
        calibrate_detector(panel, model, SeverityDetector(), 25)


def test_severity_keeps_growing_with_the_size_of_the_shock():
    """A collapse must outscore a mildly odd month, or no tier can be chosen by size."""
    from metavyn import GlobalRidge, inject_shock, make_panel
    from metavyn.backtest import run_adaptive
    from metavyn.router import MOIRAI_THRESHOLDS, NeverAdapt

    panel, _ = make_panel(n_districts=12, n_periods=80, seed=3)
    scores = []
    for size in (0.0, 0.5, 1.0, 3.0):
        hit = inject_shock(panel, ("D00", "D01", "D02", "D03"), 70, profile=(3.0,), size=size)
        run = run_adaptive(hit, GlobalRidge(), NeverAdapt(), 70)
        scores.append(run.signals[0].severity)
    assert scores == sorted(scores) and scores[0] < scores[-1]
    assert scores[-1] >= MOIRAI_THRESHOLDS[0][0]


def test_few_quiet_months_make_the_score_cautious_not_excitable():
    from metavyn.drift import MIN_SPREAD, chance_ordinary_is_lower, surprise

    # Six near-identical quiet readings: a small wobble is not a disaster.
    alike = np.array([0.85, 0.86, 0.84, 0.85, 0.87, 0.85])
    assert surprise(1.0, alike) < 1.0
    assert surprise(0.85 * (1 + MIN_SPREAD), alike) == pytest.approx(1.0)
    # The same reading is less alarming with less history behind it.
    rng = np.random.default_rng(0)
    long = rng.normal(0.5, 0.4, 60)
    short = np.array([0.1, 0.5, 0.9])
    assert chance_ordinary_is_lower(1.5, short) < chance_ordinary_is_lower(1.5, long)


def test_chance_matches_known_student_t_values():
    from metavyn.drift import chance_ordinary_is_lower

    quiet = np.array([-1.0, 0.0, 1.0])  # mean 0, sd 1, 2 degrees of freedom
    wide = (1 + 1 / 3) ** 0.5
    assert chance_ordinary_is_lower(2.920 * wide, quiet) == pytest.approx(0.95, abs=1e-3)
    assert chance_ordinary_is_lower(0.0, quiet) == pytest.approx(0.5)
    assert chance_ordinary_is_lower(-2.920 * wide, quiet) == pytest.approx(0.05, abs=1e-3)


def _district_scores(residual_shift):
    from metavyn import DistrictDetector, make_panel
    from metavyn.features import FeatureBuilder

    panel, _ = make_panel(n_districts=20, n_periods=60, seed=5)
    builder = FeatureBuilder()
    builder.freeze_scale(panel, 40)
    rng = np.random.default_rng(1)
    errors = {t: rng.normal(0, 0.2, panel.N) for t in range(25, 60)}
    det = DistrictDetector()
    det.calibrate(panel, builder, errors, list(range(25, 40)))
    hit = np.array([k.district == "D07" for k in panel.series])
    signals = [
        det.update(t, builder.row(panel, t), errors[t] + residual_shift * hit) for t in range(40, 60)
    ]
    return signals, hit


def test_one_struck_district_is_found_and_only_that_one():
    signals, hit = _district_scores(np.log(0.4))
    assert np.mean([s.severity >= 0.97 for s in signals]) == 1.0
    exact = np.mean([np.array_equal(s.flagged, hit) for s in signals])
    assert exact >= 0.9
    assert all(max(s.district_severity, key=s.district_severity.get) == "D07" for s in signals)


def test_twenty_district_alarms_do_not_multiply_false_alarms():
    signals, _ = _district_scores(0.0)
    assert np.mean([s.severity >= 0.88 for s in signals]) <= 0.2
