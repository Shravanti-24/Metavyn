import pytest

from metavyn.planning import Assumptions, level, reason, scoreboard, supplies


def test_level_needs_both_a_ratio_and_real_patients():
    assert level(200, 90) == 3
    assert level(130, 100) == 2
    assert level(105, 100) == 1
    assert level(50, 100) == 0
    assert level(3, 1) == 1  # three times the usual, but only two more people
    assert level(12, 0) == 3


def test_reason_reads_plainly():
    assert reason(200, 100) == "100 more than the usual 100 for these dates (2.0 times)"
    assert "times" not in reason(12, 0)
    assert reason(50, 100) == "50 fewer than the usual 100"


def test_supplies():
    a = Assumptions(0.5, 6, 0.25, 0.2, 5)
    need = supplies(300, a)
    assert need == {"admitted": 150, "beds": 30, "tests": 1200, "fluids": 150}
    assert supplies(300, Assumptions(1, 9, 0.5, None, None))["fluids"] is None


def test_scoreboard_judges_every_method_on_the_same_rows():
    full = {"actual": 100, "mid": 90, "low": 80, "high": 120, "usual": 50, "copy_last": 130}
    late = {**full, "low": 101}
    got = scoreboard([full, late, {**full, "copy_last": None}, {**full, "actual": None}])
    assert got == pytest.approx(
        {"mid": 0.1, "copy_last": 0.3, "usual": 0.5, "held": 0.5, "guesses": 2}
    )
    assert scoreboard([]) is None
