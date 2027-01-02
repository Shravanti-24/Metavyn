from datetime import date
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).parents[1] / "app" / "streamlit_app.py")


def test_site_opens_and_answers_for_any_date():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value.startswith("Metavyn - Drift Aware and Adaptive Transformer Framework")
    assert not any("unusual" in s.value.lower() for s in at.subheader)
    picker = at.date_input[0]
    for day in (picker.min, picker.max, date(2024, 7, 1), date(2026, 3, 31), date(2027, 1, 31)):
        at.date_input[0].set_value(day).run()
        assert not at.exception, day
    at.selectbox(key="ahead_place").set_value("Wayanad").run()
    at.button[0].click()
    assert not at.exception
