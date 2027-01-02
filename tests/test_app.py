from datetime import date
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).parents[1] / "app" / "streamlit_app.py")


@pytest.fixture
def site():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    return at


def metric(at, label):
    return next(m.value for m in at.metric if m.label == label)


def test_site_opens_and_answers_for_any_date(site):
    assert site.title[0].value.startswith("Metavyn - Drift Aware and Adaptive Transformer Framework")
    picker = site.date_input[0]
    for day in (picker.min, picker.max, date(2024, 7, 1), date(2026, 3, 31)):
        site.date_input[0].set_value(day).run()
        assert not site.exception, day
    site.selectbox(key="illness").set_value("leptospirosis_confirmed_cases").run()
    assert not site.exception


def test_planner_follows_the_district_and_the_stock_typed_in(site):
    site.selectbox(key="place").set_value("Wayanad").run()
    assert site.selectbox(key="plan_place").value == "Wayanad"
    site.number_input(key="have_dengue_confirmed_cases_1").set_value(10**6).run()
    assert "Enough" in [m.value for m in site.metric if m.label == "Still needed"]


def test_record_scoreboard_and_diary_share_one_month(site):
    last = site.select_slider(key="until").value
    everything = metric(site, "Really came")
    next(b for b in site.button if "Restart" in b.label).click().run()
    first = site.select_slider(key="until").value
    assert first < last
    assert metric(site, "Really came") != everything
    diary = next(d.value for d in site.dataframe if "What it did" in d.value)
    assert len(diary) == 1
