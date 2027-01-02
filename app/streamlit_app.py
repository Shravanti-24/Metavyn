"""The Metavyn website: the next 30 days from any date, and a replay of past outbreaks.

Run locally:   streamlit run app/streamlit_app.py
The app never runs the AI model. It reads files made ahead of time by
experiments/build_recap.py: app/outlook.json and app/recaps/kerala.json.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import altair as alt
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))  # the free host does not install the package
from metavyn.outlook import WINDOW_DAYS, outlook_for  # noqa: E402

TITLE = (
    "Metavyn - Drift Aware and Adaptive Transformer Framework "
    "for Humanitarian Demand Forecasting"
)
INDICATOR_NAMES = {
    "dengue_confirmed_cases": "Dengue patients (confirmed)",
    "leptospirosis_confirmed_cases": "Rat fever patients (leptospirosis, confirmed)",
}
SHORT_NAMES = {
    "dengue_confirmed_cases": "dengue",
    "leptospirosis_confirmed_cases": "rat fever",
}
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#8a8f98"
TIER_SHORT = {
    "none": "No change",
    "head": "Small repair",
    "lora": "Medium repair",
    "lora_replay": "Deep repair",
}

st.set_page_config(page_title="Metavyn", page_icon="📈", layout="wide")


@st.cache_data
def load(name: str, changed: float) -> dict:
    """``changed`` is the file's timestamp, so a new file is never served stale."""
    return json.loads((HERE / name).read_text())


def read(name: str) -> dict:
    return load(name, (HERE / name).stat().st_mtime)


def pretty(name: str) -> str:
    return INDICATOR_NAMES.get(name, name)


def day(d: date) -> str:
    return f"{d.day} {d:%b %Y}"


def month_name(label: str) -> str:
    return f"{date(int(label[:4]), int(label[5:7]), 1):%B %Y}"


def add_months(label: str, n: int) -> date:
    total = int(label[:4]) * 12 + int(label[5:7]) - 1 + n
    return date(total // 12, total % 12 + 1, 1)


o = read("outlook.json")
r = read("recaps/kerala.json")

# The full title is long, so let it shrink on a phone.
st.html("<style>h1 {font-size: clamp(1.5rem, 3.4vw, 2.5rem) !important}</style>")
st.caption("PROJECT")
st.title(TITLE)
st.markdown(
    "Metavyn estimates how many **dengue** and **rat fever** patients Kerala's 14 districts "
    "should prepare for, and keeps a record of when its own guesses start going wrong."
)

ahead_tab, past_tab, how_tab = st.tabs(["Next 30 days", "Past outbreaks, replayed", "How it works"])

# ====================================================== next 30 days
with ahead_tab:
    today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
    earliest = add_months(o["months"][o["show_from"]], 0)
    end_of_file = add_months(o["months"][0], o["newest_origin"] + o["horizon"])
    latest = end_of_file - timedelta(days=WINDOW_DAYS)
    f1, f2, f3 = st.columns(3)
    start = f1.date_input(
        "Starting from",
        value=min(max(today, earliest), latest),
        min_value=earliest,
        max_value=latest,
        format="DD/MM/YYYY",
        help="Opens on today's date. Pick any other date to see the 30 days from there.",
    )
    illness = f2.selectbox("Illness", o["indicators"], format_func=pretty, key="ahead_illness")
    place = f3.selectbox("Place", [o["whole"], *o["districts"]], key="ahead_place",
                         format_func=lambda p: f"All of {p}" if p == o["whole"] else p)

    g = outlook_for(o, start, place, illness)
    finish = start + timedelta(days=WINDOW_DAYS - 1)
    where = f"all of {place}" if place == o["whole"] else place
    st.subheader(f"{day(start)} to {day(finish)}, {where}")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Predicted {SHORT_NAMES[illness]} patients", f"about {g['mid']:,.0f}")
    k2.metric("Likely range", f"{g['low']:,.0f} to {g['high']:,.0f}")
    k3.metric("Usual for these 30 days", f"{g['usual']:,.0f}",
              help="The middle value of the same calendar months over the last five known years.")
    if g["happened"] is not None:
        k4.metric("What really happened", f"about {g['happened']:,.0f}",
                  help="Worked out from monthly totals, so it is close but not exact.")
    else:
        k4.metric("Newest count used", month_name(g["known_until"]))

    steps = min(g["months_ahead"], len(o["tests"][illness]))
    test = o["tests"][illness][steps - 1]
    off, held = (
        (test["state_ours"], test["state_inside_range"])
        if place == o["whole"]
        else (test["ours"], test["inside_range"])
    )
    period = f"{o['test_period'][0][:4]} to {o['test_period'][1][:4]}"
    st.warning(
        f"**How far to trust this.** The newest count behind it is from "
        f"**{month_name(g['known_until'])}**, so it looks up to {g['months_ahead']} "
        f"month{'s' if g['months_ahead'] > 1 else ''} past the last real number. "
        f"{'Guesses 12 months ahead' if g['months_ahead'] > 12 else 'Guesses that far ahead'}, "
        f"tested on {period}, were off by about **{off:.0%}** of the patients who came, and the "
        f"likely range held the real number {held:.0%} of the time. Big waves were guessed too low. "
        "Don't use it for real medical decisions.",
        icon="⚠️",
    )

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("**Month by month: real counts, then the prediction**")
        key = f"{place}|{illness}"
        labels = o["months"]
        origin = labels.index(g["known_until"]) + 1
        block = o["guesses"][str(origin)][key]
        n_ahead = g["months_ahead"]
        real = pd.DataFrame(
            [
                {"month": add_months(labels[0], i), "patients": v, "Line": "Real count"}
                for i, v in enumerate(o["actual"][key])
                if origin - 36 <= i < origin + n_ahead
            ]
        )
        # A blank month stays in the table so that the line breaks there.
        last_real = o["actual"][key][origin - 1]
        joined = {"month": add_months(labels[0], origin - 1), "Line": "Prediction",
                  "patients": last_real, "low": last_real, "high": last_real}
        guess = pd.DataFrame(
            [joined]
            + [
                {"month": add_months(labels[0], origin + h), "Line": "Prediction",
                 "patients": block["mid"][h], "low": block["low"][h], "high": block["high"][h]}
                for h in range(n_ahead)
            ]
        )
        for frame in (real, guess):
            frame["month"] = pd.to_datetime(frame["month"])
        colour = alt.Color(
            "Line:N",
            scale=alt.Scale(domain=["Real count", "Prediction"], range=[INK, BLUE]),
            legend=alt.Legend(orient="top", title=None),
        )
        tip = [alt.Tooltip("month:T", format="%b %Y", title="Month"), "Line:N",
               alt.Tooltip("patients:Q", format=",.0f", title="Patients")]
        x = alt.X("month:T", title=None)
        y = alt.Y("patients:Q", title="Patients per month")
        area = alt.Chart(guess).mark_area(color=BLUE, opacity=0.15).encode(x=x, y="low:Q", y2="high:Q")
        lines = [
            alt.Chart(f).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=36)).encode(
                x=x, y=y, color=colour, tooltip=tip)
            for f in (real, guess)
        ]
        st.altair_chart(alt.layer(area, *lines).properties(height=340), width="stretch")
        gap = o["missing_months"]
        st.caption(
            "The shaded band is the likely range."
            + (f" The break in the black line is {month_name(gap[0])} to {month_name(gap[-1])}: "
               "we have no district counts for those months, so they are left blank."
               if gap and origin > labels.index(gap[0]) else "")
        )

    with right:
        st.markdown(f"**Each district, {day(start)} to {day(finish)}**")
        table = pd.DataFrame(
            [{"District": d, **outlook_for(o, start, d, illness)} for d in o["districts"]]
        )
        order = table.sort_values("mid", ascending=False)["District"].tolist()
        dy = alt.Y("District:N", sort=order, title=None, axis=alt.Axis(labelLimit=200))
        dtip = ["District:N", alt.Tooltip("mid:Q", format=",.0f", title="Predicted"),
                alt.Tooltip("low:Q", format=",.0f", title="Low"),
                alt.Tooltip("high:Q", format=",.0f", title="High")]
        bars = alt.Chart(table).mark_bar(color=BLUE, height=12, cornerRadiusEnd=4).encode(
            x=alt.X("mid:Q", title="Patients in the 30 days"), y=dy, tooltip=dtip)
        span = alt.Chart(table).mark_rule(color=MUTED, strokeWidth=2).encode(
            x="low:Q", x2="high:Q", y=dy, tooltip=dtip)
        st.altair_chart(alt.layer(bars, span).properties(height=380), width="stretch")
        st.caption("Blue bar: the prediction. Grey line: the likely range.")

    with st.expander("See the district numbers as a table"):
        names = {"District": "District", "mid": "Predicted", "low": "Low", "high": "High",
                 "usual": "Usual for these dates"}
        if g["happened"] is not None:
            names["happened"] = "What really happened (about)"
        shown = table[list(names)].rename(columns=names).sort_values("Predicted", ascending=False)
        shown = shown.round(0).astype({c: int for c in shown.columns if c != "District"})
        st.dataframe(shown, hide_index=True, width="stretch")
    st.caption(
        "Kerala publishes totals, not a clean daily history, so this is one total for the 30 days "
        "rather than a number for each day. Only confirmed patients are counted; the true number "
        "of sick people is higher."
    )

# ====================================================== replay
with past_tab:
    st.markdown(
        "This replays real history one month at a time, from January 2023 to December 2025. "
        "Each month Metavyn guesses first and only then sees the real count. Press Play or drag "
        "the slider. The alarm **rang in June and July 2023** as that wave took off, and "
        "**missed the bigger wave of July 2024**."
    )
    months = r["months"]
    log = {row["t"]: row for row in r["log"]}
    first, last = r["eval_start"], len(months) - 1

    # ---------- controls ----------
    if "t" not in st.session_state:
        st.session_state.t = first
    if "playing" not in st.session_state:
        st.session_state.playing = False

    c1, c2, c3, c4 = st.columns([1, 1, 2, 2])
    with c1:
        if st.button("⏸ Pause" if st.session_state.playing else "▶ Play", width="stretch"):
            st.session_state.playing = not st.session_state.playing
            if st.session_state.playing and st.session_state.t >= last:
                st.session_state.t = first
    with c2:
        if st.button("⏮ Restart", width="stretch"):
            st.session_state.t = first
            st.session_state.playing = False
    with c3:
        struck = [d for e in r["events"] for d in e["districts"]]
        d_default = r["districts"].index(struck[0]) if struck else 0
        district = st.selectbox("District", r["districts"], index=d_default, format_func=pretty)
    with c4:
        indicator = st.selectbox("What to count", r["indicators"], format_func=pretty)

    t = st.select_slider(
        "Month",
        options=list(range(first, last + 1)),
        value=st.session_state.t,
        format_func=lambda i: months[i],
    )
    st.session_state.t = t
    now = log[t]

    # ---------- this month ----------
    events_now = [e for e in r["events"] if e["start"] == t]
    for e in events_now:
        hit = ", ".join(pretty(d) for d in e["districts"]) or "all districts"
        note = f" {e['note']}" if e.get("note") else ""
        st.error(f"🚨 **{e['name']} this month** ({hit}).{note}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Month", months[t])
    m2.metric("Alarm", "🔔 Rang" if now["tier"] != "none" else "Quiet")
    m3.metric("Repair chosen", TIER_SHORT.get(now["tier"], now["tier"]))
    so_far = [log[i] for i in range(first, t + 1)]
    m4.metric("Settings changed so far", f"{sum(x['params'] for x in so_far):,}")

    if now["tier"] == "none":
        st.markdown(f"**In plain words:** {now['tier_plain']}. Nothing looked unusual enough to act on.")
    else:
        moved = ", ".join(pretty(d) for d in now["districts_moved"]) or "none singled out"
        st.markdown(f"**In plain words:** {now['tier_plain']}. Districts it repaired for: {moved}.")

    # ---------- charts ----------
    st.subheader(f"{pretty(indicator)} in {pretty(district)}")
    s = r["series"][f"{district}|{indicator}"]
    lo_t = max(0, first - 24)
    rows = []
    for i in range(lo_t, t + 1):
        rows.append({"month": months[i], "What happened": "Actual", "cases": s["actual"][i]})
    for i in range(first, t + 1):
        k = i - first
        rows.append({"month": months[i], "What happened": "Metavyn's forecast", "cases": s["metavyn"][k]})
        rows.append({"month": months[i], "What happened": "Never-repaired model", "cases": s["frozen"][k]})
    df = pd.DataFrame(rows)
    df["month"] = pd.to_datetime(df["month"])
    band = pd.DataFrame(
        {
            "month": pd.to_datetime([months[i] for i in range(first, t + 1)]),
            "low": s["low"][: t - first + 1],
            "high": s["high"][: t - first + 1],
        }
    )
    color = alt.Color(
        "What happened:N",
        scale=alt.Scale(
            domain=["Actual", "Metavyn's forecast", "Never-repaired model"],
            range=[INK, BLUE, ORANGE],
        ),
        legend=alt.Legend(orient="top", title=None),
    )
    x = alt.X("month:T", title=None, scale=alt.Scale(domain=[pd.to_datetime(months[lo_t]), pd.to_datetime(months[last])]))
    area = alt.Chart(band).mark_area(opacity=0.15, color=BLUE).encode(
        x=x, y="low:Q", y2="high:Q", tooltip=[alt.Tooltip("month:T", format="%b %Y"), "low:Q", "high:Q"]
    )
    base = alt.Chart(df).encode(
        x=x,
        y=alt.Y("cases:Q", title="Count per month"),
        color=color,
        tooltip=[alt.Tooltip("month:T", format="%b %Y"), "What happened:N", alt.Tooltip("cases:Q", format=",.0f")],
    )
    pick = lambda name: alt.datum["What happened"] == name  # noqa: E731
    # Drawn bottom to top so Metavyn's line is never hidden under the others.
    frozen_line = base.transform_filter(pick("Never-repaired model")).mark_line(strokeWidth=2, strokeDash=[5, 3])
    actual_line = base.transform_filter(pick("Actual")).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=28))
    metavyn_line = base.transform_filter(pick("Metavyn's forecast")).mark_line(strokeWidth=2.5)
    lines = alt.layer(frozen_line, actual_line, metavyn_line)
    rules = [
        alt.Chart(pd.DataFrame({"month": [pd.to_datetime(months[e["start"]])], "label": [e["name"]]}))
        .mark_rule(color=MUTED, strokeDash=[2, 2])
        .encode(x="month:T", tooltip=["label:N"])
        for e in r["events"]
        if e["start"] <= t
    ]
    st.altair_chart(alt.layer(area, lines, *rules).properties(height=320), width="stretch")
    st.caption(
        "Shaded band: the range Metavyn expected 8 times out of 10. Where the orange "
        "dashed line is missing, it is hidden under the blue one: the two models agree "
        "until Metavyn repairs itself."
    )

    # ---------- scoreboard ----------
    st.subheader("Scoreboard so far")
    err_m = sum(x["mase_metavyn"] for x in so_far) / len(so_far)
    err_f = sum(x["mase_frozen"] for x in so_far) / len(so_far)
    b1, b2, b3 = st.columns(3)
    b1.metric("Metavyn's average miss", f"{err_m:.3f}")
    b2.metric("Never-repaired model's average miss", f"{err_f:.3f}")
    diff = 100 * (err_m - err_f) / err_f
    if abs(diff) < 0.05:
        b3.metric("Difference", "Same")
    else:
        b3.metric("Difference", f"{diff:+.1f}%", delta="better" if diff < 0 else "worse", delta_color="normal" if diff < 0 else "inverse")
    st.caption(
        "\"Miss\" is how far off the forecast was. 1 is the usual error, in the years before "
        "this replay, from simply copying the same month of the year before. An outbreak "
        "makes every forecast harder, so it can go above 1. Lower is better."
    )

    # ---------- audit log ----------
    st.subheader("Decision diary")
    st.caption("Every month Metavyn writes down what it saw and what it did, so a person can check its reasoning.")
    diary = pd.DataFrame(
        [
            {
                "Month": months[x["t"]],
                "Alarm score (rings at 0.88)": x["severity"],
                "Decision": TIER_SHORT[x["tier"]],
                "Settings changed": x["params"],
                "Districts repaired for": ", ".join(pretty(d) for d in x["districts_moved"]) if x["tier"] != "none" else "",
            }
            for x in reversed(so_far)
        ]
    )
    st.dataframe(diary, hide_index=True, width="stretch", height=280)

# ====================================================== how it works
with how_tab:
    st.markdown(
        """
Think of a **weather office for hospitals**.

1. **Guess.** Moirai, a ready-trained transformer (an AI model that reads sequences), looks at
   each district's past monthly counts and predicts what comes next. For three or more months
   ahead, its guess is averaged with the usual count for that time of year.
2. **Notice.** When the real count arrives, every district's guess is checked. If a district is
   far off compared with ordinary months, its alarm rings. This is the *drift aware* part.
3. **Repair.** The worse the miss, the bigger the repair, and only the districts whose alarm
   rang get it. This is the *adaptive* part.
4. **Write it down.** Every decision goes in a diary, even "did nothing".

The repairs belong to the month-by-month replay. The 30-day prediction uses the unrepaired model.
"""
    )
    st.subheader("How good is it?")
    near, far = (o["tests"]["dengue_confirmed_cases"][i] for i in (0, 2))
    st.markdown(
        f"Average miss on dengue in each district, {o['test_period'][0][:4]} to "
        f"{o['test_period'][1][:4]}, as a share of the patients who came. Lower is better."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {"Method": name, "1 month ahead": f"{near[k]:.0%}", "3 months ahead": f"{far[k]:.0%}"}
                for name, k in (
                    ("Metavyn", "ours"),
                    ("Copy the last known month", "copy_last_month"),
                    ("Usual count for that month", "usual_for_month"),
                )
            ]
        ),
        hide_index=True,
    )
    st.markdown(
        """
- **One month ahead, it only ties** with copying last month's number. Its advantage shows
  further ahead.
- **It guesses big waves too low.** In July 2024 it expected less than half of the dengue patients
  who came.
- **Repairs have not made the forecasts more accurate.** We tested them and say so openly.
"""
    )
    st.subheader("What it uses, and what it doesn't")
    st.markdown(
        f"""
Only past counts of confirmed patients. Rainfall, disaster alerts and flood maps are not part of
this project.

**Data:** {o['source']}. Newest month: {month_name(o['months'][-1])}.
"""
    )

st.divider()
st.caption(
    "Metavyn capstone, CMR University. Code: github.com/Shravanti-24/metavyn. "
    "A student project, not medical advice."
)

# ---------- playback ----------
if st.session_state.playing:
    if st.session_state.t < last:
        time.sleep(0.8)
        st.session_state.t += 1
        st.rerun()
    else:
        st.session_state.playing = False
