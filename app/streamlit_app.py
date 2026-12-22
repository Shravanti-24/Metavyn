"""Metavyn past recap: replay a disaster month by month.

Run locally:   streamlit run app/streamlit_app.py
The app only reads the files in app/recaps/. Rebuild them with experiments/build_recap.py.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

RECAPS = Path(__file__).with_name("recaps")
SOURCES = {
    "Brazil dengue epidemic 2024 (real)": "dengue.json",
    "Tamil Nadu pregnancy care (real)": "hmis.json",
    "Practice run (made-up flood)": "practice.json",
}
INDICATOR_NAMES = {
    "anc_registered": "Pregnant women registered",
    "anc_first_trimester": "Registered in first 3 months of pregnancy",
    "anc_3_checkups": "Got 3 pregnancy check-ups",
    "tt1_given": "Tetanus shot, first dose",
    "tt2_or_booster_given": "Tetanus shot, second dose or booster",
    "ifa_100_tablets_given": "Given 100 iron tablets",
    "anaemia_hb_below_11": "Found anaemic (Hb below 11)",
    "jsy_registered": "Registered for JSY cash support",
    "dengue_cases": "Dengue cases",
    "dengue_hospital_admissions": "Dengue hospital admissions",
}
DATA_CREDIT = {
    "hmis.json": "HMIS, Ministry of Health and Family Welfare, via data.gov.in",
    "dengue.json": "SINAN dengue, Ministério da Saúde, via OpenDATASUS",
}
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#8a8f98"
TIER_ORDER = ["none", "bias", "local_lowrank", "lowrank", "full"]
TIER_SHORT = {
    "none": "No change",
    "bias": "Small nudge",
    "local_lowrank": "Targeted fix",
    "lowrank": "Medium repair",
    "full": "Full refit",
}

st.set_page_config(page_title="Metavyn: past recap", page_icon="🌊", layout="wide")


@st.cache_data
def load(filename: str) -> dict:
    return json.loads((RECAPS / filename).read_text())


def pretty(name: str) -> str:
    if len(name) == 3 and name[0] == "D" and name[1:].isdigit():
        return f"District {int(name[1:]) + 1}"
    if name in INDICATOR_NAMES:
        return INDICATOR_NAMES[name]
    # Code-style names (fever_cases) get tidied; real place names are left alone.
    return name.replace("_", " ").capitalize() if name.islower() else name


available = {k: v for k, v in SOURCES.items() if (RECAPS / v).exists()}
st.title("Metavyn: past recap")
source = st.radio("Data", list(available), horizontal=True, label_visibility="collapsed")
if st.session_state.get("source") != source:
    st.session_state.source = source
    st.session_state.pop("t", None)
    st.session_state.playing = False
r = load(available[source])
months = r["months"]
log = {row["t"]: row for row in r["log"]}
first, last = r["eval_start"], len(months) - 1

# ---------- header ----------
st.caption(r["title"])
if r["is_real_data"]:
    st.info(f"📋 {r['data_note']}")
else:
    st.warning(f"⚠️ {r['data_note']}")

with st.expander("What am I looking at?", expanded=False):
    st.markdown(
        """
Think of Metavyn as a **weather forecaster for hospital workload**. Every month it
predicts how many people each district (or state) will need to treat or serve.

When a disaster hits, the old patterns stop working, the way last year's traffic
map is useless the day a bridge collapses. Metavyn **notices** that its guesses
have started going wrong, **grades how bad** it is (like a doctor grading a
fever), and then picks **how much to repair itself**: from leaving things alone,
to a small nudge, to a full rebuild. Small problems get small fixes, so it
doesn't waste effort.

This page **replays history** one month at a time. Press ▶ Play or drag the
slider. The orange line is the same model that was **never repaired**, so you
can see whether repairing helped.
"""
    )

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
    flooded = [d for e in r["events"] for d in e["districts"]]
    d_default = r["districts"].index(flooded[0]) if flooded else 0
    area = r.get("area_label", "District")
    district = st.selectbox(area, r["districts"], index=d_default, format_func=pretty)
with c4:
    preferred = [i for i in ("anc_registered", "dengue_cases") if i in r["indicators"]]
    i_default = r["indicators"].index(preferred[0]) if preferred else 0
    indicator = st.selectbox("What to count", r["indicators"], index=i_default, format_func=pretty)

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
    st.error(f"🌊 **{e['name']} hit this month** ({hit}).{note}")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Month", months[t])
m2.metric("How unusual (0 to 1)", f"{now['severity']:.2f}")
m3.metric("Metavyn's decision", TIER_SHORT.get(now["tier"], now["tier"]))
so_far = [log[i] for i in range(first, t + 1)]
m4.metric("Settings changed so far", f"{sum(x['params'] for x in so_far):,}")

if now["tier"] == "none":
    st.markdown(f"**In plain words:** {now['tier_plain']}. Nothing looked unusual enough to act on.")
else:
    moved = ", ".join(pretty(d) for d in now["districts_moved"]) or "none singled out"
    st.markdown(f"**In plain words:** {now['tier_plain']}. Places it repaired for: {moved}.")

# ---------- charts ----------
left, right = st.columns([3, 2])

with left:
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

with right:
    st.subheader("How unusual each month looked")
    sev = pd.DataFrame(
        [
            {"month": pd.to_datetime(months[i]), "severity": log[i]["severity"], "decision": TIER_SHORT[log[i]["tier"]]}
            for i in range(first, t + 1)
        ]
    )
    bars = alt.Chart(sev).mark_bar(color=BLUE, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("month:T", title=None, scale=alt.Scale(domain=[pd.to_datetime(months[first]), pd.to_datetime(months[last])])),
        y=alt.Y("severity:Q", title="0 = normal, 1 = extreme", scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip("month:T", format="%b %Y"), alt.Tooltip("severity:Q", format=".2f"), "decision:N"],
    )
    st.altair_chart(bars.properties(height=320), width="stretch")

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
    "\"Miss\" is how far off the forecast was, compared with simply copying last "
    "year's number for the same month. Below 1 means better than that simple guess. "
    "Lower is better."
)

# ---------- audit log ----------
st.subheader("Decision diary")
st.caption("Every month Metavyn writes down what it saw and what it did, so a person can check its reasoning.")
diary = pd.DataFrame(
    [
        {
            "Month": months[x["t"]],
            "How unusual": x["severity"],
            "Decision": TIER_SHORT[x["tier"]],
            "Settings changed": x["params"],
            "Places repaired for": ", ".join(pretty(d) for d in x["districts_moved"]) if x["tier"] != "none" else "",
        }
        for x in reversed(so_far)
    ]
)
st.dataframe(diary, hide_index=True, width="stretch", height=280)

st.caption(
    "Metavyn capstone · CMR University · code: github.com/Shravanti-24/metavyn"
    + (f" · data: {DATA_CREDIT[available[source]]}" if available[source] in DATA_CREDIT else "")
)

# ---------- playback ----------
if st.session_state.playing:
    if st.session_state.t < last:
        time.sleep(0.8)
        st.session_state.t += 1
        st.rerun()
    else:
        st.session_state.playing = False
