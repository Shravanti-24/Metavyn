"""The Metavyn website: where to act in the next 30 days, what to get ready, and
how often its past predictions were right.

Run locally:   streamlit run app/streamlit_app.py
The app never runs the AI model. It reads app/outlook.json, made ahead of time.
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
from metavyn import planning  # noqa: E402
from metavyn.outlook import WINDOW_DAYS, actual_total, offered_dates, outlook_for  # noqa: E402

TITLE = (
    "Metavyn - Drift Aware and Adaptive Transformer Framework "
    "for Humanitarian Demand Forecasting"
)
INDICATOR_NAMES = {
    "dengue_confirmed_cases": "Dengue",
    "leptospirosis_confirmed_cases": "Rat fever (leptospirosis)",
}
SHORT_NAMES = {
    "dengue_confirmed_cases": "dengue",
    "leptospirosis_confirmed_cases": "rat fever",
}
BLUE, INK, MUTED = "#257de0", "#191919", "#8a8f98"
# One colour per level, the same on the map and on the badges.
LEVEL_COLOURS = ["#a9cbf0", "#e3e5e9", "#f5a94a", "#d64545"]
LEVEL_BADGES = ["blue", "gray", "orange", "red"]

st.set_page_config(page_title="Metavyn", page_icon="📈", layout="wide")


@st.cache_data
def load(name: str, changed: float) -> dict:
    """``changed`` is the file's timestamp, so a new file is never served stale."""
    return json.loads((HERE / name).read_text())


def read(name: str) -> dict:
    return load(name, (HERE / name).stat().st_mtime)


def day(d: date) -> str:
    return f"{d.day} {d:%b %Y}"


def month_name(label: str) -> str:
    return f"{date(int(label[:4]), int(label[5:7]), 1):%B %Y}"


def whole_name(place: str) -> str:
    return f"All of {place}" if place == o["whole"] else place


o = read("outlook.json")
places = [o["whole"], *o["districts"]]


# The full title is long, so let it shrink on a phone.
st.html("<style>h1 {font-size: clamp(1.3rem, 2.4vw, 1.9rem) !important}</style>")
st.caption("PROJECT")
st.title(TITLE)
st.markdown(
    "Where in Kerala will **dengue** and **rat fever** rise in the next 30 days, and what should "
    "hospitals get ready?"
)

today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
earliest, latest = offered_dates(o)
f1, f2, _ = st.columns([1, 1, 2])
start = f1.date_input(
    "30 days starting from", value=min(max(today, earliest), latest),
    min_value=earliest, max_value=latest, format="DD/MM/YYYY",
    help="Opens on today's date. Pick any other date to see the 30 days from there.",
)
illness = f2.selectbox("Illness", o["indicators"], format_func=INDICATOR_NAMES.get, key="illness")
sick = SHORT_NAMES[illness]
finish = start + timedelta(days=WINDOW_DAYS - 1)
ahead = {p: outlook_for(o, start, p, illness) for p in places}
newest = ahead[o["whole"]]["known_until"]

act_tab, plan_tab, past_tab, how_tab = st.tabs(
    ["Where to act", "Supplies planner", "Track record", "How it works"]
)

# ====================================================== where to act
with act_tab:
    table = pd.DataFrame([{"district": d, **ahead[d]} for d in o["districts"]])
    table["level"] = [planning.level(m, u) for m, u in zip(table["mid"], table["usual"])]
    table["Level"] = [planning.LEVELS[i] for i in table["level"]]
    table["extra"] = table["mid"] - table["usual"]
    table = table.sort_values("extra", ascending=False)
    watch = table[table["level"] >= 2].head(5)
    state = ahead[o["whole"]]

    if len(watch):
        names = watch["district"].tolist()[:3]
        joined = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
        st.subheader(f"Look at {joined} first")
    else:
        st.subheader("No district is expected to go above its usual level")
    st.markdown(
        f"**{day(start)} to {day(finish)}:** about **{state['mid']:,.0f}** confirmed {sick} patients "
        f"expected across {o['whole']} (likely {state['low']:,.0f} to {state['high']:,.0f}). "
        f"The usual for these dates is {state['usual']:,.0f}."
    )

    if "place" not in st.session_state:
        st.session_state.place = watch["district"].iloc[0] if len(watch) else o["whole"]

    st.session_state.setdefault("plan_place", st.session_state.place)

    def plan_same_place() -> None:
        st.session_state.plan_place = st.session_state.place

    def picked_on_map() -> None:
        points = st.session_state.map.selection.get("pick", [])
        if points:
            st.session_state.place = points[0]["district"]
            plan_same_place()

    left, right = st.columns([5, 4], gap="large")
    with left:
        st.markdown("#### Districts to watch")
        recent = (newest - timedelta(days=WINDOW_DAYS - 1), newest)
        for n, row in enumerate(watch.itertuples(), 1):
            lately = actual_total(o, recent[0], row.district, illness)
            with st.container(border=True):
                st.markdown(
                    f"**{n}. {row.district}** :{LEVEL_BADGES[row.level]}-badge[{row.Level}]  \n"
                    f"About **{row.mid:,.0f}** patients: {planning.reason(row.mid, row.usual)}."
                    + (f" It had {lately:,.0f} in the last 30 days counted." if lately is not None else "")
                )
        rest = len(table[table["level"] >= 2]) - len(watch)
        st.caption(
            ("Ranked by how many more patients than usual are expected. " if len(watch) else
             "A district appears here when it is expected to go well above its usual count. ")
            + (f"{rest} more {'district is' if rest == 1 else 'districts are'} also above usual: see the map."
               if rest > 0 else "")
        )
    with right:
        st.markdown("#### Kerala map")
        by_level = st.radio("Colour by", [True, False], horizontal=True, key="map_colour",
                            format_func={True: "Compared with usual", False: "Number of patients"}.get)
        facts = table.set_index("district")
        shapes = []
        for f in read("kerala_districts.geojson")["features"]:
            d = f["properties"]["district"]
            shapes.append({
                "type": "Feature", "geometry": f["geometry"], "district": d,
                "lon": f["properties"]["lon"], "lat": f["properties"]["lat"],
                "Level": facts.loc[d, "Level"], "mid": round(facts.loc[d, "mid"]),
                "usual": round(facts.loc[d, "usual"]),
            })
        pick = alt.selection_point(name="pick", fields=["district"], on="click")
        tip = [alt.Tooltip("district:N", title="District"), alt.Tooltip("Level:N"),
               alt.Tooltip("mid:Q", title="Predicted", format=","),
               alt.Tooltip("usual:Q", title="Usual", format=",")]
        land = alt.Chart(alt.Data(values=shapes)).mark_geoshape(stroke="white", strokeWidth=1.5).encode(
            color=(
                alt.Color("Level:N", title=None,
                          scale=alt.Scale(domain=list(planning.LEVELS), range=LEVEL_COLOURS),
                          legend=alt.Legend(orient="top", columns=2, symbolType="square"))
                if by_level else
                alt.Color("mid:Q", title="Predicted patients",
                          scale=alt.Scale(range=["#e6f0fb", "#1c5fb0"], domainMin=0),
                          legend=alt.Legend(orient="top", gradientLength=180))
            ),
            opacity=alt.condition(pick, alt.value(1), alt.value(0.55)),
            tooltip=tip,
        ).add_params(pick)
        words = alt.Chart(alt.Data(values=shapes)).encode(longitude="lon:Q", latitude="lat:Q")
        writing = []
        for edge in ({"stroke": "white", "strokeWidth": 3}, {}):  # a white edge, then the letters
            writing += [
                words.mark_text(fontSize=11, color=INK, dy=-7, **edge).encode(text="district:N"),
                words.mark_text(fontSize=13, fontWeight="bold", color=INK, dy=7, **edge).encode(
                    text=alt.Text("mid:Q", format=",")),
            ]
        st.altair_chart(
            alt.layer(land, *writing).project("mercator").properties(height=680),
            width="stretch", key="map", on_select=picked_on_map, selection_mode="pick",
        )
        st.caption("Numbers are predicted patients. Click a district to see it below.")

    # ---------- one place up close ----------
    st.divider()
    c1, c2 = st.columns([1, 3], vertical_alignment="bottom")
    place = c1.selectbox("Look closer at", places, key="place", format_func=whole_name,
                         on_change=plan_same_place)
    g = ahead[place]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Predicted {sick} patients", f"about {g['mid']:,.0f}")
    k2.metric("Likely range", f"{g['low']:,.0f} to {g['high']:,.0f}")
    k3.metric("Usual for these 30 days", f"{g['usual']:,.0f}",
              help="The middle value of the same dates over the last five years.")
    if g["happened"] is not None:
        k4.metric("What really happened", f"{g['happened']:,.0f}")
    else:
        k4.metric("Newest count used", day(g["known_until"]))

    # Count back in 30-day steps from the newest day known when predicting.
    steps = [newest + timedelta(days=1 - WINDOW_DAYS * n) for n in range(24, 0, -1)]
    seen = [{"from": s, "patients": actual_total(o, s, place, illness)} for s in steps]
    seen = [
        {"from": s["from"], "patients": s["patients"], "Bar": "Real count"}
        for s in seen if s["patients"] is not None
    ]
    coming = {"from": start, "patients": g["mid"], "low": g["low"], "high": g["high"], "Bar": "Prediction"}
    frame = pd.DataFrame([*seen, coming])
    frame["when"] = [f"{day(s)} to {day(s + timedelta(days=WINDOW_DAYS - 1))}" for s in frame["from"]]
    frame["from"] = pd.to_datetime(frame["from"])
    frame["until"] = frame["from"] + pd.Timedelta(days=WINDOW_DAYS - 4)
    frame["zero"] = 0
    frame["middle"] = frame["from"] + pd.Timedelta(days=WINDOW_DAYS // 2 - 2)
    base = alt.Chart(frame)
    bars = base.mark_rect(cornerRadius=2).encode(
        x=alt.X("from:T", title=None, axis=alt.Axis(format="%b %Y")), x2="until:T",
        y=alt.Y("patients:Q", title="Patients in 30 days"), y2="zero:Q",
        color=alt.Color("Bar:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Real count", "Prediction"], range=["#b9bec6", BLUE])),
        tooltip=[alt.Tooltip("when:N", title="30 days"), "Bar:N",
                 alt.Tooltip("patients:Q", format=",.0f", title="Patients")],
    )
    span = base.transform_filter("datum.Bar == 'Prediction'").mark_rule(color=INK, strokeWidth=2).encode(
        x="middle:T", y="low:Q", y2="high:Q")
    st.altair_chart(alt.layer(bars, span).properties(height=260), width="stretch")
    st.caption("Each bar is 30 days. The thin line on the blue bar is the likely range.")

    with st.expander("All districts as a table"):
        shown = table[["district", "Level", "mid", "low", "high", "usual"]].set_axis(
            ["District", "Level", "Predicted", "Low", "High", "Usual for these dates"], axis=1)
        whole_numbers = {c: int for c in shown.columns[2:]}
        st.dataframe(shown.round(0).astype(whole_numbers), hide_index=True, width="stretch")
    tested = min(o["tests"][illness]["by_days_ahead"], key=lambda t: abs(t["days_ahead"] - g["days_ahead"]))
    kind = "state" if place == o["whole"] else "district"
    st.info(
        f"**How far to trust this.** Predictions about this far ahead were off by about "
        f"**{tested[kind]:.0%}** of the patients who came ({tested['years']}), and the real number fell "
        f"inside the likely range {tested[kind + '_in_range']:.0%} of the time.", icon="🎯",
    )
    st.caption(
        f"The newest count used is from {day(newest)}. Only confirmed patients are counted, and the "
        "true number of sick people is higher. "
        "A student project, not medical advice."
    )

# ====================================================== supplies planner
with plan_tab:
    st.subheader("What should be ready?")
    p1, p2 = st.columns([1, 2])
    plan_for = p1.selectbox("Plan for", places, format_func=whole_name, key="plan_place")
    g = ahead[plan_for]
    case = p2.radio(
        "How careful?", ["high", "mid"], horizontal=True,
        format_func={"mid": f"Expected number ({g['mid']:,.0f} patients)",
                     "high": f"High end of the likely range ({g['high']:,.0f} patients)"}.get,
        help="Planning for the high end costs more but runs out less often.",
    )
    patients = g[case]
    base_case = planning.DEFAULTS[illness]
    is_dengue = illness == "dengue_confirmed_cases"
    numbers, guesses = st.columns([3, 2], gap="large")
    with guesses:
        st.markdown("#### Assumptions you can change")
        share = st.slider("Patients who need a hospital bed (%)", 5, 100, round(base_case.admitted * 100),
                          key=f"share_{illness}")
        stay = st.slider("Days each one stays", 1.0, 20.0, base_case.days_in_hospital, 0.1,
                         key=f"stay_{illness}")
        positive = st.slider("Tests that come back positive (%)", 5, 100,
                             round(base_case.tests_positive * 100), key=f"positive_{illness}",
                             help="If 1 in 3 tests is positive, finding 100 patients takes 300 tests.")
        drip = litres = None
        if is_dengue:
            drip = st.slider("Patients in a bed who need a drip (%)", 5, 100,
                             round(base_case.need_fluids * 100), key="drip") / 100
            litres = st.slider("Litres of drip fluid for each", 1.0, 10.0, base_case.litres_each, 0.1,
                               key="litres")
    chosen = planning.Assumptions(share / 100, stay, positive / 100, drip, litres)
    need = planning.supplies(patients, chosen)
    with numbers:
        st.markdown(f"#### {whole_name(plan_for)}, {day(start)} to {day(finish)}")
        st.caption("Type what you already have in the second column to see what is missing.")
        items = [("Beds in use on an average day", need["beds"]),
                 (f"{sick.capitalize()} test kits", need["tests"])]
        if need["fluids"] is not None:
            items.append(("Drip fluid (litres)", need["fluids"]))
        for i, (name, amount) in enumerate(items):
            a, b, c = st.columns([2, 1, 1], vertical_alignment="bottom")
            whole = int(-(-amount // 1))
            a.metric(name, f"{whole:,}")
            have = b.number_input("You have", 0, value=0, step=1, key=f"have_{illness}_{i}")
            short = max(whole - have, 0)
            c.metric("Still needed", f"{short:,}" if short else "Enough")
        st.caption(
            f"Based on about {need['admitted']:,.0f} patients needing a bed during the 30 days. "
            "Busy days need more beds than the average day. Patients who are never tested, and "
            "patients with other illnesses, are not included."
            + ("" if is_dengue else " We found no reliable published figure for drip fluid in rat "
               "fever, so it is left out.")
        )

    with st.expander("The same plan for every district"):
        every = []
        for d in o["districts"]:
            n = planning.supplies(ahead[d][case], chosen)
            every.append({"District": d, "Patients": round(ahead[d][case]), "Beds": n["beds"],
                          "Test kits": n["tests"],
                          **({"Drip fluid (litres)": n["fluids"]} if n["fluids"] is not None else {})})
        every = pd.DataFrame(every).sort_values("Patients", ascending=False)
        for col in every.columns[2:]:
            every[col] = (-(-every[col] // 1)).astype(int)
        st.dataframe(every, hide_index=True, width="stretch")
    st.markdown("**Where the starting numbers come from**")
    if is_dengue:
        st.markdown(
            """
- **33% need a bed:** an [expert estimate for India](https://pmc.ncbi.nlm.nih.gov/articles/PMC4257651),
  with a wide range (13% to 53%). A [small Kasaragod study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11368279)
  found 15% (20 of 136 patients).
- **5.7 days in hospital:** the average in [the same India study](https://pmc.ncbi.nlm.nih.gov/articles/PMC4257651).
- **38% of tests positive:** 9,379 of 24,474 samples in [Kolkata and nearby districts](https://pmc.ncbi.nlm.nih.gov/articles/PMC10231729).
- **28% need a drip:** 87 of 316 admitted patients in [Mysuru](https://pmc.ncbi.nlm.nih.gov/articles/PMC11339719).
- **5.3 litres each:** the average over two days for adults with severe dengue in
  [Colombo](https://pmc.ncbi.nlm.nih.gov/articles/PMC7981820). Children need less.
"""
        )
    else:
        st.markdown(
            """
- **100% need a bed:** our own cautious guess. We found no published figure.
- **9.4 days in hospital:** the average of 138 patients in
  [coastal Karnataka](https://jzd.tabrizu.ac.ir/article_20572.html).
- **28% of tests positive:** 110 of 389 patients in [Alappuzha](https://www.rcpe.ac.uk/node/7380).
"""
        )
    st.caption("These come from other places and years, so move the sliders to match your own hospitals. "
               "This is a planning aid, not medical advice.")

# ====================================================== track record
with past_tab:
    st.subheader("What it predicted, what happened, what it flagged")
    st.markdown(
        "Pick a month, or press Play to watch the record build up. The chart, the scoreboard and "
        "the diary all follow the same month and place."
    )
    diary = {row["month"]: row for row in o["diary"] if row["indicator"] == illness}
    # One prediction a month whose 30 days are over, for every place.
    past = [
        {**r, "month": r["start"][:7], "start": date.fromisoformat(r["start"])}
        for r in o["track"] if r["indicator"] == illness and r["actual"] is not None
    ]
    months = sorted({r["month"] for r in past})
    if "next_month" in st.session_state:  # set by playback at the end of the page
        st.session_state.until = st.session_state.pop("next_month")
    if st.session_state.get("until") not in months:
        st.session_state.until = months[-1]
    st.session_state.setdefault("playing", False)

    def press_play() -> None:
        st.session_state.playing = not st.session_state.playing
        if st.session_state.playing and st.session_state.until == months[-1]:
            st.session_state.until = months[0]

    def restart() -> None:
        st.session_state.update(playing=False, until=months[0])

    c1, c2, c3, c4 = st.columns([1, 1, 2, 4], vertical_alignment="bottom")
    c1.button("⏸ Pause" if st.session_state.playing else "▶ Play", width="stretch", on_click=press_play)
    c2.button("⏮ Restart", width="stretch", on_click=restart)
    spot = c3.selectbox("Place", places, format_func=whole_name, key="past_place")
    until = c4.select_slider("Month", months, key="until", format_func=month_name)

    mine = {r["month"]: r for r in past if r["place"] == spot and r["month"] <= until}
    now, note = mine[until], diary.get(until)

    def rang(row: dict | None) -> bool:
        return bool(row and row["tier"] == "watch")

    def who(row: dict) -> str:
        return ", ".join(row["districts_moved"]) or f"{o['whole']} as a whole"

    with st.container(border=True):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"Predicted for 30 days from {day(now['start'])}", f"{now['mid']:,.0f} patients")
        m2.metric("Really came", f"{now['actual']:,.0f}",
                  delta=f"{now['actual'] - now['mid']:+,.0f} against the prediction", delta_color="off")
        m3.metric("Inside the likely range?", "Yes" if now["low"] <= now["actual"] <= now["high"] else "No")
        m4.metric("Alarm that month", "🔔 Rang" if rang(note) else "Quiet")
        if note:
            advice = "**A person should look.** " if rang(note) else "**Nothing to act on.** "
            st.markdown(f"{advice}In those 30 days, {note['why']}.")

    st.markdown(f"#### 1. Predictions against real counts: {spot}")
    lines = pd.DataFrame(list(mine.values()))
    lines["start"] = pd.to_datetime(lines["start"])
    long = lines.melt(["start"], ["actual", "mid"], "Line", "patients")
    long["Line"] = long["Line"].map({"actual": "Really came", "mid": "Predicted"})
    span_x = alt.Scale(domain=[pd.Timestamp(f"{months[0]}-01"), pd.Timestamp(f"{months[-1]}-28")])
    x = alt.X("start:T", title=None, scale=span_x, axis=alt.Axis(labelFlush=True, labelOverlap=True))
    band = alt.Chart(lines).mark_area(color=BLUE, opacity=0.15).encode(x=x, y="low:Q", y2="high:Q")
    both = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=x, y=alt.Y("patients:Q", title="Patients in 30 days"),
        color=alt.Color("Line:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Really came", "Predicted"], range=[INK, BLUE])),
        tooltip=[alt.Tooltip("start:T", format="%d %b %Y", title="30 days from"), "Line:N",
                 alt.Tooltip("patients:Q", format=",.0f", title="Patients")],
    )
    layers = [band, both]
    bells = [
        {"start": pd.Timestamp(mine[m]["start"]), "who": who(diary[m]), "bell": "🔔"}
        for m in mine
        if rang(diary.get(m)) and spot in (o["whole"], *diary[m]["districts_moved"])
    ]
    if bells:
        layers.append(alt.Chart(pd.DataFrame(bells)).mark_text(size=16, baseline="top").encode(
            x=x, y=alt.value(2), text="bell:N",
            tooltip=[alt.Tooltip("start:T", format="%b %Y", title="Alarm rang"),
                     alt.Tooltip("who:N", title="Districts")]))
    st.altair_chart(alt.layer(*layers).properties(height=300), width="stretch")
    st.caption("Shaded band: the likely range. Bell: a month when the alarm rang.")

    st.markdown("#### 2. Scoreboard so far")
    score = planning.scoreboard(list(mine.values()))
    if score:
        rivals = {"mid": "Metavyn", "copy_last": "Copying the last 30 days", "usual": "Usual for the dates"}
        best = min(rivals, key=score.get)
        s = st.columns(4)
        for box, (k, name) in zip(s, rivals.items()):
            box.metric(f"{name}{' 🏆' if k == best else ''}", f"{score[k]:.0%} off")
        s[3].metric("Real count inside the range", f"{score['held']:.0%} of the time",
                    help="It aims for 80%.")
        st.caption(
            f"Average miss as a share of the patients who came, over {score['guesses']} monthly predictions "
            f"up to {month_name(until)}. Lower is better. Each one used only counts known on its day."
        )
    else:
        st.caption("Too few patients here so far to keep score.")

    exam = o["tests"][illness]["exam"]["district"]
    st.info(
        f"**The fairest test is 2026.** We fixed the method before testing it on 2026. In each district "
        f"it was off by {exam['ours']:.0%} of the patients, against {exam['copy_last_30_days']:.0%} for "
        f"copying the last 30 days and {exam['usual']:.0%} for the usual count. The years 2023 to 2025 "
        "were used to choose the method, so those scores are less strict. 2026 was probably also an "
        "easier year to predict.", icon="🎓",
    )

    st.markdown("#### 3. Decision diary so far")
    book = []
    for m in reversed(mine):
        r, n = mine[m], diary.get(m)
        book.append({
            "Month": month_name(m), "Predicted": round(r["mid"]), "Really came": round(r["actual"]),
            "Off by": round(r["mid"] - r["actual"]),
            "Alarm": f"🔔 {who(n)}" if rang(n) else "Quiet",
            "Why": n["why"][:1].upper() + n["why"][1:] if n else "",
        })
    st.dataframe(pd.DataFrame(book), hide_index=True, width="stretch", height=320)
    st.caption(
        "Counts are for the place chosen above. The alarm watches all 14 districts, and checks each "
        "month once its 30 days are over. When it rings, a person should look at why. Metavyn does "
        "not change itself: we tested that, and it made the next predictions slightly worse."
    )

# ====================================================== how it works
with how_tab:
    st.markdown(
        """
Think of a **weather office for hospitals**.

1. **Read.** Kerala's health department publishes new confirmed patients for each district every
   day. Metavyn starts from the newest of those reports.
2. **Guess four ways.** Two guesses come from **Moirai**, a ready-trained transformer (an AI model
   that reads sequences). One follows the last few weeks and the season. One has learned from
   Kerala's own past. The answer is their average, because their mistakes partly cancel out.
3. **Keep learning.** The guesses are remade from the newest counts, the one that learns from Kerala's
   past is taught again every month, and the likely range is set from Metavyn's own past misses.
   This is the *adaptive* part.
4. **Notice.** Each month the finished predictions are checked against the real counts. If many
   districts, or Kerala as a whole, land outside the likely range, the alarm rings. This is the
   *drift aware* part.
5. **Write it down.** Every month goes in the diary, even when nothing was wrong.

We also built a way for Moirai to repair itself after a bad miss. It did not make the predictions
better, so the website doesn't use it.
"""
    )
    st.subheader("What it uses, and what it doesn't")
    st.markdown(
        f"""
Only past counts of confirmed patients. Rainfall, disaster alerts and flood maps are not part of
this project.

**Data:** {o['source']}. Newest count: {day(newest)}.

**Map:** district borders by [DataMeet](https://github.com/datameet/maps) (CC BY 2.5 India).
"""
    )

st.divider()
st.caption(
    "Metavyn capstone, CMR University. Code: github.com/Shravanti-24/metavyn. "
    "A student project, not medical advice."
)

# ---------- playback ----------
if st.session_state.playing:
    step = months.index(until) + 1
    if step < len(months):
        time.sleep(0.8)
        st.session_state.next_month = months[step]
    else:
        st.session_state.playing = False
    st.rerun()
