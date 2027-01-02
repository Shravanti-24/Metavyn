# The Metavyn recap website, explained simply

## What is on it

1. **Next 30 days.** Opens on today's date and predicts patients for the 30 days after
   it. [Explained here](explained-30-day-prediction.md).
2. **Past outbreaks, replayed.** Replays history one month at a time, like a cricket
   highlights reel. Each month you see what Metavyn **guessed**, what **happened**,
   whether its **alarm rang**, which **repair** it chose, and a **decision diary**.
3. **How it works**, with an honest comparison against simple methods.

**Changed on 2 Jan 2027:** the page now carries the full project title, the "How unusual
each month looked" chart is gone, and the help text no longer mentions a "full rebuild",
which Metavyn never does. The score behind that chart is still in the diary,
because it explains why the alarm rang.

**Not in the project, by decision:** rainfall, disaster alerts and flood maps.

## The two forecasters on screen

- **Blue line: Metavyn.** It notices when its guesses go wrong and repairs itself.
- **Orange dashed line: the never-repaired model.** The same forecaster, left
  exactly as it was trained. It is the "control group", like the student who
  doesn't revise, so we can tell whether revising actually helped.

In the real-records replay both use **Moirai**, the ready-trained forecaster
from the project plan ([explained here](explained-forecaster.md)).

Until Metavyn makes its first repair the two are identical, so the orange line
sits hidden under the blue one.

## Why the website doesn't do any thinking itself

Imagine a recorded cooking show versus a live one. A live show needs a kitchen,
gas and ingredients every time someone tunes in. A recording just plays.

The website is the recording. We run Metavyn once on our own computer, save
everything it did into small files (`app/outlook.json` and `app/recaps/`), and the
website only reads those files. That is why it can live on a **free** host and still load
quickly: it never needs a big computer.

## Where it lives, and what it costs

It runs on **Streamlit Community Cloud**, which hosts small websites for free as
long as the code is in a public GitHub repository (ours is). Cost: ₹0. If nobody
visits for a while it goes to sleep, and the first visitor after that waits about
a minute while it wakes up. **Open the link a few minutes before any
presentation.**

## What the website replays

**Kerala dengue: the only replay on the site.** Real confirmed dengue and rat
fever cases in Kerala's 14 districts, replayed from January 2023 to December
2025. See [the Kerala guide](explained-kerala-dengue.md).

**Earlier replays have been taken off.** They were stepping stones, like the
rough drafts of an essay: useful while writing, but the reader only gets the
final version.

- The **practice run** (made-up numbers with a pretend flood) came off on
  29 Dec 2026.
- The **Tamil Nadu pregnancy-care replay** came off on 2 Jan 2027. It used real
  government numbers, but the December 2015 floods barely showed in them, so it
  didn't fit the disease-outbreak story the project now tells.

Neither has been deleted from the project. The Tamil Nadu data and the
made-up data are still used by the tests and experiments behind the scenes, the
way a school still uses practice papers even though they never go on the report
card. Because only one replay is left, the switch at the top of the page is
gone.

## How to update it

```bash
pip install -e ".[moirai]"
python experiments/build_recap.py kerala --csv kerala_dengue_leptospirosis_district_monthly_2016-01_2025-12.csv
streamlit run app/streamlit_app.py    # look at it on your own computer
git add app && git commit -m "Refresh recap" && git push
```

The live site picks up the new file automatically within a minute or two of the push.
