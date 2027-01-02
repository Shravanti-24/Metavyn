# The Metavyn recap website, explained simply

## What changed

We added a website that **replays history one month at a time**, like scrubbing
through a cricket match highlight reel. You press Play, and each month you see:

- what Metavyn **guessed** for that month, and what **actually happened**;
- how **unusual** the month looked to Metavyn, from 0 (a normal month) to 1
  (something is badly wrong);
- what Metavyn **decided to do** about it (nothing, a small nudge, a targeted
  fix, a bigger repair, or a full rebuild);
- a **decision diary**: one line per month recording what it saw and what it did,
  so a teacher or examiner can check every choice.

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
everything it did into small files (`app/recaps/`), and the website only
plays that file back. That is why it can live on a **free** host and still load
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
hidden. It comes back by itself if another replay is ever added.

## How to update it

```bash
pip install -e ".[moirai]"
python experiments/build_recap.py kerala --csv kerala_dengue_leptospirosis_district_monthly_2016-01_2025-12.csv
streamlit run app/streamlit_app.py    # look at it on your own computer
git add app/recaps && git commit -m "Refresh recap" && git push
```

The live site picks up the new file automatically within a minute or two of the push.
