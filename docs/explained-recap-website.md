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

In the real-records replay both now use **Moirai**, the ready-trained forecaster
from the project plan ([explained here](explained-forecaster.md)). The practice
run still uses the older, simpler forecaster.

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

## Two replays: real records and a practice run

At the top of the page you can switch between two replays.

**Real Tamil Nadu records** (shown first). These are real government numbers
(HMIS, from data.gov.in): for each of the 32 districts, every month from April
2013 to March 2017, how many people used 8 pregnancy-care services, such as
"pregnant women registered" and "given 100 iron tablets". The replay starts in
November 2015, because Metavyn first needs about two and a half years of
history to learn what a normal month looks like, the way a new teacher needs a
few terms before they can tell when a class is acting strangely.

The honest catch is that **the December 2015 floods barely show in these
services.** A pregnancy doesn't pause for a flood, so registrations in Chennai
moved only a few percent, the same as in dry districts. Metavyn correctly sees
nothing unusual and changes nothing. The page says so in a blue note, and in a
red note on the flood month. Two services with missing months
(new hypertension cases and eclampsia) are left out rather than guessed.

**Practice run.** Made-up numbers with a pretend flood placed in December 2015.
This one shows what Metavyn *does* when something big happens: it raises the
"how unusual" score and chooses targeted repairs. A yellow banner says the
numbers are not real.

When fever, diarrhoea or outpatient numbers arrive (services more likely to
jump in a flood), they go into the real replay the same way.

## What the practice run shows (be honest about this)

On the practice data, Metavyn's repairs **don't make the forecasts more
accurate** than never repairing. The two are within a hair of each other. The
README explains why: the forecaster already "remembers last month", so it adapts
on its own. Metavyn's real advantage so far is **cost**: it changes far fewer of
the model's settings than retraining on a fixed schedule, for the same accuracy.
That's the claim to make in reviews.

## How to update it

```bash
pip install -e ".[moirai]"
python experiments/build_recap.py practice
python experiments/build_recap.py hmis --model moirai --csv tn_hmis_district_monthly_2008-04_2017-03.csv
streamlit run app/streamlit_app.py    # look at it on your own computer
git add app/recaps && git commit -m "Refresh recap" && git push
```

The live site picks up the new file automatically within a minute or two of the push.
