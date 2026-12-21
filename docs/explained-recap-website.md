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

Until Metavyn makes its first repair the two are identical, so the orange line
sits hidden under the blue one.

## Why the website doesn't do any thinking itself

Imagine a recorded cooking show versus a live one. A live show needs a kitchen,
gas and ingredients every time someone tunes in. A recording just plays.

The website is the recording. We run Metavyn once on our own computer, save
everything it did into one small file (`app/recap.json`), and the website only
plays that file back. That is why it can live on a **free** host and still load
quickly: it never needs a big computer.

## Where it lives, and what it costs

It runs on **Streamlit Community Cloud**, which hosts small websites for free as
long as the code is in a public GitHub repository (ours is). Cost: ₹0. If nobody
visits for a while it goes to sleep, and the first visitor after that waits about
a minute while it wakes up. **Open the link a few minutes before any
presentation.**

## The data is made up, for now

Right now the numbers are **practice data**: made up by the computer, with a pretend
flood placed in December 2015. They let us build and test the website before
the real records arrive. The website shows a yellow warning about this on every
screen.

When the real Tamil Nadu HMIS records are downloaded, we load them, rebuild
`recap.json`, and the website shows the real December 2015 floods instead. The
website itself doesn't change.

## What the practice run shows (be honest about this)

On the practice data, Metavyn's repairs **don't make the forecasts more
accurate** than never repairing. The two are within a hair of each other. The
README explains why: the forecaster already "remembers last month", so it adapts
on its own. Metavyn's real advantage so far is **cost**: it changes far fewer of
the model's settings than retraining on a fixed schedule, for the same accuracy.
That's the claim to make in reviews.

## How to update it

```bash
pip install -e .
python experiments/build_recap.py     # rewrites app/recap.json
streamlit run app/streamlit_app.py    # look at it on your own computer
git add app/recap.json && git commit -m "Refresh recap" && git push
```

The live site picks up the new file automatically within a minute or two of the push.
