# The Brazil dengue replay, explained simply

## What changed

The recap website can now replay a third story: **Brazil's record dengue
epidemic of 2024**. Dengue is a fever spread by mosquitoes. In 2024 Brazil had
about four times more cases than in any earlier year.

The numbers are real and free: Brazil's health ministry publishes every dengue
record (OpenDATASUS). For each of Brazil's 27 states and each month from 2014 to
2024, the page shows **dengue cases** and **dengue hospital admissions**. In
Brazil a "state" plays the role a "district" does in Tamil Nadu, so the page says
"State" for this replay.

## What you will see

The replay starts in **January 2023** and plays month by month to the end of
2024. Metavyn has learned from 2014 to 2022 what a normal dengue season looks
like, the way a shopkeeper learns how busy the festival weeks usually are.

- Through 2023, nothing looks unusual enough to act on.
- In **January 2024** the "how unusual" score jumps, and Metavyn makes **one
  targeted repair**, aimed at 11 states. 9 of those 11 really were among the
  worst-hit states. Like a smoke alarm going off in the right rooms, with two
  false rings and two rooms missed.
- A red note on January 2024 names the 11 states that had their worst month on
  record. The other 16 had an ordinary year, which makes them the comparison
  group.

## Be honest about the weak part

Noticing the epidemic works well. **The repair is still weak**: across the
replay Metavyn's average miss is 1.146 against 1.169 for the never-repaired
model, only about 2% better, and both badly underestimate the peak. Imagine a
weather forecaster who notices that a storm is coming but still predicts
drizzle. Improving the repair is the team's next job.

## Not live yet

This replay is ready on its own branch (`dengue-replay`). The live site will
offer it only after the team agrees to use dengue. To make it live, merge that
branch into `recap-web-app`, and the site updates itself within a minute or two.

## How to rebuild it

```bash
python experiments/build_recap.py dengue --csv brazil_dengue_state_monthly_2014-01_2024-12.csv
```
