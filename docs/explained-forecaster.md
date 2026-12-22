# The self-repairing forecaster, explained simply

## What we built

The main machine from the project plan now exists and runs:

1. **A forecaster** that guesses next month's demand for every district.
2. **A sensor** that scores each district every month, from 0 (ordinary) to 1
   (very unusual). See [explained-district-scores.md](explained-district-scores.md).
3. **A rulebook** that turns the score into a small, medium or deep repair.
4. **A logbook** that writes down every decision, including "did nothing".

It doesn't know what a flood is, or which health service it is looking at. Give
it any table of monthly counts by district and it works the same way. It never
uses "number of people affected".

## The forecaster: an experienced doctor joining a new hospital

We don't train a forecaster from zero. We use **Moirai**, a free one from
Salesforce that has already studied a huge number of number-histories (sales,
traffic, weather and so on).

Think of an experienced doctor joining a new hospital. They don't go back to
medical college. They read the patient's file and use what they already know.
Moirai reads a district's past months and guesses the next one. It gives a
range too ("probably between 900 and 1,100"), which helps when ordering stock.

## The three repairs: fixing a car

Moirai itself is kept locked. A repair only touches a small part on top.

| Score | Repair | Like |
| --- | --- | --- |
| below 0.88 | None | The car is fine, leave it |
| 0.88 to 0.93 | **Small:** adjust only the last step, where the guess is written out | Adjusting the mirrors |
| 0.93 to 0.97 | **Medium:** train small add-ons clipped onto the locked model | Fitting snow chains, without touching the engine |
| above 0.97 | **Deep:** train the add-ons while also revising old normal months | Learning to drive in snow while still practising on dry roads, so you don't forget how |

Only the districts that look unusual get the repaired version. The rest keep the
original, so trouble in Chennai doesn't change Coimbatore's forecast.

## A fault we found and fixed in the sensor

In the first test, a 60% collapse in demand scored 0.965 and an ordinary odd
month scored 0.957. It was like a thermometer that stops at 38°C: mild fever and
serious fever look the same, so the deep repair could never be chosen. The score
now keeps track of how far past normal a month is.

## What the tests show

**Test 1: real Tamil Nadu records** (pregnancy care, November 2015 to March
2017). Lower is better; 1.0 means "no better than copying last year's number".

| Method | Error |
| --- | --- |
| **Moirai** | **0.57** |
| Our earlier simple model | 0.71 |
| Weighted average of recent months (like a spreadsheet) | 0.76 |
| Copy last year's number | 1.15 |

The plan's biggest worry was that Moirai needs long histories and ours are
short. That worry is settled for this data: it wins without any training.

**Test 2: a pretend shock planted in the real records.** We made demand collapse
and then jump in four districts, and repeated this with five different sets of
four. **This is a stress test, like a fire drill. It is not a real disaster.**

- The rulebook did what the plan describes every time: deep repair in the shock
  month, then mostly lighter ones. It always found struck districts and never
  repaired one that was fine.
- With no shock planted, it raised no false alarms.
- When demand rose 60% and stayed there, it reacted in all five tries.

## The honest part

**The repairs themselves don't pay off yet.** In the three months after the
collapse, error in the struck districts fell by about 9%, but it was 42% higher in
the three months after that, once things had settled. Overall, leaving Moirai
alone was slightly better.

Why so little? Moirai already looks at the most recent months each time it
guesses, so it partly corrects itself for free. Like the experienced doctor, it
notices the new situation without going on a course.

So today it is fair to say: *"Our forecaster clearly beats the simple methods,
and our system scores each month, picks a repair and logs why."* It is
**not** fair to say: *"Our repairs make forecasts much better after a disaster."*

**Update: we then tested on fresh records from another state, and the repairs
showed no clear benefit there.** Full story: [explained-repair-test.md](explained-repair-test.md). The same test
showed the sensor giving false alarms after a short history, which we then
reduced: [explained-false-alarms.md](explained-false-alarms.md).

## The logbook

Every month gets one row: the month, the score and its parts, the repair chosen,
the districts, how many settings changed, and the model's version before and
after. It is one small file (`results/decisions-*.sqlite`) that free tools such
as DB Browser for SQLite can open.

## How to run it

Needs Python 3.11 or 3.12. No special computer and no payment.

```bash
pip install -e ".[moirai]"
python experiments/run_moirai.py --csv tn_hmis_district_monthly_2008-04_2017-03.csv
```

The full comparison takes about 35 minutes on an ordinary 4-core computer. The
website does not run any of this. It only plays back saved results, so it stays
free.
