# The next-30-days prediction, explained simply

## What changed
The old engine read **whole months**. On 20 July it still thought in terms of "June". The new
one reads Kerala's **daily reports**, so it starts from what happened yesterday. It also knows
which way dengue usually moves at each time of year.

Example, on 2 January 2027: about **1,530** confirmed dengue patients across Kerala in the next
30 days, likely between 1,170 and 2,280. The usual number for those dates is about 410.

## How it works
Think of asking four people and averaging their answers.

1. **The season watcher** takes the last two to four weeks and moves them up or down the way
   this time of year usually goes.
2. **The local student** learned from Kerala's own past weeks: when counts looked like this,
   what came next?
3. **Moirai, reading weeks.** Moirai is our ready-trained transformer (an AI that reads
   sequences). It looks at the last 128 weeks.
4. **Moirai, reading months.** The same model looks at up to five years of 30-day blocks.

Moirai used to be confused by the yearly rise and fall. Now we take half of the usual season out before
it looks, and put it back after. It's like removing background noise before listening.

For dates further away, a fifth voice joins: **the usual count** for those dates in the last
five years. It has no say for tomorrow and 30% of the say from three months out.

**The likely range** comes from the engine's own past misses. It is set to hold the real number
8 times out of 10.

## Where it is "drift aware" and "adaptive"
- **Aware:** every finished prediction is compared with what really came. If 4 or more of
  the 14 districts land outside their range the same way, or Kerala as a whole does, the diary
  says "watch". That means a person should look. The engine changes nothing.
- **Adaptive:** the local student is re-trained every month, and the range is re-measured for
  every prediction.
- **What we tried and dropped:** nudging the next guess after a miss. On 2022 to 2025
  it didn't help overall, so it isn't used.

## How good is it?
Average miss on the next 30 days of dengue, as a share of the patients who came. Lower is better.

| | 2023 to 2025 | 2026 (the exam) |
|---|---|---|
| **Metavyn, each district** | 36% | 23% |
| Expect the last 30 days again, each district | 46% | 33% |
| **Metavyn, all of Kerala** | 23% | 16% |
| Expect the last 30 days again, all of Kerala | 35% | 29% |

**Why 2026 is the exam.** We chose the method using 2022 to 2025, then fixed it, and only then
tested it on 2026. It's like a student who practises on old papers and then sits a new one.
We had seen Kerala's monthly totals for 2026 before that, but no prediction had been
checked against them, except a small test of the old engine on September.

Rat fever in each district: 36% against 43% in 2023 to 2025, and 33% against 39% in 2026.

**Further ahead is harder.** If the 30 days open a month after the newest count, the dengue miss
per district is about 45%. Three months after, about 58% (2023 to 2026).

## Be honest about the weak parts
- **Sudden take-offs still surprise it.** In June 2023 it expected about 820 patients and 1,940
  came. In July 2024 it expected about 2,610 and 3,720 came, which was inside its range.
  In December 2026 it expected about 1,470 and about 2,100 came.
- **The range isn't exact.** For all of Kerala it held 67% of the time in 2023 to 2025, and
  97% in 2026. It should be 80%.
- **2026 was probably an easier test.** In that year the predictions and the truth come from the
  same daily reports. In earlier years the truth comes from the state's monthly dashboard.
- **The two sources disagree for Malappuram in April to July 2025:** the dashboard shows up to
  seven times more dengue than the daily reports. We don't know why. Most other districts match closely.
- **The website doesn't fetch new counts by itself.** The newest is 31 December 2026, and each
  week without new numbers makes the guess weaker.
- Only confirmed patients are counted. It's a student project, not medical advice.

## Questions the panel may ask
- **"Does the transformer matter?"** On its own, Moirai (reading weeks) is about as good as the
  best single voice. All four together are usually a little better than any one of them.
- **"Is it live?"** The date is live. The counts are only as new as the last update.
- **"Why not a number for each day?"** Daily counts jump with reporting. Sundays look quiet
  because offices are closed. A 30-day total is steadier and more useful for planning.

## Where the numbers come from
Daily: reports by the Kerala Directorate of Health Services, 2022 to 2026, about 1,400 days
for 2022 to 2025. Around 80 from 2023 were scanned pictures, read by a text-recognition program and
kept only if the districts added up to the printed total. Monthly, 2016 to 2025: Kerala Health
Department's disease dashboard. No reuse licence is stated for either.

## How to add new counts
```bash
python experiments/read_daily_reports.py --pdfs reports/ --out month.csv --daily-out daily.csv
pip install -e ".[moirai]"
python experiments/build_recap.py outlook --monthly 2016_2025.csv 2026.csv --daily 2022_2025.csv 2026_daily.csv
```
Then commit `app/outlook.json` and push. It takes about two minutes on a laptop-sized computer.
