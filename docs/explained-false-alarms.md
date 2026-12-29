# Fixing the sensor's false alarms, explained simply

## The problem

Metavyn scores each month from 0 (ordinary) to 1 (very unusual). To do that it
first watches some calm months to learn what "normal" looks like.

With only 12 calm months it became jumpy. Picture someone who moves to a new city
and sees six mild days in a row. On the seventh day there is a breeze, and they
think it is a storm. They have simply not seen enough weather yet.

## The fix: three small rules

1. **Don't assume calm months are all alike.** Even if the few we saw were nearly
   identical, allow for a sensible amount of ordinary wobble.
2. **Be less sure when you have seen less.** The same odd month now scores lower
   after 6 calm months than after 60.
3. **Don't listen to a witness who has seen too little.** One part of the score
   watches changes in the incoming numbers. It now counts only after it has seen
   at least 12 calm readings.

## How we checked it

We adjusted the rules on data we had already used, wrote down the pass marks, and
then checked once on data the rules had never seen.

- **Adjusted on:** Tamil Nadu 2013 to 2017, Jammu & Kashmir, and two made-up sets.
- **Checked on:** eight new made-up sets, and Brazil's dengue counts. Brazil is
  only a test for the sensor. It is not the project's demo.

| Checked on data it had never seen | Before | After | Pass mark |
| --- | --- | --- | --- |
| False alarms in ordinary months | 33% | **8%** | 12% or less: **passed** |
| False alarms with only 12 to 17 calm months | 62% | **14%** | 12% or less: **just missed** |
| False "very serious" alarms | 13% | **2%** | 3% or less: **passed** |
| Spots Brazil's record 2024 dengue wave | 0.97 | **0.98** | 0.97 or more: **passed** |
| Catches a 60% collapse in 2 of 16 made-up districts | 62% | **18%** | 70% or more: **failed** |

## Why the last row failed

A smoke alarm that goes off less often can also miss more small fires.

The made-up numbers are very jumpy: a district's count can swing by half in a
normal month. A collapse in two districts gets lost in that noise. The old sensor
"caught" more of them, but it was going off a third of the time anyway, so much
of that was luck.

Real health records are steadier. There (on the data we adjusted with, so treat
it as encouraging, not proof) the sensor caught every 60% collapse in both states.
In Tamil Nadu it caught a milder 30% fall 45% of the time, up from 9%, with no
false alarms.

## The real Kashmir flood

Jammu & Kashmir was already used, so this is not a fresh test. The flood month of
September 2014 still scores far above the months around it, but it now lands at
0.879, **just under the alarm line of 0.88**. Before the fix it scored 0.92 and
raised an alarm. So the calmer sensor narrowly misses this real flood. We did not
move the line to make it count, because that would be marking our own exam.

Only one of 22 districts was hit hard, and one score for the whole state waters
that down.

## What we can fairly say

- False alarms are down about fourfold on data the sensor had never seen.
- It reliably catches big shocks in steady records, and can miss local ones in
  very jumpy records.
- The next improvement, **a separate score for each district**, is now built. See
  [explained-district-scores.md](explained-district-scores.md).

## What changes on the website

The scores in both replays are recalculated. The real-records replay still shows
no repairs, because nothing unusual happened in those numbers.
