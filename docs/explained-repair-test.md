# Can the repairs help more? A fair test, explained simply

## Short answer

**Not yet.** We tried three ways to make the repairs stronger. They looked a
little better on data we had already used, but gave no clear benefit on fresh
data. The same test also showed a weakness in the severity score.

## What we tried

- **Bigger repairs:** let the add-ons change more.
- **A safety check:** in each district, keep comparing the repaired forecaster
  with the original and listen more to whichever has been right lately. Like
  two advisers: you trust the one with the better recent record.
- **Practice drills:** while repairing, also rehearse made-up shocks, the way a
  school runs fire drills before there is a fire.

## How we kept it fair

It is easy to fool yourself by adjusting until the answer looks good. That is
like practising on the exact exam paper. So we picked the settings on Tamil Nadu
data, wrote down the pass marks, saved them, and only then ran the exam once on
Jammu & Kashmir records. **Those records were used only to test the engine. They
are not the project's demo.**

## Results

| | Tamil Nadu (practice) | Jammu & Kashmir (exam) |
| --- | --- | --- |
| Error after a pretend shock, first repairs | 1.6% lower | 0.3% lower |
| Error after a pretend shock, new repairs | 3.4% lower | 0.6% lower |
| Rebuilding the whole model | 1.7% lower | 0.8% higher |

The new repairs' exam result could be anywhere from about 3% better to 2%
worse, so it counts as no clear effect. Our pass mark was 5% better.

**The score, on the real September 2014 flood** (with the score as it was then).
It gave no alarm in the three
months before, then 0.92 in the flood month. That is an alarm, but we had asked
for 0.97, so it chose the small repair, not the deep one. The repair did not
improve the forecasts. Over the 34 months tested it raised two other alarms
(April and July 2016).

**The score, on pretend shocks.** It failed. It stayed near 1 even when we had
planted nothing. It had only 12 calm months to learn "normal" from, and half of
those were too early to use for one part of the score. Like someone who has only
seen six mild days, it thought any breeze was a storm. With 19 calm months, as in
the real-flood test, this did not happen.

Because of those false alarms, repairs ran almost every month in the pretend
shocks. So that part of the exam is not a clean test of repairing at the right
moment. It is still no evidence that the repairs help.

## Why repairs struggle

One month after a shock, there is only one month of the new situation to learn
from. Meanwhile Moirai reads that month too, and adjusts by itself for free.
There is little left for a repair to add.

## What we can fairly say

- Moirai forecasts Tamil Nadu's records clearly better than simple methods.
- The system watches itself, scores each month, picks a repair and logs it all.
- **We have not shown that the repairs improve forecasts.** The gains we saw
  in Tamil Nadu were for one shape of pretend shock, on data we had already used.
- The score's false alarms after a short history were reduced afterwards. See
  [explained-false-alarms.md](explained-false-alarms.md).
