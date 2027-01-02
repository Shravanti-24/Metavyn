# A separate score for each district, explained simply

## What changed

Before, Metavyn had **one smoke alarm in the hallway** of a 32-flat building. A
fire in one flat might never set it off. Now there is **an alarm in every flat**.
Each district gets its own score from 0 (ordinary) to 1 (very unusual), and only
districts whose alarm rings get repaired.

## Won't 32 alarms mean 32 times the false alarms?

They would, if each one rang whenever its own flat was a bit smoky. So we set the
bar differently. In every ordinary month, *some* district looks the worst, just
by chance. A district's alarm rings only if it looks worse than that usual
"worst one". That keeps false alarms about the same however many districts there
are.

## Side by side

We adjusted the new score on Tamil Nadu, Jammu & Kashmir and two made-up sets.
Then we wrote down the pass marks and checked both versions once on **new made-up
data with 24 districts**: same months, same pretend shocks.

| On steady numbers | One score | One per district |
| --- | --- | --- |
| **False alarms** (ordinary months with an alarm) | 4.5% | **3.3%** |
| **Missed:** 60% fall in one district | 64% | **0%** |
| **Missed:** 60% rise in one district | 92% | **29%** |
| **Missed:** 30% fall in one district | 91% | **64%** |

| On very jumpy numbers | One score | One per district |
| --- | --- | --- |
| **False alarms** | 5.3% | **4.5%** |
| **Missed:** 60% fall in one district | 91% | **60%** |
| **Missed:** 60% rise in one district | 93% | 99% |
| **Missed:** 30% fall in one district | 93% | 95% |

So it misses far fewer shocks without crying wolf more often. When numbers jump
around wildly, small shocks are still lost, whichever score is used.

The real Tamil Nadu and Kashmir records are steadier than both made-up kinds,
which is good news for us.

## Pass marks: three of four

The one it missed: we asked for a "very serious" score (0.97) during Brazil's
record 2024 dengue wave. It gave an ordinary alarm (0.94). It also went quiet
after two months, while the single score stayed high for five. Each district's
alarm looks at one month at a time, so a long crisis soon looks like the new
normal. (Brazil is only a test for the sensor, not the project's demo.)

## The 2014 Kashmir flood

Srinagar now scores 1.00 in the flood month, against 0.879 for the state-wide
score. **This is not fresh proof**, because we used the Kashmir records while
adjusting. It only shows that the hallway-alarm problem is gone. In the next 18
months it raised two more alarms, in Baramula and Jammu.

## Did better alarms make the repairs work?

**No.** With pretend shocks in Tamil Nadu, the repairs now go to exactly the right
places: 29 repairs, and never a district that was fine. But the forecasts did not
get better overall. After a temporary shock, repaired districts did 9% better for
three months, then 42% worse once things settled, because the repair had taught
the model to expect trouble. Leaving Moirai alone was slightly better overall.
We later tried switching repairs off once a district calms down. That did not
help either: [explained-off-switch.md](explained-off-switch.md).

So the useful part today is the **alarm and the logbook**: which district, which
month, how serious, and what was done.

## One difference from the original plan

The plan feeds two things into the score: changes in the incoming numbers, and
forecasting mistakes. The district scores use only the mistakes. The other part is
still written in the logbook. It could come back per district once rainfall is
added.

## What changes on the website

The real-records replay uses the new scores. It still shows no repairs, because
nothing unusual happened in those numbers.
