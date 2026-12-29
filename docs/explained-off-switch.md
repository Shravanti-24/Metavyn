# Switching a repair off again, explained simply

## Short answer

**It did not help.** We gave it one fair try, and forecasts came out about 0.5%
**worse** than leaving Moirai alone. So the switch exists in the code, but it is
turned off.

## The idea

In our earlier test, repaired districts did better for three months after a
shock, then worse once life settled. It was like wearing a plaster cast after the
bone has healed: the thing that helped now gets in the way. So: take the cast off
when the district calms down.

**The rule we tried:** as soon as a district has one month without an alarm, it
goes back to the original Moirai. The logbook records "repair off in ..." and
names the district. When no repairs are left, the next disaster starts fresh.

## How we kept it fair

- **Practice data:** Tamil Nadu records, 2013 to 2017, with 8 pretend disasters.
  Here we compared waiting one calm month with waiting two, and picked one.
- **Exam data:** 24 new made-up sets of numbers, never used before, each with one
  pretend disaster of random size, shape, place and timing.
- We wrote down the pass marks and saved them before the exam. We ran it once.

The exam used made-up numbers because we have no real records left that we have
not already used for adjusting. That is a real limit of this test.

## Results

Forecast error in the struck districts, compared with never repairing:

| | Practice: repair kept | Practice: with off switch | Exam: repair kept | Exam: with off switch |
| --- | --- | --- | --- | --- |
| Months 1 to 3 | 2.2% lower | 2.9% lower | 0.9% higher | 1.0% higher |
| Months 4 to 6 | same | 1.1% higher | 0.5% higher | 0.2% higher |
| All months after | 1.3% lower | 1.3% lower | 0.1% lower | **0.5% higher** |

| Pass mark | Result |
| --- | --- |
| At least 5% lower error than never repairing | **Failed** (0.5% higher; likely range 0.1% to 1.0% higher) |
| In months 4 to 6, no worse than keeping the repair | Met, but only by 0.3%, which could be luck |
| No harm to districts that were not struck | Met |

## Why it didn't help

The off switch can only remove harm that a repair does later. In the exam, the
repairs did very little in either direction, so there was no early gain to
protect. Our best explanation is the same as before: Moirai reads each new month
and adjusts by itself, which leaves little for a repair to add. The big "better,
then worse" swing we saw earlier came from one shape of pretend disaster. With
varied disasters it mostly disappeared.

## What we can say to the panel

- **Fair:** "Moirai beats the simple methods on real Tamil Nadu records. Our
  system spots which district is unusual, chooses a repair and logs why. We tested
  whether the repairs improve forecasts, several times, and they did not."
- **Not fair:** "Our repairs make forecasts better after a disaster."

An honest "we tested it and it did not work" is a proper result. It is much
stronger than a claim that falls apart when someone asks for proof.

## What changes on the website

Nothing. The replays are the same as before.
