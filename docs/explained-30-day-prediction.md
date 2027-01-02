# The next-30-days prediction, explained simply

## What changed
The website used to look only backwards. Now it opens on **today's date** and says how
many dengue (or rat fever) patients Kerala and each of its 14 districts may see in
the **next 30 days**. You can pick any other date, from January 2023 to early October 2028.

Example, on 2 January 2027: about **813** confirmed dengue patients across Kerala by
31 January, likely somewhere between 71 and 1,811. The usual number for those weeks is 399.

## How it works
**1. It guesses whole months.** Moirai, our ready-trained AI model, could only guess
one month ahead. It can now guess up to 24 months ahead in one go.

**2. It leans on the calendar when it looks far.** Driving at night, you trust your
headlights for the road just ahead and a map for what comes after. Moirai is the
headlights. The map is the usual count for that month over the last five years. For one
or two months ahead we use Moirai alone. From three months on, we take the halfway point.

**3. It cuts out your 30 days.** Kerala gives us monthly totals. For 20 January to
18 February, we take 12 days' worth of January and 18 days' worth of February, like
paying rent for part of a month. That is why you see one total and not a number for
each day: daily numbers would be invented.

**4. It gives a range.** The range is stretched until it would have been right 8 times out
of 10 on past guesses. It never uses months that came later.

## Newer real numbers
Our records stopped in December 2025, so "the next 30 days" would have been a guess more
than a year past the last real number. We found Kerala's daily disease reports for 2026
and added up **August, September and October 2026**. Three daily reports are missing, so
August and October were scaled up to the state's own monthly total (by 2% to 9%).

**January to July 2026 are still blank.** We left the hole empty instead of filling it with
guesses. When we hid the same stretch in older years, dengue guesses three months ahead got
only a little worse (a miss of 66% instead of 62%). Without the newer months it was 77%.

## How good is it?
Average miss on dengue per district, 2023 to 2025, as a share of the patients who came.
Lower is better.

| | 1 month ahead | 2 months | 3 months | 4 months |
|---|---|---|---|---|
| **Metavyn** | 44% | 61% | 61% | 66% |
| Copy the last known month | 43% | 66% | 83% | 91% |
| Usual count for that month | 78% | 78% | 78% | 78% |

So it **ties with copying last month** one month ahead, and **wins further out**.
The "halfway" rule was chosen using 2020 to 2022, and it also helped in 2023 to 2025. We had
seen both periods by the time we settled on it, so it isn't a perfectly blind test.

**A small test on new numbers.** We used only what was known up to August 2026 and compared
with Kerala's daily reports:

| 30 days from | Predicted | Really came |
|---|---|---|
| 2 September 2026 | 1,490 | 1,612 |
| 10 September 2026 | 1,460 | 1,462 |
| 20 September 2026 | 1,422 | 1,429 |

That looks great, but these windows overlap and it was a calm stretch. With
nothing newer than December 2025, the guess for 10 August was 852 and at least 1,858 came.

## Be honest about the weak parts
- **Misses are still big**, and big waves are guessed too low.
- **The range is too confident.** Three months ahead it held the real Kerala total 62% of
  the time in 2023 to 2025, not 80%. The page shows this number.
- **Old data, weaker guess.** On 2 January 2027 the newest count is from October 2026. The
  website doesn't fetch new numbers by itself.
- **Repairs are not used here.** They didn't improve accuracy in our tests.
- Comparing monthly shares with real daily counts, "what really happened" for a past date was
  off by up to 9% for dengue and 30% for rat fever.

## Questions the panel may ask
- **"Is this live?"** The date is live. The data is not: it moves when we add new months.
- **"Why not daily predictions?"** We have ten years of monthly counts but only about three
  months of daily ones.
- **"Why is January above the usual?"** Late 2026 had more dengue than most recent years.

## Where the numbers come from
2016 to 2025: Kerala Health Department's disease dashboard. 2026: the Kerala Directorate of
Health Services' daily reports. Both were copied from the public CareGrid Sentinel project on
GitHub. No reuse licence is stated.

## How to add new months
```bash
python experiments/read_daily_reports.py --pdfs folder/of/daily/reports --out kerala_2026.csv
pip install -e ".[moirai]"
python experiments/build_recap.py outlook --csv kerala_2016_2025.csv --newer kerala_2026.csv
```
Then commit `app/outlook.json` and push.
