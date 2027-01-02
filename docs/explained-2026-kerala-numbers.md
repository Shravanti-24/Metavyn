# Where the 2026 Kerala numbers come from

**In one line:** Kerala publishes a report every day with the number of new dengue and
rat fever (leptospirosis) patients in each district. We collected the reports for 2026 and
added them up, so every month of 2026 now has a number for every district.

## How we did it

Think of a shop that writes its sales in a notebook every evening. To know the month's
sales, you add up the pages. We did the same with the state's daily reports.

1. **Downloaded** the daily reports from the Kerala Directorate of Health Services website.
2. **Read** each one with a small program (`experiments/read_daily_reports.py`).
3. **Typed 20 days by hand.** Those reports are scanned pictures that the program can't read.
   Each typed day was checked against the total printed on the same page.
4. **Added up** the days of each month.
5. **Nudged** each month to match the state. Every report also carries the state's own running total for the
   month. Where our sum was slightly off, we scaled the districts so they add up to it. That
   is why some monthly numbers have a decimal point.

## How close our sums were, before the nudge

| 2026 | Days read | Dengue: ours | Dengue: state | Rat fever: ours | Rat fever: state |
| --- | --- | --- | --- | --- | --- |
| January | 31 of 31 | 371 | 384 | 121 | 122 |
| February | 28 of 28 | 290 | 295 | 128 | 130 |
| March | 31 of 31 | 301 | 305 | 124 | 125 |
| April | 30 of 30 | 534 | 534 | 135 | 133 |
| May | 30 of 31 | 884 | 928 | 140 | 146 |
| June | 30 of 30 | 2,066 | 2,076 | 334 | 328 |
| July | 31 of 31 | 3,045 | 3,024 | 415 | 415 |
| August | 31 of 31 | 2,129 | 2,129 | 431 | 432 |
| September | 30 of 30 | 1,622 | 1,622 | 384 | 384 |
| October | 31 of 31 | 1,560 | 1,560 | 267 | 267 |
| November | 29 of 30 | 1,481 | 1,513 | 240 | 246 |
| December | 31 of 31 | 2,173 | 2,172 | 219 | 219 |

The biggest gap is 5% (dengue in May). Most are under 2%.

## What to be careful about

- **Two days are missing:** 16 May and 26 November 2026. We could not find a report for
  either. The monthly numbers allow for them; the daily file simply has no rows for them.
- **Daily numbers are bumpy.** They follow when a report was filed, so a quiet Sunday can
  mean a closed office, not fewer patients.
- **A few full months still differ slightly** from the state's total. We think the state
  corrects its totals later, but we have not confirmed that.
- **2016 to 2025 comes from a different place** (the department's disease dashboard). We
  have not checked that the two count patients in exactly the same way.
- **No reuse licence is stated** on the reports.
- **The website does not use January to July, November or December yet.** They will go in
  with the improved prediction.
