# The Kashmir floods replay, explained simply

## What changed

The recap website can now replay a real Indian flood where the damage clearly
shows up in the numbers: **the September 2014 Jammu & Kashmir floods**.

The data is real government HMIS data from data.gov.in. It covers all 22
districts, every month from April 2010 to March 2017, for five pregnancy-care
services, such as "pregnant women registered" and "first tetanus injection".
The replay starts in July 2014, two months before the flood, and runs to March
2017. It opens on Srinagar.

## What you will see

- In **September 2014** Srinagar's numbers fall off a cliff. Pregnancy
  registrations drop about 82%, because the flood shut its hospitals, including
  the main maternity hospital. The other 21 districts together drop only about
  5%. By November, Srinagar is almost back to normal.
- Metavyn's "how unusual" score rises that month (to 0.46), but it **stays below
  the line where Metavyn acts**, so it changes nothing.

## Why the alarm stayed quiet

Picture a building with 22 flats and one smoke alarm in the hallway. A fire in
one flat may never reach it. Metavyn's alarm listens to the worst quarter of all
the numbers at once, so a single flooded district gets drowned out by the 21
calm ones.

Tests in the data thread found that making the alarm listen only to the very
worst numbers makes it ring once, exactly in September 2014. But the repair it
then makes leaves forecasts *slightly worse*, because the shock was over within
two months. The repair treated a short storm as if the climate had changed.

That gives the team two clear, honest problems to work on:
1. **An alarm for each district,** so one flooded district is heard.
2. **A repair that can tell a short shock from a lasting change.**

## Be careful how you say it

What fell is **care delivered and recorded**, not the need for care. Pregnant
women still needed check-ups, but the hospitals were under water, and some
reports may never have been sent. Say "services used", not "demand".

## Not live yet

This replay is on its own branch (`kashmir-replay`). The live site will offer it
once the team agrees to use this event. To make it live, merge that branch into
`recap-web-app`, and the site updates itself within a minute or two.

## How to rebuild it

```bash
python experiments/build_recap.py kashmir --csv jk_hmis_district_monthly_2008-04_2017-03.csv
```
