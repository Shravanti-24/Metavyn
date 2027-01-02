# The Kerala dengue replay, explained simply

> **Note, 2 January 2027:** this describes the earlier month-by-month replay. The website now uses a
> newer engine and shows its own [track record](explained-recap-website.md). Kept for the report.

## What changed
The website's main story is now **dengue in Kerala**. Dengue is a fever spread by
mosquitoes. It is the only replay on the site. The same records also feed the
[next-30-days prediction](explained-30-day-prediction.md).

The numbers are real: confirmed dengue and rat fever (leptospirosis) patients in each
of Kerala's 14 districts, every month from January 2016 to December 2025. None are missing.

## What you will see
Metavyn studies 2016 to 2022 first, then the replay runs from January 2023 to
December 2025. Think of a shopkeeper who has seen seven years of festival seasons
and now has to guess each new month.

- **June 2023: the alarm rings.** Kerala jumped from 568 dengue cases in May to 1,942
  in June. Metavyn noticed that month and made a small repair for Kollam. In July it
  made another, for Idukki. Both had their highest dengue month since 2018.
- **July 2024: the alarm stays quiet.** This wave was bigger (3,863 cases), but
  Metavyn didn't ring.
- Red notes mark June 2023 and July 2024 and name the districts that had their highest
  month since January 2018. We placed those notes by looking back. Metavyn never sees them.

## Be honest about the weak parts
- **The repairs made no difference.** Metavyn's average miss is 1.151, the same as the
  model that was never repaired.
- **Both guess too low when a wave climbs.** Like a weather forecaster who sees clouds
  but only says "drizzle".
- **It missed the 2024 wave.** One possible reason is that by then a big wave no longer
  looked new. We haven't tested that.

So the fair claim is: "Metavyn noticed the 2023 outbreak as it took off." Don't say it
predicted the outbreak, or that repairing improved the forecast.

## Questions the panel may ask
- **"Is this every patient?"** No, only confirmed ones. Many more were suspected cases.
- **"Why not show 2017, the biggest year?"** Metavyn needs about two and a half years of
  history before it can start, and the records begin in 2016.
- **"Why is the miss above 1?"** 1 is the usual error, before 2023, of copying last
  year's number. The replayed years had much bigger waves than most of those years.

## Where the data comes from
Kerala Health Department's disease prevalence dashboard, copied from the public
CareGrid Sentinel project on GitHub. Neither states a reuse licence, so check with the
department before publishing the full table elsewhere. The website file holds the
monthly counts it needs to draw the charts.

## How to rebuild it
```bash
python experiments/build_recap.py kerala --csv kerala_dengue_leptospirosis_district_monthly_2016-01_2025-12.csv
```
