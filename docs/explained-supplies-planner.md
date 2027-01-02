# The supplies planner, in plain words

**In one line:** it turns "about this many patients" into "about this many beds, test kits and
litres of drip fluid", the way a caterer turns a guest list into a shopping list.

## The sums

| What | How it is worked out |
| --- | --- |
| Patients needing a bed | predicted patients × share who need a bed |
| Beds in use on an average day | patients needing a bed ÷ 30 days × days each one stays |
| Test kits | predicted patients ÷ share of tests that come back positive |
| Drip fluid | patients needing a bed × share who need a drip × litres each |

**Example.** 300 dengue patients: 33% is 99 who need a bed. About 3.3 arrive each day and stay
5.7 days, so about 19 beds are in use on an average day.

It starts from the **high end** of the likely range, because running out is usually worse than
having some left over. One click switches it to the expected number.

## Where the starting numbers come from

| Dengue | Number | Source |
| --- | --- | --- |
| Need a bed | 33% | [Expert estimate for India](https://pmc.ncbi.nlm.nih.gov/articles/PMC4257651), range 13% to 53%. A [Kasaragod study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11368279) found 15% (20 of 136) |
| Days in hospital | 5.7 | [The same India study](https://pmc.ncbi.nlm.nih.gov/articles/PMC4257651) |
| Tests that are positive | 38% | [Kolkata and nearby](https://pmc.ncbi.nlm.nih.gov/articles/PMC10231729), 9,379 of 24,474 |
| Need a drip | 28% | [Mysuru](https://pmc.ncbi.nlm.nih.gov/articles/PMC11339719), 87 of 316 admitted patients |
| Litres each | 5.3 | [Colombo](https://pmc.ncbi.nlm.nih.gov/articles/PMC7981820), adults with severe dengue, over two days |

| Rat fever | Number | Source |
| --- | --- | --- |
| Need a bed | 100% | **Our own cautious guess.** We found no published figure |
| Days in hospital | 9.4 | [Coastal Karnataka](https://jzd.tabrizu.ac.ir/article_20572.html), 138 patients |
| Tests that are positive | 28% | [Alappuzha](https://www.rcpe.ac.uk/node/7380), 110 of 389 |
| Drip fluid | left out | We found no reliable figure |

## What to say if the panel asks

- **"Are these Kerala's numbers?"** Mostly not. They come from several places and years, so
  every one is a slider that a hospital can set to its own figure.
- **"Is the average day enough?"** No. Busy days need more beds than the average day.
- **"What is missing?"** Patients who are never tested, other fevers, staff and medicines.
- We read these studies through web summaries of each page. Open each link once and check the
  number before quoting it in the report.
