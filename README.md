# Metavyn - Drift Aware and Adaptive Transformer Framework for Humanitarian Demand Forecasting

Capstone project. It forecasts confirmed dengue and leptospirosis patients in
Kerala's 14 districts, notices when its own forecasts drift, grades how badly,
and picks a repair to match.

This is an MVP. It implements the full loop end to end — generate a monthly
`district x indicator` panel, forecast it, detect drift, grade that drift into a
severity score, route the severity to a *depth* of model adaptation, and score
the result on metrics that suit sparse, shock-driven demand — so that the
central claim can actually be tested rather than assumed.

**On the ridge stand-in the headline result is negative, and it is worth knowing.** On
the synthetic testbeds, severity-routed adaptation does not
beat leaving the model alone. The diagnosis is in
[What the MVP found](#what-the-mvp-found-ridge-synthetic-data), and it has direct consequences for
how the project should be scoped.

**On real Tamil Nadu records with the pretrained Moirai model**, forecasts are
better than the simple methods with no training at all (0.573 against 0.611 for
copying last month, the closest), and the severity
loop scores, repairs and logs end to end. The repairs have **not** been shown to
improve forecasts on fresh data. Each district has its own severity score, which
finds a collapse in a single district without adding false alarms, except in very
noisy numbers. See [Moirai on real records](#moirai-on-real-records) and the
plain-language guide, [docs/explained-forecaster.md](docs/explained-forecaster.md).

## Install and run

```bash
pip install -e .
metavyn demo --scenario regime          # one scenario, month by month
python experiments/run_mvp.py --seeds 8 # the full comparison
pytest                                  # all tests
```

Only numpy is required for the above. The Moirai forecaster needs PyTorch and
Python 3.11 or 3.12 (its library pins older versions); a CPU is enough:

```bash
pip install -e ".[moirai,dev]"
python experiments/run_moirai.py --csv path/to/tn_hmis_district_monthly.csv
```

The first run downloads the free weights from Hugging Face (about 55 MB).

## The website

`app/streamlit_app.py` has four parts:

- **Where to act**: districts to watch and a clickable Kerala map for the 30 days from any date.
- **Supplies planner**: beds, test kits and drip fluid for the predicted patients, with sources
  and assumptions you can change. Guide:
  [docs/explained-supplies-planner.md](docs/explained-supplies-planner.md).
- **Track record**: past predictions against what happened, a scoreboard and the decision diary,
  all following one month slider.
- **How it works**. How the prediction is made:
  [docs/explained-30-day-prediction.md](docs/explained-30-day-prediction.md).

It only reads files that `experiments/build_recap.py` writes, so it runs on
Streamlit Community Cloud's free tier. General guide:
[docs/explained-recap-website.md](docs/explained-recap-website.md).

```bash
pip install -r requirements.txt && streamlit run app/streamlit_app.py

# Rebuilding the files needs the moirai extra, in a separate environment:
python experiments/read_daily_reports.py --pdfs daily_reports/ --typed scanned_days.csv \
    --out kerala_2026.csv --daily-out kerala_daily_2026.csv
python experiments/build_recap.py outlook --monthly kerala_2016_2025.csv kerala_2026.csv \
    --daily kerala_daily_2022_2025.csv kerala_daily_2026.csv
```

Where the 2026 numbers come from and how they were checked:
[docs/explained-2026-kerala-numbers.md](docs/explained-2026-kerala-numbers.md).

Dengue, next 30 days, absolute error as a share of actual patients. The method was
chosen on 2022-2025 and fixed before it was scored on 2026:

| | district, 2023-2025 | district, 2026 | Kerala, 2023-2025 | Kerala, 2026 |
| --- | --- | --- | --- | --- |
| Metavyn | 36% | 23% | 23% | 16% |
| expect the last 30 days again | 46% | 33% | 35% | 29% |
| usual count for those dates | 77% | 57% | 73% | 44% |

## Scope

Decided 2 January 2027. Not part of the project: rainfall, disaster alerts and
flood maps as inputs, and five comparison methods from the research notes
(SARIMA/ETS, gradient boosting, LSTM, the 2025 severity-based method, and learning
a little every month).

## The loop

```
synthetic panel ──► forecaster ──► residuals ──► drift detector ──► severity
                        ▲                                              │
                        └────────── adaptation tier ◄── routing policy ┘
```

| Module | What it does |
| --- | --- |
| `synthetic.py` | Panels with shocks and regime changes placed by construction, so detection latency is measurable against ground truth |
| `features.py` | Lag, seasonal and exogenous features, centred per series, with an explicit forecast origin for multi-step horizons |
| `ridge.py` | Pooled ridge forecaster with a four-rung adaptation ladder |
| `moirai.py` | Frozen pretrained Moirai with its own repair ladder: output layer, LoRA, LoRA with replay |
| `audit.py` | SQLite decision log: what was seen, what was repaired, and the model version before and after |
| `outlook.py` | The next-30-days prediction: blends, ranges, and windows for any date |
| `inject.py` | Plants pretend shocks of known size in a real panel, for stress tests |
| `drift.py` (`DistrictDetector`) | One severity score per district; used with Moirai |
| `drift.py` | Three detection channels, graded into one calibrated severity score |
| `router.py` | The policies being compared, including the ones from the literature |
| `metrics.py` | MASE, sMAPE, pinball, coverage, and signed bias, segmented by intermittency |
| `backtest.py` | Rolling-origin driver that never reads past `t` |

### The adaptation ladder

| Tier | Updates | Parameters |
| --- | --- | --- |
| `none` | nothing | 0 |
| `bias` | per-series intercepts, shrunk toward their current values | N |
| `local_lowrank` | a correction applied **only to the series flagged as drifting** | d + \|flagged\| |
| `lowrank` | a rank-r subspace of the shared weights | r + N |
| `full` | all shared weights, refitted with a replay buffer | d + N |

### Severity grading

Three channels, each measured against a null distribution collected on quiet
months, then blended and ranked. They are blended by how far outside normal they
are, not by rank: ranks stop at 1, and blending them scored a 60% collapse in
demand (0.965) about the same as an ordinary odd month (0.957). The final score
is the chance that an ordinary month would score lower, and it allows for how
few calm months there were to learn from. See
[Does the score hold up?](#does-the-score-hold-up).

- **input** — shift of the cross-sectional feature mean against the trailing
  twelve months. The reference *rolls*; against a fixed reference a slow trend
  saturates the channel within two years and it stops detecting anything.
- **residual** — tail mean of the standardised residual over the worst 25% of
  series. Disasters are local, and a shock hitting a third of districts is
  invisible to a panel average.
- **persistent** — an EWMA separating a one-month spike from a regime change.

## Moirai on real records

`experiments/run_moirai.py`: 32 districts, 8 pregnancy-care services, replayed
November 2015 to March 2017 with Moirai 1.1-R small. Error is MASE; 1.0 is as
good as repeating last year's number.

**Real records, unchanged.** Moirai was never trained on this data.

| Forecaster | MASE | actual inside its 80% range |
| --- | --- | --- |
| **Moirai, frozen** | **0.573** | 76% |
| ridge | 0.710 | 54% |
| weighted moving average | 0.759 | 43% |
| Croston SBA | 0.853 | 39% |
| seasonal naive | 1.145 | 41% |

**Pretend shocks planted in the real records**, in four districts from December
2015, averaged over five choices of districts. MASE in the struck districts:

| Policy on Moirai | temporary, months 1-3 | temporary, months 4-6 | lasting, months 1-3 | weights changed (temporary) |
| --- | --- | --- | --- | --- |
| frozen | 6.776 | 1.275 | 2.397 | 0 |
| quarterly full retrain | 5.998 | 1.405 | 2.200 | 53,271,060 |
| always LoRA | 5.726 | 1.652 | 1.835 | 1,253,376 |
| detect, then full retrain | **5.696** | 1.563 | 1.877 | 34,093,401 |
| **Metavyn** | 6.195 | 1.812 | 2.290 | 275,517 |

*Temporary*: demand falls to 40%, overshoots to 180%, settles in six months.
*Lasting*: demand rises 60% and stays. For full retrains, repeated writes to the
same weight are counted each time.

What this supports, and what it does not:

- **The short-history risk did not materialise.** Moirai beats every simple
  method here, so the TinyTimeMixer fallback is not needed.
- **The router and the district scores work as designed here.** In all ten
  planted runs it chose the deep repair in the shock month, then mostly lighter
  ones. Across 29 repairs it never touched an unstruck district, and it raised no
  alarm on the unchanged records.
- **The repairs do not pay off.** In the temporary shock they cut error by 9% in
  months 1-3 but raise it by 42% in months 4-6, once demand has settled. Over the
  whole replay that is slightly worse than leaving Moirai alone (0.789 against
  0.776). In the lasting case they help by about 4% in months 1-3, and overall
  the two are level.
- As with ridge, much of the recovery is free: Moirai reads the recent months
  and adjusts by itself.

**Follow-up on unused records (Jammu & Kashmir HMIS), pass marks set in advance:
failed.** Repairs changed struck-district error by −0.3% (90% interval −2.4% to
+1.9%) over 16 varied planted shocks. A stronger version (rehearsed shocks, plus
weighing repaired against original by recent accuracy) looked better on Tamil
Nadu (−3.4%) but not here (−0.6%, −3.2% to +2.0%), so it is not included. That
run used the previous severity score, which gave constant false alarms there, so
repairs ran almost every month. Details:
[docs/explained-repair-test.md](docs/explained-repair-test.md).

Caveats: both severity scores were adjusted using this same test period. Repair
strength was tuned only on earlier months and other districts. One model size,
one random seed. The planted shocks are not evidence about any real disaster.

### Does the score hold up?

The previous version gave false alarms when it had few calm months to learn from.
`experiments/check_severity.py` checks the fix, with pass marks set in advance.

| | previous score | current score | pass mark |
| --- | --- | --- | --- |
| **Not used for adjusting: made-up panels, new seeds** | | | |
| ordinary months reaching 0.88 | 32.5% | 7.9% | 12%, met |
| the same, with 12-17 calm months | 61.8% | 13.9% | 12%, **just missed** |
| ordinary months reaching 0.97 | 12.5% | 1.6% | 3%, met |
| demand cut to 40% in 2 of 16 districts, caught | 62% | 18% | 70%, **missed** |
| **Not used for adjusting: Brazil dengue** | | | |
| highest score, January to March 2024 | 0.97 | 0.98 | 0.97, met |
| **Used for adjusting: real health records** | | | |
| Tamil Nadu, ordinary months reaching 0.88 | 0% | 0% | |
| Tamil Nadu, demand cut to 70%, caught | 9% | 45% | |
| J&K, ordinary months reaching 0.88 | 14% | 9% | |
| J&K, demand cut to 40%, caught | 100% | 100% | |

So false alarms are down about fourfold on fresh data, but the score misses local
shocks when the numbers are very noisy, as the made-up panels are: their monthly
counts commonly swing by half on their own. The previous score "caught" more there
mostly by alarming a third of the time anyway. On steadier real health records it
catches a 60% cut every time. One real cost: the September 2014 Kashmir flood,
concentrated in one of 22 districts, now scores 0.879, just under the 0.88 cut
point (0.92 before). The cut point was not moved to fit it. Scoring each district
separately fixes this; see the next section. Brazil is used only to test the score.

### One score, or one per district?

`DistrictDetector` scores every district on its own errors and compares it with
the *worst* district of each ordinary month, so more districts do not mean more
false alarms. `experiments/check_districts.py` compares it with the single score
above, on the same months and shocks. Pass marks were set in advance.

**Not used for adjusting**: made-up panels, new seeds, 24 districts.

| | steady: one score | steady: per district | jumpy: one score | jumpy: per district |
| --- | --- | --- | --- | --- |
| **False alarms**, months with any score at 0.88 | 4.5% | 3.3% | 5.3% | 4.5% |
| False deep alarms, 0.97 | 1.1% | 0.2% | 1.8% | 0.4% |
| **Missed**: one district cut to 40% | 64% | **0%** | 91% | 60% |
| **Missed**: one district cut to 70% | 91% | 64% | 93% | 95% |
| **Missed**: one district up 60% | 92% | 29% | 93% | 99% |
| **Missed**: 3 districts cut to 70% | 86% | 29% | 92% | 93% |
| **Missed**: half the districts cut to 70% | 5% | 1% | 85% | 69% |

*Steady* forecasts typically miss by about 30% and *jumpy* ones by about 75%. The
Tamil Nadu and J&K records are steadier than both (6% and 15%).

Three of four pass marks were met. The fourth was not: Brazil's 2024 dengue
epidemic raised an alarm (0.94) but not the 0.97 asked for, and the alarm lasted
two months where the single score's lasted five. Each district score looks at one
month only, so it is quicker to say a long epidemic has become normal. In all
years, 25% of Brazil's months reach 0.88 against 27%; real epidemics are included.

Changes in the inputs are still logged but no longer affect this score. That
departs from the plan, which feeds both inputs and mistakes into it.

## What the MVP found (ridge, synthetic data)

### 1. Adaptation does not beat doing nothing

MASE over 8 seeds, holdout = last 40% of each panel. `frozen` is the same model
never updated after training.

| Policy | transient shock | regime change | short history | params written |
| --- | --- | --- | --- | --- |
| `quarterly_full` | **0.9334** (−0.46%) | **0.8963** (−0.22%) | **0.8882** (−0.86%) | 1376 |
| `always_full` | 0.9338 (−0.41%) | 0.8969 (−0.16%) | 0.8890 (−0.77%) | 4128 |
| `binary_full` | 0.9342 (−0.37%) | 0.8966 (−0.19%) | 0.8940 (−0.21%) | 591 |
| `metavyn` | 0.9364 (−0.14%) | 0.8995 (+0.14%) | 0.8946 (−0.14%) | 564 |
| `frozen` | 0.9377 | 0.8983 | 0.8959 | 0 |
| `always_lowrank` | 0.9476 (+1.05%) | 0.9151 (+1.87%) | 0.8977 (+0.20%) | 3648 |
| `croston_sba` | 1.0246 | 1.0131 | 0.9559 | 0 |
| `weighted_moving_average` | 1.1036 | 1.1187 | 1.1069 | 0 |
| `seasonal_naive` | 1.2435 | 1.1587 | 1.1345 | 0 |

Seed standard deviation is 0.017–0.039, so **every adaptive policy is inside
noise of the frozen model.** Full refits are very slightly ahead; every
`always_lowrank` is slightly behind. The severity router's one real win is
cost: it writes 564 parameters against 1376 for quarterly retraining, for
indistinguishable accuracy.

### 2. Why: lag features absorb the drift for free

This was traced rather than guessed, and the decisive experiment is the oracle.
On the regime-change scenario, measuring only the struck districts after the
change:

| Model | MASE on affected series |
| --- | --- |
| frozen, fitted before the regime change | 1.2327 |
| **oracle, refitted on post-change data** | **1.2323** |
| control: same series, no regime change at all | 0.8837 |

The regime change costs 0.35 MASE, and an oracle with perfect hindsight
recovers **none of it**. The reason is that the drift raised the *variance* of
the series, and no parameter update recovers irreducible noise. Replacing the
variance change with a learnable one (a three-month seasonal phase shift) did
not help either: a model carrying `lag1` tracks a shifted seasonal peak by
itself within a month or two. Holding the horizon at 1, 3 and 6 months changed
nothing.

So for one-step-ahead forecasting of a monthly panel with lag features, there
is very little for parameter adaptation to recover. This is the
"When to Retrain" counterexample, reproduced.

### 3. The point estimate is a real decision, not a detail

Fitting in `log1p` space and back-transforming gives the conditional **median**.
For right-skewed counts that sits below the mean, which shows up as a signed
error of about −0.44 MASE even when the model is correct.

| `point_estimate` | MASE | signed error |
| --- | --- | --- |
| `median` (default) | 0.847 | −0.358 |
| `mean` (Duan smearing) | 0.896 | +0.076 |

The median minimises the MAE/MASE family that gets reported; the mean is the
safer target for stock quantification, where under-forecasting a medicine is
not symmetric with over-forecasting it. The default optimises the metric, which
is not obviously the right choice for the application.

### 4. Detection works, and its cost scales with history length

Latency is measured from the shock month to the first severity reading ≥ 0.88.

| Scenario | detection latency | false alarms on quiet months |
| --- | --- | --- |
| transient shock | 4.9 months | 12% |
| regime change | 0.4 months | 4% |
| short history (6 years) | 1.0 months | 1% |

False alarms are at or below the 12% that the 0.88 cut point implies. The price is
speed on the short-lived shock: in some seeds it is lost in the noise, and the
first alarm comes much later or for another reason. Before the score allowed for
short calibration, the same rows read 0.88 months and 26%, 0.25 and 20%, 2.0 and
5%. Thresholds are approximate false-alarm rates; measure with
`backtest.false_alarm_rate` rather than assuming.

## What this means for the project

1. **Do not build sixteen weeks on "adaptation beats retraining" without first
   reproducing a setting where adaptation beats *anything*.** The cheapest next
   experiment is to find a generator where the oracle gap is large. If an oracle
   refitted on post-change data cannot beat a frozen model, no policy can, and
   the experiment cannot answer the question it was built to answer.
2. **The defensible contribution is cost, not accuracy.** Severity routing
   matched quarterly retraining while writing 41% as many parameters. That is a
   real claim, it is measurable, and it does not depend on winning on error.
3. **A backbone with d=14 cannot demonstrate parameter efficiency.** A rank-4
   restriction of fourteen weights saves nothing worth having, and it cannot
   represent a change confined to one coefficient. The PEFT argument needs the
   transformer; the routing argument does not, which is why the MVP separates
   them.
4. **Scope may matter more than depth.** A global weight update cannot fix a
   regime change confined to a third of districts — it can only find a
   compromise that helps those and hurts the rest. `local_lowrank` exists to
   test this and did not pay off here, but the axis is the more promising one.

## Honest limitations

- The ridge results are synthetic. Repairs were tested mainly on shocks planted in
  pregnancy-care records; on the real Kerala outbreaks only two small repairs
  were triggered, with no effect on accuracy.
- Only past counts are used. Rainfall and the standard ARIMA/ETS, gradient
  boosting and LSTM baselines were left out by decision (see [Scope](#scope)), so
  nothing here shows how Metavyn compares with them.
- Scenarios were chosen to exercise the loop, not sampled from a realistic
  distribution of disasters.
- Eight seeds is enough to show that differences are inside noise. It is not
  enough to establish a small real difference if one exists.

## Licence

MIT.
