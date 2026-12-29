# Metavyn

Capstone project. Drift-aware, severity-routed adaptation for humanitarian
demand forecasting.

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
clearly better than the simple methods with no training at all, and the severity
loop scores, repairs and logs end to end. The repairs have **not** been shown to
improve forecasts on fresh data, and the score needs more than 12 calm months to
calibrate. See [Moirai on real records](#moirai-on-real-records) and the
plain-language guide, [docs/explained-forecaster.md](docs/explained-forecaster.md).

## Install and run

```bash
pip install -e .
metavyn demo --scenario regime          # one scenario, month by month
python experiments/run_mvp.py --seeds 8 # the full comparison
pytest                                  # 40 tests
```

Only numpy is required for the above. The Moirai forecaster needs PyTorch and
Python 3.11 or 3.12 (its library pins older versions); a CPU is enough:

```bash
pip install -e ".[moirai,dev]"
python experiments/run_moirai.py --csv path/to/tn_hmis_district_monthly.csv
```

The first run downloads the free weights from Hugging Face (about 55 MB).

## The past-recap website

`app/streamlit_app.py` replays a backtest month by month: what Metavyn forecast,
how unusual each month looked, which repair it chose, and a decision diary. It
only reads `app/recaps/*.json`, which `experiments/build_recap.py` writes, so it
runs on Streamlit Community Cloud's free tier. It offers two replays: real Tamil
Nadu HMIS pregnancy-care counts (2013-2017, where the Dec 2015 floods barely
register) and a practice run on synthetic data with a planted flood. Plain-language guide:
[docs/explained-recap-website.md](docs/explained-recap-website.md).

```bash
pip install -e . && pip install -r requirements.txt
python experiments/build_recap.py practice
python experiments/build_recap.py hmis --model moirai --csv path/to/tn_hmis_district_monthly.csv
streamlit run app/streamlit_app.py
```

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
| `inject.py` | Plants pretend shocks of known size in a real panel, for stress tests |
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
demand (0.965) about the same as an ordinary odd month (0.957).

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
| detect, then full retrain | 5.699 | 1.473 | 2.184 | 21,308,347 |
| **Metavyn** | 6.540 | **1.242** | 2.365 | 162,202 |

*Temporary*: demand falls to 40%, overshoots to 180%, settles in six months.
*Lasting*: demand rises 60% and stays. For full retrains, repeated writes to the
same weight are counted each time.

What this supports, and what it does not:

- **The short-history risk did not materialise.** Moirai beats every simple
  method here, so the TinyTimeMixer fallback is not needed.
- **The router works as designed on the big shock.** In all five placements it
  chose the deep repair in the shock month, then LoRA, then nothing, and always
  included all four struck districts (with 2 to 6 others). It raised no alarm on
  the unchanged records.
- **It misses milder shocks.** The lasting 60% rise triggered a repair in only
  two of five placements.
- **The repairs help little.** About 3.5% less error in months 1-3 of the
  temporary shock (better in all five placements), against 16% for a full
  retrain, which changes about 130 times as many weights and is worse than
  Metavyn in months 4-6. In the lasting case the gain is about 1%.
- As with ridge, much of the recovery is free: Moirai reads the recent months
  and adjusts by itself.

**Follow-up on unused records (Jammu & Kashmir HMIS), pass marks set in advance:
failed.** Repairs changed struck-district error by −0.3% (90% interval −2.4% to
+1.9%) over 16 varied planted shocks. A stronger version (rehearsed shocks, plus
weighing repaired against original by recent accuracy) looked better on Tamil
Nadu (−3.4%) but not here (−0.6%, −3.2% to +2.0%), so it is not included. The
severity score flagged the real September 2014 flood (0.92, no alarm in the three
months before), but with only 12 calibration months it read about 1.0 with no
shock planted: the input channel had six calibration points, so its spread was
tiny. Those false alarms mean repairs ran almost every month in the planted runs.
Details: [docs/explained-repair-test.md](docs/explained-repair-test.md).

Caveats: the severity blend was fixed after a first run on this same test
period exposed the flaw above, and is fragile with a short calibration window.
Repair strength was tuned only on earlier months and other districts. One model size,
one random seed. The planted shocks are not evidence about any real disaster.

## What the MVP found (ridge, synthetic data)

### 1. Adaptation does not beat doing nothing

MASE over 8 seeds, holdout = last 40% of each panel. `frozen` is the same model
never updated after training.

| Policy | transient shock | regime change | short history | params written |
| --- | --- | --- | --- | --- |
| `quarterly_full` | **0.9334** (−0.46%) | 0.8963 (−0.22%) | **0.8882** (−0.86%) | 1376 |
| `binary_full` | **0.9334** (−0.46%) | **0.8962** (−0.24%) | 0.8927 (−0.36%) | 968 |
| `always_full` | 0.9338 (−0.41%) | 0.8969 (−0.16%) | 0.8890 (−0.77%) | 4128 |
| `frozen` | 0.9377 | 0.8983 | 0.8959 | 0 |
| `metavyn` | 0.9387 (+0.10%) | 0.9016 (+0.37%) | 0.8936 (−0.26%) | 758 |
| `always_lowrank` | 0.9476 (+1.05%) | 0.9151 (+1.87%) | 0.8977 (+0.20%) | 3648 |
| `croston_sba` | 1.0246 | 1.0131 | 0.9559 | 0 |
| `weighted_moving_average` | 1.1036 | 1.1187 | 1.1069 | 0 |
| `seasonal_naive` | 1.2435 | 1.1587 | 1.1345 | 0 |

Seed standard deviation is 0.017–0.039, so **every adaptive policy is inside
noise of the frozen model.** Full refits are very slightly ahead; every
`always_lowrank` is slightly behind. The severity router's one real win is
cost: it writes 758 parameters against 1376 for quarterly retraining, for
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
| transient shock | 0.88 months | 26% |
| regime change | 0.25 months | 20% |
| short history (6 years) | 2.0 months | 5% |

Detection takes under a month on average when there is enough history to calibrate
against, and degrades to two months on a realistic six-year extract. The
false-alarm rates run well above nominal: severity is a rank against a null
estimated from calibration months and scored in-sample, and later months drift
away from that null as trend accumulates. Thresholds are therefore approximate
false-alarm rates, not exact ones — measure with `backtest.false_alarm_rate`
rather than assuming.

## What this means for the project

1. **Do not build sixteen weeks on "adaptation beats retraining" without first
   reproducing a setting where adaptation beats *anything*.** The cheapest next
   experiment is to find a generator where the oracle gap is large. If an oracle
   refitted on post-change data cannot beat a frozen model, no policy can, and
   the experiment cannot answer the question it was built to answer.
2. **The defensible contribution is cost, not accuracy.** Severity routing
   matched quarterly retraining while writing 55% as many parameters. That is a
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

- The ridge results are synthetic, and the Moirai results use real records of
  pregnancy care only. No real disaster has been shown to move this data, so
  repairs have only been tested on planted shocks.
- Rainfall can be passed in as a panel driver but has not been joined to the
  real records yet. The plan's remaining baselines (ARIMA or ETS, gradient
  boosting, LSTM) are not in the comparison yet either.
- Scenarios were chosen to exercise the loop, not sampled from a realistic
  distribution of disasters.
- Eight seeds is enough to show that differences are inside noise. It is not
  enough to establish a small real difference if one exists.

## Licence

MIT.
