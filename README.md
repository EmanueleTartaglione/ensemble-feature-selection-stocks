# Does Ensemble Feature Selection Improve Stock-Return Prediction?

An empirical study on S&P 500 equities. The project asks a single, focused
question:

> Does **ensemble feature selection** improve the out-of-sample prediction of
> cross-sectional stock-return direction, relative to using all features or any
> single selection method?

## Design in one paragraph

We engineer ~28 scale-free technical and statistical features for a universe of
large-cap US equities, and define a **cross-sectional, market-neutral** target:
will a stock beat the universe's median forward 21-day return? We then run a
**walk-forward** experiment in which a **single fixed classifier (XGBoost)** is
trained on the features chosen by five competing selection schemes — *all
features*, *univariate filter*, *lasso*, *random-forest importance*, and an
*ensemble* that rank-aggregates lasso stability, RF importance and the
univariate filter. Because the classifier is identical everywhere, any
difference in out-of-sample AUC / accuracy / F1 / MCC is attributable to the
feature-selection method alone.

## Why this is methodologically honest

- **Look-ahead control.** An `EMBARGO` equal to the prediction horizon is
  enforced between each training set and its test date, so overlapping label
  windows cannot leak future information.
- **Survivorship bias.** The universe is defined at the *start* of the sample
  (not today) and deliberately seeded with names that subsequently
  underperformed. More importantly, the headline question is a *within-sample
  comparison of methods on identical data*, so residual bias inflates every
  method equally and does not change the verdict. The dollar-returns backtest is
  a clearly-labelled secondary, descriptive check only.
- **Fixed classifier.** Selection is the only moving part.

## Repository layout

```
R/
  00_config.R            parameters, universe, fixed-classifier settings
  01_data.R              Yahoo Finance download + cache
  02_features.R          feature engineering + cross-sectional label
  03_feature_selection.R the five selection methods
  04_experiment.R        walk-forward, embargoed, fixed-classifier loop
  05_evaluate.R          metrics, paired significance tests, economic check
  06_plots.R             figures
  07_sanity.R            in-sample vs out-of-sample control (is the null real?)
  run_quick.R            fast smoke test on a small universe
  run_full.R             full experiment; writes tables + figures to output/
output/                  results (CSV tables, figures, serialized objects)
paper/                   short write-up (paper.tex -> paper.pdf)
```

## Headline finding

On 93 large-cap US equities over 2018–2025, **ensemble feature selection did not
improve out-of-sample prediction** of cross-sectional return direction. No
method's AUC was distinguishable from random (all within ±0.014 of 0.5), the
ensemble was marginally the *weakest*, and no paired test was significant
(all *p* > 0.13). An in-sample control (mean AUC 0.72 in-sample vs 0.51 out of
sample) confirms this is a genuine negative result — overfitting without a
generalisable edge — not a broken pipeline. See [`paper/paper.pdf`](paper/paper.pdf).

## Reproducing

```bash
Rscript R/run_quick.R   # ~minutes, validates the pipeline
Rscript R/run_full.R    # full experiment; populates output/
```

Requires R (>= 4.1) with `quantmod, TTR, xts, randomForest, xgboost, glmnet,
pROC, data.table, dplyr, tidyr, ggplot2, gridExtra, scales`. Missing packages
are installed automatically on first run.

## Limitations

This is a research exercise, not investment advice or a tradeable strategy. The
economic backtest ignores transaction costs, borrow, capacity and the residual
survivorship bias in the universe, and is reported for illustration only.
