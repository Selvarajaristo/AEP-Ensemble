# Research Specification v1 — AEP Heterogeneous Ensemble Study

## Frozen publication constraints
- Format: full IEEE-style conference article.
- Hard manuscript limit: 7 pages unless the selected conference's official rules supersede it.
- Scientific mode: empirical-computational.
- Completion target: <=24 wall-clock hours on System 1 unless a verified re-estimate requires otherwise.

## Working title
**Leakage-Aware Heterogeneous Ensemble Forecasting with Disagreement-Scaled Conformal Intervals for Appliance Energy Consumption**

## Dataset
- UCI Appliances Energy Prediction, ID 374.
- DOI: 10.24432/C5VC8G.
- Expected raw rows: 19,735.
- Sampling interval: 10 minutes.
- Primary outcome: appliance energy use in Wh.
- `rv1` and `rv2` are excluded from predictive features because the dataset documentation describes them as random variables.

## Prediction task
Predict appliance energy at t+10 minutes using information available at time t or earlier. No future covariates may be used.

## Frozen chronological split
After deterministic lag/rolling feature construction and removal of rows made unavailable by those operations:
- 55% training
- 15% validation
- 15% conformal calibration
- 15% final untouched test

The test segment must not be used for feature selection, hyperparameter selection, ensemble weighting, interval calibration, or model choice.

## Candidate point forecasters
1. Persistence baseline.
2. Ridge regression.
3. Random Forest.
4. Extra Trees.
5. Histogram Gradient Boosting.

Hyperparameter search is bounded and validation-only.

## Heterogeneous ensembles
- Equal-weight mean of the four learned model forecasts.
- Inverse-validation-MAE weighted mean.

Ensemble weights are computed from validation performance only and then frozen.

## Uncertainty quantification
At 90% nominal coverage:
1. Standard split conformal interval for the best single learned model.
2. Standard split conformal interval for the selected heterogeneous ensemble.
3. Disagreement-scaled conformal interval for the selected ensemble, where the calibration score is absolute residual divided by a strictly positive scale derived from cross-model forecast disagreement.

The disagreement-scaled method is treated as an empirical comparator, not as a claim of new conformal theory.

## Metrics
Point forecasts: MAE, RMSE, R^2.
Intervals: empirical coverage, mean prediction-interval width, and interval score.

## Statistical comparison
Paired moving-block bootstrap on the untouched test sequence for the difference in absolute error between the selected ensemble and the best single model. Default block length = 144 observations (one day), 2,000 replicates, 95% CI.

## Primary research question
Under strict chronological evaluation, does a heterogeneous ensemble provide a better forecast-error / calibrated-interval-efficiency trade-off than its constituent models for 10-minute-ahead appliance energy forecasting?

## Secondary research question
Does ensemble forecast disagreement provide useful local scaling for conformal intervals compared with a constant-width split-conformal interval at the same nominal coverage?

## Integrity constraints
- Raw data remain immutable.
- Synthetic data are allowed only for software tests.
- No test-set result may alter the frozen methods.
- Negative/null ensemble findings remain valid.
