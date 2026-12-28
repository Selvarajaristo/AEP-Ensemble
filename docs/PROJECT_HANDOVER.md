# PROJECT_HANDOVER

## Project
AEP_Ensemble_IEEE

## Current stage
Pre-research execution gate completed locally. Dataset validation, software tests,
and leakage audit passed. Repository hygiene repair performed before scientific
experiment execution.

## Publication
- Full IEEE-style conference article
- Maximum 7 pages
- Empirical-computational
- System route: System 1 only under the approved <=24-hour plan

## Working title
Leakage-Aware Heterogeneous Ensemble Forecasting with Disagreement-Scaled
Conformal Intervals for Appliance Energy Consumption

## Dataset
- UCI Appliances Energy Prediction
- DOI: 10.24432/C5VC8G
- Raw observations: 19,735
- Supervised observations after past-only feature construction: 19,590
- Raw SHA-256: 2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d
- Missing cells: 0
- Duplicate rows: 0
- Duplicate timestamps: 0
- Non-10-minute gaps: 0

## Frozen chronological split
- Train: 10,774
- Validation: 2,938
- Calibration: 2,938
- Test: 2,940
- Test used for model selection: false

## Leakage controls
- rv1 excluded: PASS
- rv2 excluded: PASS
- future target excluded from predictors: PASS
- timestamp excluded from numerical predictors: PASS
- exact future forecasting horizon: PASS
- train before validation: PASS
- validation before calibration: PASS
- calibration before test: PASS
- no future-named features: PASS

## Provenance
- Raw dataset SHA-256: 2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d
- Experiment configuration SHA-256: ce5c501ddcd9930a813777a98ad2c59059e9fb67f885eaf8c2cfefd5f280b5f4
- Pipeline SHA-256: 90ca2b069f729fe25bb171b5eff54cc381213a9709b395843d578a4f38636688
- Leakage audit config SHA-256: ce5c501ddcd9930a813777a98ad2c59059e9fb67f885eaf8c2cfefd5f280b5f4
- Leakage audit pipeline SHA-256: 90ca2b069f729fe25bb171b5eff54cc381213a9709b395843d578a4f38636688
- Pre-repair Git HEAD: e53c31d873d3def341aab00bf7ed3bdf7bef6a3c

## Completed gates
- Format/scope/mode frozen
- Dataset identity externally verified
- Human ETA/compute approval granted
- Official dataset locally acquired
- Dataset validation PASS
- Software validation tests PASS
- Leakage audit PASS
- Raw empirical data Git exclusion PASS
- Test-set selection isolation PASS

## Research execution status
SCIENTIFIC EXPERIMENTS HAVE NOT YET BEEN EXECUTED.

scripts/03_run_experiments.py must remain unexecuted until the final
clean-Git/private-remote provenance gate completes.

## Exact next action
Complete the clean Git commit and private GitHub provenance check.
After GPT audits that output, execute the frozen empirical research runner.

## Empirical research run v1

Status: COMPLETE AND LOCALLY AUDITED

### Source binding
- Source Git commit: c008362aa4a6887ba02f7b24920a2f8671333a80
- Source tag: validated-aep-pipeline-v1
- Raw dataset SHA-256: 2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d
- Configuration SHA-256: ce5c501ddcd9930a813777a98ad2c59059e9fb67f885eaf8c2cfefd5f280b5f4
- Pipeline SHA-256: 90ca2b069f729fe25bb171b5eff54cc381213a9709b395843d578a4f38636688
- Runner Git blob: ed4267d43070b71eff06dd5d1beef94b869736f2
- System: RAJKUMAR
- Research wall seconds: 111.421

### Frozen selection
- Best single model selected using validation MAE only: HistGradientBoosting
- Selected heterogeneous ensemble using validation performance only: WeightedEnsemble
- Test used for selection: false

### Untouched test results
Selected ensemble:
- MAE: 32.29183512343675
- RMSE: 60.673322992119324
- R2: 0.55505663635082

Validation-selected best single:
- MAE: 28.62176050452832
- RMSE: 60.4427866211766
- R2: 0.5584314557410089

### Statistical comparison
Moving-block bootstrap, ensemble minus best-single absolute error:
- Mean difference: 3.6700746189084255
- 95% CI low: 2.4456596001397477
- 95% CI high: 5.072282968312609
- Block length: 144
- Replicates: 2000

### Result provenance
- Result manifest: outputs/research/result_manifest_v1.json
- Result manifest SHA-256: 76cdbf172b3cb68dc3f218b36a1c9ec082bb69d91cf383d237eceec87c272d20
- Point metrics: outputs/tables/point_metrics_v1.csv
- Interval metrics: outputs/tables/interval_metrics_v1.csv
- Figure datapoints: outputs/figures/Figure_Datapoints.xlsx
- Test trace: outputs/figures/Figure_1_TestTrace.png

### Integrity rule
Both equal-weight and weighted-ensemble test results may be reported descriptively,
but the paper must treat only the validation-selected ensemble as the selected
ensemble method. No post-test method switching is permitted.

### Next action
GPT post-run result audit, interpretation, figure completion, literature closure,
and IEEE manuscript drafting.
