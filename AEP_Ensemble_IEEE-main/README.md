# AEP_Ensemble_IEEE

Reproducible empirical pipeline for a 7-page IEEE-style conference study of heterogeneous ensemble forecasting and calibrated uncertainty on the UCI Appliances Energy Prediction dataset.

## Execution order
1. Put the original UCI `energydata_complete.csv` in `data/raw/`.
2. Run `python scripts/01_validate_and_prepare.py`.
3. Run `pytest -q`.
4. Run `python scripts/02_leakage_audit.py`.
5. Inspect validation/audit output and Git provenance before any research experiment.
6. Only after the research-execution gates pass, run `python scripts/03_run_experiments.py`.

Do not treat software-validation outputs as manuscript results.
