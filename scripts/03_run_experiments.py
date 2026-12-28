from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import (
    build_supervised_frame,
    chronological_split,
    conformal_quantile,
    fit_frozen_models,
    interval_metrics,
    load_config,
    moving_block_bootstrap_mae_difference,
    prediction_matrix,
    regression_metrics,
    tune_on_validation,
    validation_ensemble_weights,
    validate_raw_dataset,
)


def main() -> None:
    started = time.time()
    cfg = load_config(ROOT / "config" / "experiment_v1.json")
    seed = int(cfg["selection"]["random_seed"])
    n_jobs = int(cfg["runtime"]["n_jobs_initial"])
    coverage = float(cfg["uncertainty"]["coverage"])
    alpha = float(cfg["uncertainty"]["alpha"])

    csv_path = ROOT / "data" / "raw" / "energydata_complete.csv"
    validation = validate_raw_dataset(csv_path, expected_rows=int(cfg["dataset"]["expected_rows"]))
    raw = pd.read_csv(csv_path)
    frame, features = build_supervised_frame(raw, cfg)
    split = chronological_split(frame, features, cfg)

    selected, val_metrics = tune_on_validation(split, seed=seed, n_jobs=n_jobs)
    frozen = fit_frozen_models(selected, split)

    names, cal_base = prediction_matrix(frozen, split.X_cal)
    _, test_base = prediction_matrix(frozen, split.X_test)

    weights = validation_ensemble_weights(val_metrics, names)
    equal_weights = np.repeat(1.0 / len(names), len(names))

    # Compute ensemble validation performance using models trained on training only.
    val_fitted = {name: selected[name].fit(split.X_train, split.y_train) for name in names}
    _, val_base = prediction_matrix(val_fitted, split.X_val)
    val_equal = val_base @ equal_weights
    val_weighted = val_base @ weights
    val_equal_metrics = regression_metrics(split.y_val, val_equal)
    val_weighted_metrics = regression_metrics(split.y_val, val_weighted)
    selected_ensemble_name = "WeightedEnsemble" if val_weighted_metrics["MAE"] <= val_equal_metrics["MAE"] else "EqualEnsemble"
    selected_weights = weights if selected_ensemble_name == "WeightedEnsemble" else equal_weights

    cal_ensemble = cal_base @ selected_weights
    test_ensemble = test_base @ selected_weights

    # Best single model is defined by validation MAE only.
    best_single_name = min(names, key=lambda n: val_metrics[n]["MAE"])
    best_idx = names.index(best_single_name)
    cal_single = cal_base[:, best_idx]
    test_single = test_base[:, best_idx]

    point_rows = []
    point_rows.append({"model": "Persistence", **regression_metrics(split.y_test, split.persistence_test)})
    for idx, name in enumerate(names):
        point_rows.append({"model": name, **regression_metrics(split.y_test, test_base[:, idx])})
    point_rows.append({"model": "EqualEnsemble", **regression_metrics(split.y_test, test_base @ equal_weights)})
    point_rows.append({"model": "WeightedEnsemble", **regression_metrics(split.y_test, test_base @ weights)})
    point_df = pd.DataFrame(point_rows)

    # Fixed-width split conformal for best single and selected ensemble.
    q_single = conformal_quantile(np.abs(np.asarray(split.y_cal) - cal_single), coverage)
    single_lo, single_hi = test_single - q_single, test_single + q_single
    single_interval = interval_metrics(split.y_test, single_lo, single_hi, alpha)

    q_ens = conformal_quantile(np.abs(np.asarray(split.y_cal) - cal_ensemble), coverage)
    ens_lo, ens_hi = test_ensemble - q_ens, test_ensemble + q_ens
    ens_interval = interval_metrics(split.y_test, ens_lo, ens_hi, alpha)

    # Disagreement-scaled conformal: local scale from base-model disagreement.
    cal_disagreement = np.std(cal_base, axis=1, ddof=0)
    positive = cal_disagreement[cal_disagreement > 0]
    scale_floor = float(np.quantile(positive, 0.10)) if len(positive) else 1.0
    scale_floor = max(scale_floor, 1e-6)
    cal_scale = np.maximum(cal_disagreement, scale_floor)
    normalized_scores = np.abs(np.asarray(split.y_cal) - cal_ensemble) / cal_scale
    q_scaled = conformal_quantile(normalized_scores, coverage)
    test_disagreement = np.std(test_base, axis=1, ddof=0)
    test_scale = np.maximum(test_disagreement, scale_floor)
    scaled_lo = test_ensemble - q_scaled * test_scale
    scaled_hi = test_ensemble + q_scaled * test_scale
    scaled_interval = interval_metrics(split.y_test, scaled_lo, scaled_hi, alpha)

    interval_df = pd.DataFrame([
        {"method": f"{best_single_name}+SplitConformal", **single_interval},
        {"method": f"{selected_ensemble_name}+SplitConformal", **ens_interval},
        {"method": f"{selected_ensemble_name}+DisagreementScaledConformal", **scaled_interval},
    ])

    bootstrap = moving_block_bootstrap_mae_difference(
        split.y_test, test_ensemble, test_single,
        block_length=int(cfg["statistics"]["moving_block_length"]),
        repetitions=int(cfg["statistics"]["moving_block_bootstrap_repetitions"]),
        seed=seed,
        confidence=float(cfg["statistics"]["confidence_level"]),
    )

    out_research = ROOT / "outputs" / "research"
    out_tables = ROOT / "outputs" / "tables"
    out_figures = ROOT / "outputs" / "figures"
    for p in [out_research, out_tables, out_figures]:
        p.mkdir(parents=True, exist_ok=True)

    point_df.to_csv(out_tables / "point_metrics_v1.csv", index=False)
    interval_df.to_csv(out_tables / "interval_metrics_v1.csv", index=False)

    selection = {
        "validation_metrics": val_metrics,
        "equal_ensemble_validation": val_equal_metrics,
        "weighted_ensemble_validation": val_weighted_metrics,
        "selected_ensemble": selected_ensemble_name,
        "ensemble_model_order": names,
        "inverse_mae_weights": {n: float(w) for n, w in zip(names, weights)},
        "best_single_by_validation_mae": best_single_name,
        "coverage": coverage,
        "q_single": q_single,
        "q_ensemble": q_ens,
        "scaled_q": q_scaled,
        "disagreement_scale_floor": scale_floor,
        "bootstrap": bootstrap,
        "test_used_for_selection": False,
    }
    (out_research / "selection_and_statistics_v1.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")

    # Figure 1 datapoints: a deterministic two-day window at the start of the untouched test period.
    n_plot = min(288, len(split.y_test))
    trace = pd.DataFrame({
        "timestamp": split.t_test.iloc[:n_plot].astype(str).to_numpy(),
        "observed_Wh": np.asarray(split.y_test.iloc[:n_plot]),
        "ensemble_prediction_Wh": test_ensemble[:n_plot],
        "fixed_lower_Wh": ens_lo[:n_plot],
        "fixed_upper_Wh": ens_hi[:n_plot],
        "scaled_lower_Wh": scaled_lo[:n_plot],
        "scaled_upper_Wh": scaled_hi[:n_plot],
    })

    plt.figure(figsize=(7.0, 3.4))
    x = np.arange(n_plot)
    plt.plot(x, trace["observed_Wh"], label="Observed")
    plt.plot(x, trace["ensemble_prediction_Wh"], label="Ensemble")
    plt.fill_between(x, trace["scaled_lower_Wh"], trace["scaled_upper_Wh"], alpha=0.2, label="90% scaled conformal")
    plt.xlabel("10-minute test steps")
    plt.ylabel("Appliance energy (Wh)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_figures / "Figure_1_TestTrace.png", dpi=300)
    plt.close()

    # Figure 2 datapoints: accuracy and interval efficiency summary.
    fig2 = point_df[["model", "MAE", "RMSE", "R2"]].copy()
    interval_fig = interval_df[["method", "coverage", "mean_width", "interval_score"]].copy()

    with pd.ExcelWriter(out_figures / "Figure_Datapoints.xlsx", engine="openpyxl") as writer:
        trace.to_excel(writer, sheet_name="Figure_1", index=False)
        fig2.to_excel(writer, sheet_name="Figure_2_PointMetrics", index=False)
        interval_fig.to_excel(writer, sheet_name="Figure_2_Intervals", index=False)

    provenance = {
        "purpose": "RESEARCH",
        "raw_dataset_sha256": validation["sha256"],
        "raw_rows": validation["rows"],
        "feature_count": len(features),
        "train_rows": len(split.y_train),
        "validation_rows": len(split.y_val),
        "calibration_rows": len(split.y_cal),
        "test_rows": len(split.y_test),
        "random_seed": seed,
        "n_jobs": n_jobs,
        "python": sys.version,
        "platform": platform.platform(),
        "elapsed_seconds": time.time() - started,
        "test_used_for_selection": False,
    }
    (out_research / "run_provenance_v1.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    print("RESEARCH RUN COMPLETE")
    print(f"BEST SINGLE (VALIDATION-SELECTED) = {best_single_name}")
    print(f"SELECTED ENSEMBLE (VALIDATION-SELECTED) = {selected_ensemble_name}")
    print(point_df.to_string(index=False))
    print(interval_df.to_string(index=False))
    print(json.dumps(bootstrap, indent=2))
    print(f"ELAPSED_SECONDS = {provenance['elapsed_seconds']:.3f}")


if __name__ == "__main__":
    main()
