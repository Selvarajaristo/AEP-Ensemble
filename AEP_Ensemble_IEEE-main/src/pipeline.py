from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


EXPECTED_COLUMNS = [
    "date", "Appliances", "lights", "T1", "RH_1", "T2", "RH_2", "T3", "RH_3",
    "T4", "RH_4", "T5", "RH_5", "T6", "RH_6", "T7", "RH_7", "T8", "RH_8",
    "T9", "RH_9", "T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility",
    "Tdewpoint", "rv1", "rv2"
]


@dataclass(frozen=True)
class SplitData:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_cal: pd.DataFrame
    y_cal: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    t_train: pd.Series
    t_val: pd.Series
    t_cal: pd.Series
    t_test: pd.Series
    persistence_train: pd.Series
    persistence_val: pd.Series
    persistence_cal: pd.Series
    persistence_test: pd.Series


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_raw_dataset(csv_path: Path, expected_rows: int = 19735) -> dict:
    df = pd.read_csv(csv_path)
    report: dict = {
        "path": str(csv_path),
        "sha256": sha256_file(csv_path),
        "bytes": csv_path.stat().st_size,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "column_count": int(df.shape[1]),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }

    missing_columns = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra_columns = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    report["missing_expected_columns"] = missing_columns
    report["extra_columns"] = extra_columns

    if len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, found {len(df)}")
    if missing_columns:
        raise ValueError(f"Missing expected columns: {missing_columns}")

    ts = pd.to_datetime(df["date"], errors="raise")
    report["timestamp_min"] = ts.min().isoformat()
    report["timestamp_max"] = ts.max().isoformat()
    report["duplicate_timestamps"] = int(ts.duplicated().sum())
    sorted_ts = ts.sort_values().reset_index(drop=True)
    diffs = sorted_ts.diff().dropna()
    report["non_10_minute_gaps"] = int((diffs != pd.Timedelta(minutes=10)).sum())
    report["strictly_increasing_in_file"] = bool(ts.is_monotonic_increasing)

    for c in ["Appliances", "lights", "rv1", "rv2"]:
        report[f"{c}_min"] = float(df[c].min())
        report[f"{c}_max"] = float(df[c].max())

    report["status"] = "PASS"
    return report


def build_supervised_frame(df: pd.DataFrame, cfg: Mapping) -> Tuple[pd.DataFrame, List[str]]:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="raise")
    out = out.sort_values("date", kind="stable").reset_index(drop=True)

    horizon = int(cfg["forecast"]["horizon_steps"])
    out["target"] = out["Appliances"].shift(-horizon)
    out["persistence"] = out["Appliances"]

    # Calendar features are derived from time t only.
    minute_of_day = out["date"].dt.hour * 60 + out["date"].dt.minute
    dow = out["date"].dt.dayofweek
    out["tod_sin"] = np.sin(2 * np.pi * minute_of_day / 1440.0)
    out["tod_cos"] = np.cos(2 * np.pi * minute_of_day / 1440.0)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    out["weekend"] = (dow >= 5).astype(int)

    lags = list(cfg["feature_engineering"]["appliance_lags"])
    for lag in lags:
        out[f"Appliances_lag_{lag}"] = out["Appliances"].shift(lag)

    for w in cfg["feature_engineering"]["rolling_windows"]:
        # Includes the current observed appliance value at time t and earlier values only.
        out[f"Appliances_rollmean_{w}"] = out["Appliances"].rolling(window=w, min_periods=w).mean()
        out[f"Appliances_rollstd_{w}"] = out["Appliances"].rolling(window=w, min_periods=w).std(ddof=0)

    excluded = {"date", "target", "persistence", "rv1", "rv2"}
    if not cfg["feature_engineering"].get("include_current_appliances", True):
        excluded.add("Appliances")

    feature_cols = [c for c in out.columns if c not in excluded]
    required_cols = feature_cols + ["target", "persistence", "date"]
    out = out.dropna(subset=required_cols).reset_index(drop=True)

    return out, feature_cols


def chronological_split(frame: pd.DataFrame, features: Sequence[str], cfg: Mapping) -> SplitData:
    n = len(frame)
    fracs = cfg["splits"]
    train_end = int(math.floor(n * float(fracs["train"])))
    val_end = train_end + int(math.floor(n * float(fracs["validation"])))
    cal_end = val_end + int(math.floor(n * float(fracs["calibration"])))

    if not (0 < train_end < val_end < cal_end < n):
        raise ValueError("Invalid chronological split boundaries")

    train = frame.iloc[:train_end].copy()
    val = frame.iloc[train_end:val_end].copy()
    cal = frame.iloc[val_end:cal_end].copy()
    test = frame.iloc[cal_end:].copy()

    # Fail closed on chronology.
    if not (train["date"].max() < val["date"].min() < cal["date"].min() < test["date"].min()):
        raise ValueError("Chronological split overlap or ordering failure")

    return SplitData(
        X_train=train[list(features)], y_train=train["target"],
        X_val=val[list(features)], y_val=val["target"],
        X_cal=cal[list(features)], y_cal=cal["target"],
        X_test=test[list(features)], y_test=test["target"],
        t_train=train["date"], t_val=val["date"], t_cal=cal["date"], t_test=test["date"],
        persistence_train=train["persistence"], persistence_val=val["persistence"],
        persistence_cal=cal["persistence"], persistence_test=test["persistence"],
    )


def candidate_models(seed: int, n_jobs: int) -> Dict[str, List[object]]:
    return {
        "Ridge": [
            Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=a))])
            for a in [0.1, 1.0, 10.0, 100.0]
        ],
        "RandomForest": [
            RandomForestRegressor(
                n_estimators=300, random_state=seed, n_jobs=n_jobs,
                max_features=mf, min_samples_leaf=leaf
            )
            for mf in ["sqrt", 0.7] for leaf in [1, 3]
        ],
        "ExtraTrees": [
            ExtraTreesRegressor(
                n_estimators=300, random_state=seed, n_jobs=n_jobs,
                max_features=mf, min_samples_leaf=leaf
            )
            for mf in ["sqrt", 0.7] for leaf in [1, 3]
        ],
        "HistGradientBoosting": [
            HistGradientBoostingRegressor(
                learning_rate=lr, max_leaf_nodes=leaves,
                l2_regularization=l2, random_state=seed, max_iter=300
            )
            for lr in [0.05, 0.1] for leaves in [15, 31] for l2 in [0.0, 1.0]
        ],
    }


def regression_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> dict:
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    return {
        "MAE": float(mean_absolute_error(y_true_arr, y_pred_arr)),
        "RMSE": float(mean_squared_error(y_true_arr, y_pred_arr) ** 0.5),
        "R2": float(r2_score(y_true_arr, y_pred_arr)),
    }


def tune_on_validation(split: SplitData, seed: int, n_jobs: int) -> Tuple[dict, dict]:
    selected = {}
    validation = {}
    for name, candidates in candidate_models(seed, n_jobs).items():
        best_mae = float("inf")
        best_model = None
        best_index = None
        best_metrics = None
        for idx, model in enumerate(candidates):
            fitted = clone(model).fit(split.X_train, split.y_train)
            pred = fitted.predict(split.X_val)
            metrics = regression_metrics(split.y_val, pred)
            if metrics["MAE"] < best_mae:
                best_mae = metrics["MAE"]
                best_model = clone(model)
                best_index = idx
                best_metrics = metrics
        selected[name] = best_model
        validation[name] = {"candidate_index": int(best_index), **best_metrics}
    return selected, validation


def fit_frozen_models(selected: Mapping[str, object], split: SplitData) -> Dict[str, object]:
    X_fit = pd.concat([split.X_train, split.X_val], axis=0)
    y_fit = pd.concat([split.y_train, split.y_val], axis=0)
    return {name: clone(model).fit(X_fit, y_fit) for name, model in selected.items()}


def prediction_matrix(models: Mapping[str, object], X: pd.DataFrame) -> Tuple[List[str], np.ndarray]:
    names = list(models.keys())
    mat = np.column_stack([models[n].predict(X) for n in names])
    return names, mat


def validation_ensemble_weights(validation_metrics: Mapping[str, Mapping[str, float]], names: Sequence[str]) -> np.ndarray:
    maes = np.array([float(validation_metrics[n]["MAE"]) for n in names], dtype=float)
    inv = 1.0 / np.maximum(maes, 1e-12)
    return inv / inv.sum()


def conformal_quantile(scores: Sequence[float], coverage: float) -> float:
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    if n == 0:
        raise ValueError("No calibration scores")
    rank = int(math.ceil((n + 1) * coverage))
    rank = min(max(rank, 1), n)
    return float(s[rank - 1])


def interval_metrics(y: Sequence[float], lower: Sequence[float], upper: Sequence[float], alpha: float) -> dict:
    y = np.asarray(y, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    width = hi - lo
    covered = (y >= lo) & (y <= hi)
    score = width.copy()
    below = y < lo
    above = y > hi
    score[below] += (2.0 / alpha) * (lo[below] - y[below])
    score[above] += (2.0 / alpha) * (y[above] - hi[above])
    return {
        "coverage": float(np.mean(covered)),
        "mean_width": float(np.mean(width)),
        "interval_score": float(np.mean(score)),
    }


def moving_block_bootstrap_mae_difference(
    y_true: Sequence[float], pred_a: Sequence[float], pred_b: Sequence[float],
    block_length: int, repetitions: int, seed: int, confidence: float = 0.95
) -> dict:
    y = np.asarray(y_true, dtype=float)
    a = np.asarray(pred_a, dtype=float)
    b = np.asarray(pred_b, dtype=float)
    d = np.abs(y - a) - np.abs(y - b)  # negative => A lower error than B
    n = len(d)
    if block_length <= 0 or block_length > n:
        raise ValueError("Invalid block length")
    starts = np.arange(0, n - block_length + 1)
    blocks_needed = int(math.ceil(n / block_length))
    rng = np.random.default_rng(seed)
    boot = np.empty(repetitions, dtype=float)
    for r in range(repetitions):
        chosen = rng.choice(starts, size=blocks_needed, replace=True)
        sample = np.concatenate([d[s:s + block_length] for s in chosen])[:n]
        boot[r] = sample.mean()
    tail = (1.0 - confidence) / 2.0
    return {
        "mean_mae_difference_A_minus_B": float(d.mean()),
        "ci_low": float(np.quantile(boot, tail)),
        "ci_high": float(np.quantile(boot, 1.0 - tail)),
        "confidence": float(confidence),
        "block_length": int(block_length),
        "repetitions": int(repetitions),
    }
