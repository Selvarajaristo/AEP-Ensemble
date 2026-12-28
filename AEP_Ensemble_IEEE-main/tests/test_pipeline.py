from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import build_supervised_frame, chronological_split, conformal_quantile, interval_metrics, load_config


def synthetic_fixture(n: int = 500) -> pd.DataFrame:
    # SOFTWARE_VALIDATION_ONLY synthetic fixture; never used as empirical evidence.
    rng = np.random.default_rng(123)
    dates = pd.date_range("2020-01-01", periods=n, freq="10min")
    data = {
        "date": dates.astype(str),
        "Appliances": 100 + 20 * np.sin(np.arange(n) / 20) + rng.normal(0, 3, n),
        "lights": rng.integers(0, 50, n),
    }
    for i in range(1, 10):
        data[f"T{i}"] = 20 + rng.normal(0, 1, n)
        data[f"RH_{i}"] = 40 + rng.normal(0, 3, n)
    data.update({
        "T_out": 10 + rng.normal(0, 3, n),
        "Press_mm_hg": 750 + rng.normal(0, 3, n),
        "RH_out": 70 + rng.normal(0, 5, n),
        "Windspeed": np.abs(rng.normal(4, 1, n)),
        "Visibility": 40 + rng.normal(0, 2, n),
        "Tdewpoint": 5 + rng.normal(0, 2, n),
        "rv1": rng.uniform(0, 50, n),
        "rv2": rng.uniform(0, 50, n),
    })
    return pd.DataFrame(data)


def test_feature_engineering_excludes_random_variables_and_future_target():
    cfg = load_config(ROOT / "config" / "experiment_v1.json")
    frame, features = build_supervised_frame(synthetic_fixture(), cfg)
    assert "rv1" not in features
    assert "rv2" not in features
    assert "target" not in features
    assert "date" not in features
    assert frame["target"].notna().all()


def test_chronological_split_is_disjoint_and_ordered():
    cfg = load_config(ROOT / "config" / "experiment_v1.json")
    frame, features = build_supervised_frame(synthetic_fixture(), cfg)
    s = chronological_split(frame, features, cfg)
    assert s.t_train.max() < s.t_val.min()
    assert s.t_val.max() < s.t_cal.min()
    assert s.t_cal.max() < s.t_test.min()
    assert len(s.y_train) + len(s.y_val) + len(s.y_cal) + len(s.y_test) == len(frame)


def test_conformal_quantile_is_finite_and_interval_metrics_work():
    q = conformal_quantile([1, 2, 3, 4, 5], coverage=0.8)
    assert np.isfinite(q)
    m = interval_metrics([2, 3], [1, 2], [3, 4], alpha=0.1)
    assert m["coverage"] == pytest.approx(1.0)
    assert m["mean_width"] == pytest.approx(2.0)
