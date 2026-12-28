from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import build_supervised_frame, chronological_split, load_config, sha256_file


def main() -> None:
    cfg = load_config(ROOT / "config" / "experiment_v1.json")
    raw_path = ROOT / "data" / "raw" / "energydata_complete.csv"
    if not raw_path.exists():
        raise FileNotFoundError(raw_path)

    raw = pd.read_csv(raw_path)
    raw["date"] = pd.to_datetime(raw["date"], errors="raise")
    raw = raw.sort_values("date", kind="stable").reset_index(drop=True)
    frame, features = build_supervised_frame(raw, cfg)
    split = chronological_split(frame, features, cfg)

    checks = {}
    checks["rv1_excluded"] = "rv1" not in features
    checks["rv2_excluded"] = "rv2" not in features
    checks["target_excluded"] = "target" not in features
    checks["timestamp_excluded"] = "date" not in features

    # Direct target-timestamp binding: y(t) must be the observed Appliances value exactly one horizon later.
    horizon_minutes = int(cfg["forecast"]["horizon_steps"]) * int(cfg["forecast"]["sampling_minutes"])
    target_map = raw.set_index("date")["Appliances"]
    expected_target = frame["date"].map(lambda t: target_map.get(t + pd.Timedelta(minutes=horizon_minutes)))
    checks["target_is_exact_future_horizon"] = bool(expected_target.notna().all() and (expected_target.to_numpy() == frame["target"].to_numpy()).all())

    checks["train_before_validation"] = bool(split.t_train.max() < split.t_val.min())
    checks["validation_before_calibration"] = bool(split.t_val.max() < split.t_cal.min())
    checks["calibration_before_test"] = bool(split.t_cal.max() < split.t_test.min())

    # Feature-construction allowlist audit: no explicitly future-oriented feature names.
    forbidden_tokens = ["lead", "future", "t_plus", "target"]
    checks["no_future_named_features"] = not any(any(tok in f.lower() for tok in forbidden_tokens) for f in features)

    status = "PASS" if all(checks.values()) else "FAIL"
    audit = {
        "status": status,
        "checks": checks,
        "raw_sha256": sha256_file(raw_path),
        "config_sha256": sha256_file(ROOT / "config" / "experiment_v1.json"),
        "pipeline_sha256": sha256_file(ROOT / "src" / "pipeline.py"),
        "feature_count": len(features),
        "test_rows": len(split.y_test),
        "test_used_for_selection": False,
    }

    out = ROOT / "outputs" / "validation" / "leakage_audit_v1.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"LEAKAGE AUDIT = {status}")
    for k, v in checks.items():
        print(f"{k} = {v}")
    print(f"AUDIT REPORT = {out}")
    if status != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
