from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import build_supervised_frame, chronological_split, load_config, validate_raw_dataset


def main() -> None:
    cfg = load_config(ROOT / "config" / "experiment_v1.json")
    csv_path = ROOT / "data" / "raw" / "energydata_complete.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing raw dataset: {csv_path}")

    validation = validate_raw_dataset(csv_path, expected_rows=int(cfg["dataset"]["expected_rows"]))
    raw = pd.read_csv(csv_path)
    frame, features = build_supervised_frame(raw, cfg)
    split = chronological_split(frame, features, cfg)

    split_report = {
        "supervised_rows": int(len(frame)),
        "feature_count": int(len(features)),
        "features": features,
        "train_rows": int(len(split.y_train)),
        "validation_rows": int(len(split.y_val)),
        "calibration_rows": int(len(split.y_cal)),
        "test_rows": int(len(split.y_test)),
        "train_start": split.t_train.min().isoformat(),
        "train_end": split.t_train.max().isoformat(),
        "validation_start": split.t_val.min().isoformat(),
        "validation_end": split.t_val.max().isoformat(),
        "calibration_start": split.t_cal.min().isoformat(),
        "calibration_end": split.t_cal.max().isoformat(),
        "test_start": split.t_test.min().isoformat(),
        "test_end": split.t_test.max().isoformat(),
        "test_touched_for_selection": False,
    }

    runtime = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }

    out = {"dataset_validation": validation, "split_validation": split_report, "runtime": runtime, "status": "PASS"}
    out_path = ROOT / "outputs" / "validation" / "dataset_validation_v1.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("DATASET SUITABILITY = PASS")
    print(f"RAW SHA256 = {validation['sha256']}")
    print(f"RAW ROWS = {validation['rows']}")
    print(f"SUPERVISED ROWS = {split_report['supervised_rows']}")
    print(f"FEATURE COUNT = {split_report['feature_count']}")
    print(f"SPLITS = train {split_report['train_rows']} | val {split_report['validation_rows']} | cal {split_report['calibration_rows']} | test {split_report['test_rows']}")
    print(f"VALIDATION REPORT = {out_path}")


if __name__ == "__main__":
    main()
