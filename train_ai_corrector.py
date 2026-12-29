#!/usr/bin/env python3
"""
Build and train a LightGBM model for the AV AI Corrector.

Input:
  data/av_runtime_raw.jsonl

Outputs:
  data/ai_corrector_training.csv
  models/lightgbm_ai_corrector.txt
  models/lightgbm_ai_corrector_metadata.json
  models/lightgbm_ai_corrector_metrics.json

Target:
  Absolute speed-tracking error 0.5 s after the current vehicle-state sample,
  measured against the latest safety-approved target speed available at the
  current sample time.

This script uses payload timestamps (not collector arrival timestamps), performs
causal as-of joins for current inputs, and uses a chronological train/test split.
It does not modify any ROS 2 source modules.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
RAW_PATH = ROOT / "data" / "av_runtime_raw.jsonl"
CSV_PATH = ROOT / "data" / "ai_corrector_training.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "lightgbm_ai_corrector.txt"
VECTORIZER_PATH = MODEL_DIR / "lightgbm_ai_corrector_vectorizer.joblib"
METADATA_PATH = MODEL_DIR / "lightgbm_ai_corrector_metadata.json"
METRICS_PATH = MODEL_DIR / "lightgbm_ai_corrector_metrics.json"

HORIZON_SEC = 0.5
MAX_ASOF_AGE_SEC = 0.75
FUTURE_TOLERANCE_SEC = 0.20
TEST_FRACTION = 0.20
MIN_ROWS = 80

TOPICS = {
    "vehicle": "/vehicle/state",
    "planner": "/decision/planner_intent",
    "safe": "/decision/safe_motion",
    "uncertainty": "/perception/uncertainty",
    "feedback": "/decision/execution_feedback",
}


def finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def payload_time(record: dict) -> float | None:
    payload = record.get("payload") or {}
    return finite_number(payload.get("timestamp")) or finite_number(
        record.get("collector_timestamp_sec")
    )


def load_records():
    streams: dict[str, list[tuple[float, dict]]] = defaultdict(list)
    malformed = 0
    total = 0
    with RAW_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            total += 1
            try:
                rec = json.loads(line)
                topic = rec.get("topic")
                t = payload_time(rec)
                if topic in TOPICS.values() and t is not None:
                    streams[topic].append((t, rec.get("payload") or {}))
            except (json.JSONDecodeError, TypeError):
                malformed += 1

    for topic in streams:
        streams[topic].sort(key=lambda item: item[0])
    print(f"Read {total} lines; malformed={malformed}")
    for topic in TOPICS.values():
        print(f"  {topic}: {len(streams.get(topic, []))}")
    return streams


def latest_at_or_before(stream, times, t):
    idx = bisect_right(times, t) - 1
    if idx < 0:
        return None
    sample_t, payload = stream[idx]
    if t - sample_t > MAX_ASOF_AGE_SEC:
        return None
    return sample_t, payload


def nearest_future_vehicle(vehicle_stream, vehicle_times, target_t):
    idx = bisect_right(vehicle_times, target_t)
    candidates = []
    if idx < len(vehicle_stream):
        candidates.append(vehicle_stream[idx])
    if idx > 0:
        candidates.append(vehicle_stream[idx - 1])
    if not candidates:
        return None
    sample = min(candidates, key=lambda item: abs(item[0] - target_t))
    if abs(sample[0] - target_t) > FUTURE_TOLERANCE_SEC:
        return None
    return sample


def build_feature_rows(streams):
    vehicle = streams.get(TOPICS["vehicle"], [])
    planner = streams.get(TOPICS["planner"], [])
    safe = streams.get(TOPICS["safe"], [])
    uncertainty = streams.get(TOPICS["uncertainty"], [])

    if len(vehicle) < 2 or not safe:
        raise RuntimeError("Need vehicle-state and safe-motion records to create labels.")

    planner_times = [x[0] for x in planner]
    safe_times = [x[0] for x in safe]
    uncertainty_times = [x[0] for x in uncertainty]
    vehicle_times = [x[0] for x in vehicle]

    rows = []
    dropped = defaultdict(int)

    for current_t, current in vehicle:
        future = nearest_future_vehicle(
            vehicle, vehicle_times, current_t + HORIZON_SEC
        )
        if future is None:
            dropped["no_future_vehicle_sample"] += 1
            continue

        safe_item = latest_at_or_before(safe, safe_times, current_t)
        if safe_item is None:
            dropped["no_recent_safe_motion"] += 1
            continue
        _, safe_p = safe_item

        approved_speed = finite_number(safe_p.get("target_speed"))
        if approved_speed is None:
            dropped["missing_approved_speed"] += 1
            continue

        planner_item = latest_at_or_before(planner, planner_times, current_t)
        uncertainty_item = latest_at_or_before(
            uncertainty, uncertainty_times, current_t
        )
        planner_p = planner_item[1] if planner_item else {}
        uncertainty_p = uncertainty_item[1] if uncertainty_item else {}

        # Only current/past information is used as model input.
        env = uncertainty_p.get("environment") or {}
        weather = env.get("weather") or {}
        road = env.get("road") or {}
        stochastic = uncertainty_p.get("stochastic_scenario") or {}
        health = uncertainty_p.get("sensor_health") or {}

        current_speed = finite_number(current.get("speed_mps"))
        if current_speed is None:
            dropped["missing_current_speed"] += 1
            continue

        future_speed = finite_number(future[1].get("speed_mps"))
        if future_speed is None:
            dropped["missing_future_speed"] += 1
            continue

        # Magnitude of future tracking error relative to the approved speed
        # at the current decision time. This is a prediction target, not an
        # actuator command.
        target_error = abs(future_speed - approved_speed)

        features = {
            "current_speed_mps": current_speed,
            "approved_target_speed_mps": approved_speed,
            "current_speed_error_mps": current_speed - approved_speed,
            "acceleration_mps2": finite_number(current.get("acceleration_mps2")) or 0.0,
            "lane_error_m": finite_number(current.get("lane_error_m")) or 0.0,
            "steering_angle_deg": finite_number(current.get("steering_angle_deg")) or 0.0,
            "planner_target_speed_mps": finite_number(planner_p.get("target_speed")) or approved_speed,
            "planner_risk_scale": finite_number(planner_p.get("risk_scale")) or 0.0,
            "safe_risk_scale": finite_number(safe_p.get("risk_scale")) or 0.0,
            "minimum_clearance_m": finite_number(safe_p.get("minimum_clearance")) or 0.0,
            "collision_cost": finite_number(safe_p.get("collision_cost")) or 0.0,
            "uncertainty_factor": finite_number(
                env.get("combined_uncertainty_factor")
            ) or 1.0,
            "minimum_sensor_health": min(
                [v for v in (finite_number(x) for x in health.values()) if v is not None],
                default=1.0,
            ),
            "weather": str(weather.get("condition", "unknown")),
            "road_condition": str(road.get("condition", "unknown")),
            "stochastic_mode": str(stochastic.get("mode", "unknown")),
            "planner_action": str(planner_p.get("action_name", "unknown")),
            "safe_action": str(safe_p.get("action_name", "unknown")),
            "vehicle_action": str(current.get("action_name", "unknown")),
            "event_active": float(bool(env.get("sudden_event", {}).get("active", False))),
        }

        rows.append({
            "timestamp_sec": current_t,
            "future_timestamp_sec": future[0],
            "target_future_abs_speed_error_mps": target_error,
            **features,
        })

    print("\nDropped samples:")
    for reason, count in sorted(dropped.items()):
        print(f"  {reason}: {count}")
    return rows


def write_csv(rows):
    if not rows:
        raise RuntimeError("No training rows generated.")
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Missing input file: {RAW_PATH}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    streams = load_records()
    rows = build_feature_rows(streams)
    print(f"\nSynchronized labelled rows: {len(rows)}")
    if len(rows) < MIN_ROWS:
        raise RuntimeError(
            f"Only {len(rows)} labelled rows; need at least {MIN_ROWS}. "
            "Collect more runtime data or inspect timestamp alignment."
        )

    # Chronological split: earlier records train, later records test.
    rows.sort(key=lambda r: r["timestamp_sec"])
    split = int(len(rows) * (1.0 - TEST_FRACTION))
    train_rows, test_rows = rows[:split], rows[split:]
    if len(test_rows) < 10:
        raise RuntimeError("Too few held-out test rows.")

    target_name = "target_future_abs_speed_error_mps"
    feature_names = [
        k for k in rows[0]
        if k not in {"timestamp_sec", "future_timestamp_sec", target_name}
    ]

    vectorizer = DictVectorizer(sparse=True)
    X_train = vectorizer.fit_transform(
        [{k: r[k] for k in feature_names} for r in train_rows]
    )
    X_test = vectorizer.transform(
        [{k: r[k] for k in feature_names} for r in test_rows]
    )
    y_train = np.asarray([r[target_name] for r in train_rows], dtype=float)
    y_test = np.asarray([r[target_name] for r in test_rows], dtype=float)

    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=300,
        learning_rate=0.04,
        num_leaves=31,
        max_depth=8,
        min_child_samples=15,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=42,
        verbosity=-1,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    predictions = np.maximum(model.predict(X_test), 0.0)

    mae = float(mean_absolute_error(y_test, predictions))
    rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
    r2 = float(r2_score(y_test, predictions)) if len(y_test) > 1 else None

    model.booster_.save_model(str(MODEL_PATH))
    joblib.dump(vectorizer, VECTORIZER_PATH)
    write_csv(rows)

    metrics = {
        "algorithm": "LightGBMRegressor",
        "lightgbm_version": lgb.__version__,
        "target": target_name,
        "prediction_horizon_seconds": HORIZON_SEC,
        "target_definition": "absolute(future_vehicle_speed - current_safety_approved_target_speed)",
        "total_labelled_rows": len(rows),
        "train_rows": len(train_rows),
        "test_rows": len(test_rows),
        "chronological_split": True,
        "mae_mps": mae,
        "rmse_mps": rmse,
        "r2": r2,
        "test_target_mean_mps": float(np.mean(y_test)),
        "test_target_std_mps": float(np.std(y_test)),
        "warning": (
            "Offline prototype evaluation only. Validate on independent simulation "
            "runs before runtime use. Prediction is advisory and must not control actuators."
        ),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    metadata = {
        "feature_names": feature_names,
        "vectorizer_file": VECTORIZER_PATH.name,
        "model_file": MODEL_PATH.name,
        "target": target_name,
        "horizon_seconds": HORIZON_SEC,
        "max_asof_age_seconds": MAX_ASOF_AGE_SEC,
        "future_tolerance_seconds": FUTURE_TOLERANCE_SEC,
        "categorical_fields": [
            "weather", "road_condition", "stochastic_mode",
            "planner_action", "safe_action", "vehicle_action"
        ],
        "safety_note": "Advisory prediction only; Safety Supervisor remains authoritative.",
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nTRAINING COMPLETE")
    print(f"Labelled dataset: {CSV_PATH}")
    print(f"Model:            {MODEL_PATH}")
    print(f"Vectorizer:       {VECTORIZER_PATH}")
    print(f"Metrics:          {METRICS_PATH}")
    print(f"Rows: train={len(train_rows)}, test={len(test_rows)}")
    print(f"MAE:  {mae:.4f} m/s")
    print(f"RMSE: {rmse:.4f} m/s")
    print(f"R2:   {r2:.4f}" if r2 is not None else "R2: unavailable")
    print("\nIMPORTANT: Do not integrate into ROS 2 until independently validated.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
