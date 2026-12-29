#!/usr/bin/env python3
"""
LightGBM-enabled AI Corrector for the modular AV ROS 2 prototype.

The model predicts future absolute speed-tracking error (m/s) at 0.5 s.
Its output is diagnostic/advisory only. It never publishes actuator commands
and never changes the Safety Supervisor's approved target.

Expected layout when this file is inside decision_making/:
  ../models/lightgbm_ai_corrector.txt
  ../models/lightgbm_ai_corrector_vectorizer.joblib
"""
import json
import math
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

try:
    import joblib
    import lightgbm as lgb
except ImportError as exc:
    joblib = None
    lgb = None
    _ML_IMPORT_ERROR = str(exc)
else:
    _ML_IMPORT_ERROR = None


class AICorrector(Node):
    """Execution monitor with an offline-trained LightGBM advisory predictor."""

    def __init__(self):
        super().__init__("ai_corrector")

        project_root = Path(__file__).resolve().parent.parent
        default_model = project_root / "models" / "lightgbm_ai_corrector.txt"
        default_vectorizer = (
            project_root / "models" /
            "lightgbm_ai_corrector_vectorizer.joblib"
        )

        self.declare_parameter("ema_alpha", 0.2)
        self.declare_parameter("error_scale_mps", 2.0)
        self.declare_parameter("max_command_age_sec", 1.0)
        self.declare_parameter("log_interval_sec", 1.0)
        self.declare_parameter("uncertainty_penalty_gain", 0.25)
        self.declare_parameter("model_path", str(default_model))
        self.declare_parameter("vectorizer_path", str(default_vectorizer))
        self.declare_parameter("enable_ml_prediction", True)
        # Conservative advisory policy: only lower the planner speed ceiling
        # when predicted error is high and the vehicle is already at/above
        # the supervisor-approved target. These values require simulation tuning.
        self.declare_parameter("ml_error_threshold_mps", 0.5)
        self.declare_parameter("ml_speed_reduction_gain", 0.5)
        self.declare_parameter("ml_max_reduction_fraction", 0.10)
        self.declare_parameter("ml_overspeed_tolerance_mps", 0.10)

        self.alpha = float(self.get_parameter("ema_alpha").value)
        self.error_scale = float(self.get_parameter("error_scale_mps").value)
        self.max_command_age = float(
            self.get_parameter("max_command_age_sec").value
        )
        self.log_interval = float(
            self.get_parameter("log_interval_sec").value
        )
        self.uncertainty_penalty_gain = float(
            self.get_parameter("uncertainty_penalty_gain").value
        )
        self.enable_ml_prediction = bool(
            self.get_parameter("enable_ml_prediction").value
        )
        self.ml_error_threshold = float(
            self.get_parameter("ml_error_threshold_mps").value
        )
        self.ml_reduction_gain = float(
            self.get_parameter("ml_speed_reduction_gain").value
        )
        self.ml_max_reduction_fraction = float(
            self.get_parameter("ml_max_reduction_fraction").value
        )
        self.ml_overspeed_tolerance = float(
            self.get_parameter("ml_overspeed_tolerance_mps").value
        )

        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("ema_alpha must be in (0, 1]")
        if self.error_scale <= 0.0:
            raise ValueError("error_scale_mps must be positive")
        if self.max_command_age <= 0.0 or self.log_interval <= 0.0:
            raise ValueError("age and log interval parameters must be positive")
        if self.uncertainty_penalty_gain < 0.0:
            raise ValueError("uncertainty_penalty_gain cannot be negative")
        if self.ml_error_threshold < 0.0 or self.ml_reduction_gain < 0.0:
            raise ValueError("ML threshold and reduction gain cannot be negative")
        if not 0.0 <= self.ml_max_reduction_fraction <= 0.10:
            raise ValueError("ml_max_reduction_fraction must be between 0 and 0.10")
        if self.ml_overspeed_tolerance < 0.0:
            raise ValueError("ml_overspeed_tolerance_mps cannot be negative")

        self.model = None
        self.vectorizer = None
        self.model_loaded = False
        self.model_load_error = None
        self.load_model(
            str(self.get_parameter("model_path").value),
            str(self.get_parameter("vectorizer_path").value),
        )

        self.latest_planner = None
        self.latest_safe = None
        self.latest_safe_received = None
        self.latest_state = None
        self.latest_uncertainty = None
        self.uncertainty_factor = None

        self.ema_error = None
        self.sample_count = 0
        self.last_log_time = 0.0
        self.last_waiting_reason = None
        self.last_waiting_log_time = 0.0

        self.planner_sub = self.create_subscription(
            String, "/decision/planner_intent", self.planner_callback, 10
        )
        self.safe_sub = self.create_subscription(
            String, "/decision/safe_motion", self.safe_callback, 10
        )
        self.state_sub = self.create_subscription(
            String, "/vehicle/state", self.state_callback, 10
        )
        self.uncertainty_sub = self.create_subscription(
            String, "/perception/uncertainty",
            self.uncertainty_callback, 10
        )
        self.feedback_pub = self.create_publisher(
            String, "/decision/execution_feedback", 10
        )

        self.create_timer(2.0, self.log_input_status)

        self.get_logger().info("==========================================")
        self.get_logger().info("AI CORRECTOR STARTED")
        self.get_logger().info("Mode: LightGBM prediction + advisory monitoring")
        self.get_logger().info(
            f"Trained ML model: {'LOADED' if self.model_loaded else 'NOT LOADED'}"
        )
        if self.model_load_error:
            self.get_logger().warning(
                f"ML model unavailable; rule-based diagnostics remain active: "
                f"{self.model_load_error}"
            )
        self.get_logger().info(
            "Prediction: future absolute speed-tracking error at 0.5 s"
        )
        self.get_logger().info(
            "Vehicle commands: NOT published by this node"
        )
        self.get_logger().info("Safety authority: Safety Supervisor")
        self.get_logger().info("==========================================")

    def load_model(self, model_path, vectorizer_path):
        if not self.enable_ml_prediction:
            self.model_load_error = "ML prediction disabled by parameter"
            return
        if _ML_IMPORT_ERROR:
            self.model_load_error = f"ML dependency import failed: {_ML_IMPORT_ERROR}"
            return
        try:
            model_file = Path(model_path).expanduser()
            vectorizer_file = Path(vectorizer_path).expanduser()
            if not model_file.is_file():
                raise FileNotFoundError(f"Model file not found: {model_file}")
            if not vectorizer_file.is_file():
                raise FileNotFoundError(
                    f"Vectorizer file not found: {vectorizer_file}"
                )
            self.model = lgb.Booster(model_file=str(model_file))
            self.vectorizer = joblib.load(vectorizer_file)
            self.model_loaded = True
        except Exception as exc:
            self.model = None
            self.vectorizer = None
            self.model_loaded = False
            self.model_load_error = str(exc)

    @staticmethod
    def parse_json(message):
        try:
            data = json.loads(message.data)
            return data if isinstance(data, dict) else None
        except (json.JSONDecodeError, TypeError):
            return None

    @staticmethod
    def finite_number(value):
        if isinstance(value, bool):
            return None
        try:
            number = float(value)
            return number if math.isfinite(number) else None
        except (TypeError, ValueError, OverflowError):
            return None

    @staticmethod
    def nested_dict(data, key):
        value = data.get(key, {}) if isinstance(data, dict) else {}
        return value if isinstance(value, dict) else {}

    def planner_callback(self, message):
        data = self.parse_json(message)
        if data is not None:
            self.latest_planner = data

    def safe_callback(self, message):
        data = self.parse_json(message)
        if data is not None:
            self.latest_safe = data
            self.latest_safe_received = time.monotonic()

    def uncertainty_callback(self, message):
        data = self.parse_json(message)
        if data is None:
            return
        self.latest_uncertainty = data
        environment = self.nested_dict(data, "environment")
        factor = self.finite_number(
            environment.get("combined_uncertainty_factor")
        )
        self.uncertainty_factor = (
            max(0.0, factor) if factor is not None else None
        )

    def state_callback(self, message):
        state = self.parse_json(message)
        if state is None:
            return
        self.latest_state = state
        self.evaluate_feedback()

    def log_input_status(self):
        safe_fresh = (
            self.latest_safe_received is not None
            and time.monotonic() - self.latest_safe_received
            <= self.max_command_age
        )
        self.get_logger().info(
            "[INPUT STATUS] "
            f"planner={'OK' if self.latest_planner is not None else 'WAITING'} | "
            f"safe_motion={'FRESH' if safe_fresh else 'MISSING/STALE'} | "
            f"vehicle_state={'OK' if self.latest_state is not None else 'WAITING'} | "
            f"uncertainty="
            f"{'AVAILABLE' if self.latest_uncertainty is not None else 'NOT AVAILABLE'} | "
            f"LightGBM={'LOADED' if self.model_loaded else 'UNAVAILABLE'}"
        )

    def make_model_features(self, state, safe):
        planner = self.latest_planner or {}
        uncertainty = self.latest_uncertainty or {}
        environment = self.nested_dict(uncertainty, "environment")
        weather = self.nested_dict(environment, "weather")
        road = self.nested_dict(environment, "road")
        sudden_event = self.nested_dict(environment, "sudden_event")
        stochastic = self.nested_dict(uncertainty, "stochastic_scenario")
        health = self.nested_dict(uncertainty, "sensor_health")

        actual_speed = self.finite_number(
            state.get("speed_mps", state.get("speed"))
        )
        approved_speed = self.finite_number(safe.get("target_speed"))
        if actual_speed is None or approved_speed is None:
            return None

        health_values = [
            value for value in
            (self.finite_number(v) for v in health.values())
            if value is not None
        ]

        def number_or(value, default=0.0):
            number = self.finite_number(value)
            return number if number is not None else default

        return {
            "current_speed_mps": actual_speed,
            "approved_target_speed_mps": approved_speed,
            "current_speed_error_mps": actual_speed - approved_speed,
            "acceleration_mps2": number_or(state.get("acceleration_mps2")),
            "lane_error_m": number_or(state.get("lane_error_m")),
            "steering_angle_deg": number_or(state.get("steering_angle_deg")),
            "planner_target_speed_mps": number_or(
                planner.get("target_speed"), approved_speed
            ),
            "planner_risk_scale": number_or(planner.get("risk_scale")),
            "safe_risk_scale": number_or(safe.get("risk_scale")),
            "minimum_clearance_m": number_or(
                safe.get("minimum_clearance")
            ),
            "collision_cost": number_or(safe.get("collision_cost")),
            "uncertainty_factor": number_or(
                environment.get("combined_uncertainty_factor"), 1.0
            ),
            "minimum_sensor_health": min(health_values, default=1.0),
            "weather": str(weather.get("condition", "unknown")),
            "road_condition": str(road.get("condition", "unknown")),
            "stochastic_mode": str(stochastic.get("mode", "unknown")),
            "planner_action": str(planner.get("action_name", "unknown")),
            "safe_action": str(safe.get("action_name", "unknown")),
            "vehicle_action": str(state.get("action_name", "unknown")),
            "event_active": float(bool(sudden_event.get("active", False))),
        }

    def predict_future_error(self, state, safe):
        if not self.model_loaded:
            return None
        features = self.make_model_features(state, safe)
        if features is None:
            return None
        try:
            matrix = self.vectorizer.transform([features])
            prediction = float(self.model.predict(matrix)[0])
            if not math.isfinite(prediction):
                return None
            return max(0.0, prediction)
        except Exception as exc:
            self.get_logger().warning(f"LightGBM inference failed: {exc}")
            return None

    def evaluate_feedback(self):
        now = time.monotonic()
        state = self.latest_state
        safe = self.latest_safe

        if state is None or safe is None:
            self.publish_waiting("waiting_for_vehicle_or_safety_data")
            return
        if self.latest_safe_received is None:
            self.publish_waiting("missing_safety_timestamp")
            return
        if now - self.latest_safe_received > self.max_command_age:
            self.publish_waiting("stale_safety_command")
            return

        actual_speed = self.finite_number(
            state.get("speed_mps", state.get("speed"))
        )
        target_speed = self.finite_number(safe.get("target_speed"))
        if actual_speed is None or target_speed is None:
            self.publish_waiting("missing_speed_measurement")
            return
        if actual_speed < 0.0 or target_speed < 0.0:
            self.publish_waiting("invalid_negative_speed")
            return

        action = str(
            safe.get("action_name", safe.get("action", "unknown"))
        ).lower()

        # The trained model predicts future tracking-error magnitude.
        predicted_future_error = self.predict_future_error(state, safe)

        if "stop" in action or target_speed <= 0.0:
            error = abs(actual_speed)
            self.update_error_ema(error)
            self.sample_count += 1
            reliability = 1.0 if actual_speed <= 0.5 else 0.0
            self.publish_feedback(
                status="supervisor_stop",
                actual_speed=actual_speed,
                target_speed=0.0,
                raw_error=error,
                reliability=reliability,
                recommendation=0.0,
                action=action,
                predicted_future_error=predicted_future_error,
                uncertainty_scale=1.0,
            )
            return

        error = abs(target_speed - actual_speed)
        self.update_error_ema(error)
        self.sample_count += 1
        reliability = math.exp(-self.ema_error / self.error_scale)
        reliability = min(1.0, max(0.0, reliability))

        if self.uncertainty_factor is None:
            uncertainty_scale = 1.0
        else:
            excess = max(0.0, self.uncertainty_factor - 1.0)
            uncertainty_scale = 1.0 / (
                1.0 + self.uncertainty_penalty_gain * excess
            )

        # Conservative ML-informed advisory speed ceiling. Only recommend a
        # reduction when the vehicle is at/above the approved target; reducing
        # the target while the vehicle is still accelerating toward it could
        # worsen underspeed tracking. The supervisor remains authoritative.
        recommendation = target_speed
        ml_reduction = 0.0
        if (
            predicted_future_error is not None
            and actual_speed >= target_speed - self.ml_overspeed_tolerance
            and predicted_future_error > self.ml_error_threshold
        ):
            requested_reduction = (
                self.ml_reduction_gain
                * (predicted_future_error - self.ml_error_threshold)
            )
            maximum_reduction = (
                target_speed * self.ml_max_reduction_fraction
            )
            ml_reduction = min(requested_reduction, maximum_reduction)
            recommendation = max(0.0, target_speed - ml_reduction)

        status = (
            "tracking"
            if error <= 1.0
            else "tracking_deviation"
        )

        self.publish_feedback(
            status=status,
            actual_speed=actual_speed,
            target_speed=target_speed,
            raw_error=error,
            reliability=reliability,
            recommendation=recommendation,
            action=action,
            predicted_future_error=predicted_future_error,
            uncertainty_scale=uncertainty_scale,
            ml_speed_reduction=ml_reduction,
        )

    def update_error_ema(self, error):
        if self.ema_error is None:
            self.ema_error = error
        else:
            self.ema_error = (
                self.alpha * error + (1.0 - self.alpha) * self.ema_error
            )

    def publish_waiting(self, reason):
        output = {
            "timestamp": time.time(),
            "source": "ai_corrector",
            "status": "waiting",
            "reason": reason,
            "simulated": True,
            "model_trained": self.model_loaded,
            "ml_prediction_available": False,
            "recommendation_only": True,
            "safety_authority": "safety_supervisor",
        }
        self.publish_json(output)
        now = time.monotonic()
        if (
            reason != self.last_waiting_reason
            or now - self.last_waiting_log_time >= self.log_interval
        ):
            self.get_logger().warning(f"[WAITING] {reason}")
            self.last_waiting_reason = reason
            self.last_waiting_log_time = now

    def publish_feedback(
        self, status, actual_speed, target_speed, raw_error,
        reliability, recommendation, action,
        predicted_future_error=None, uncertainty_scale=1.0,
        ml_speed_reduction=0.0,
    ):
        planner_action = "unknown"
        if self.latest_planner:
            planner_action = self.latest_planner.get(
                "action_name",
                self.latest_planner.get("action", "unknown"),
            )

        bounded_recommendation = min(
            target_speed, max(0.0, recommendation)
        )
        output = {
            "timestamp": time.time(),
            "source": "ai_corrector",
            "status": status,
            "simulated": True,
            "model_trained": self.model_loaded,
            "ml_model": "LightGBM" if self.model_loaded else "unavailable",
            "prediction_horizon_sec": 0.5 if self.model_loaded else None,
            "predicted_future_abs_speed_error_mps": (
                round(predicted_future_error, 4)
                if predicted_future_error is not None else None
            ),
            "ml_prediction_available": predicted_future_error is not None,
            "sample_count": self.sample_count,
            "planner_action": planner_action,
            "supervisor_action": action,
            "actual_speed_mps": round(actual_speed, 4),
            "approved_target_speed_mps": round(target_speed, 4),
            "speed_tracking_error_mps": round(raw_error, 4),
            "ema_speed_error_mps": round(self.ema_error, 4),
            "execution_reliability": round(reliability, 4),
            "uncertainty_factor": self.uncertainty_factor,
            "uncertainty_scale": round(uncertainty_scale, 4),
            "recommended_speed_ceiling_mps": round(
                bounded_recommendation, 4
            ),
            "ml_speed_reduction_mps": round(ml_speed_reduction, 4),
            "ml_correction_applied": ml_speed_reduction > 1e-6,
            "recommendation_only": True,
            "safety_authority": "safety_supervisor",
        }
        self.publish_json(output)

        now = time.monotonic()
        if now - self.last_log_time >= self.log_interval:
            prediction_text = (
                f"{predicted_future_error:.3f} m/s"
                if predicted_future_error is not None else "unavailable"
            )
            self.get_logger().info(
                f"[AI FEEDBACK] status={status} | "
                f"planner={planner_action} | supervisor={action} | "
                f"actual={actual_speed:.2f} m/s | "
                f"approved={target_speed:.2f} m/s | "
                f"current_error={raw_error:.2f} m/s | "
                f"predicted_future_error={prediction_text} | "
                f"recommended_ceiling={bounded_recommendation:.2f} m/s | "
                f"ML_reduction={ml_speed_reduction:.3f} m/s | "
                f"LightGBM={'ON' if self.model_loaded else 'OFF'}"
            )
            self.last_log_time = now

    def publish_json(self, data):
        message = String()
        message.data = json.dumps(data, separators=(",", ":"))
        self.feedback_pub.publish(message)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = AICorrector()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        if node is not None:
            node.get_logger().error(f"AI Corrector failed: {exc}")
        else:
            print(f"AI Corrector failed during startup: {exc}")
        raise
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
