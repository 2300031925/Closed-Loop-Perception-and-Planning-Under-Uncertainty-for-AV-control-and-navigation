
#!/usr/bin/env python3

import json
import math
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class AICorrector(Node):
    """Execution feedback monitor and advisory-only corrector.

    The Safety Supervisor remains authoritative.
    This node never publishes vehicle commands.

    Important design choice:
    A positive supervisor-approved target is not repeatedly reduced
    using tracking error or uncertainty. This prevents the AI feedback
    from creating a recursive speed-reduction loop.
    """

    def __init__(self):
        super().__init__("ai_corrector")

        self.declare_parameter("ema_alpha", 0.2)
        self.declare_parameter("error_scale_mps", 2.0)
        self.declare_parameter("max_command_age_sec", 1.0)
        self.declare_parameter("log_interval_sec", 1.0)
        self.declare_parameter("uncertainty_penalty_gain", 0.25)

        self.alpha = float(self.get_parameter("ema_alpha").value)
        self.error_scale = float(
            self.get_parameter("error_scale_mps").value
        )
        self.max_command_age = float(
            self.get_parameter("max_command_age_sec").value
        )
        self.log_interval = float(
            self.get_parameter("log_interval_sec").value
        )
        self.uncertainty_penalty_gain = float(
            self.get_parameter("uncertainty_penalty_gain").value
        )

        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("ema_alpha must be in (0, 1]")
        if self.error_scale <= 0.0:
            raise ValueError("error_scale_mps must be positive")
        if self.max_command_age <= 0.0:
            raise ValueError("max_command_age_sec must be positive")
        if self.log_interval <= 0.0:
            raise ValueError("log_interval_sec must be positive")
        if self.uncertainty_penalty_gain < 0.0:
            raise ValueError(
                "uncertainty_penalty_gain cannot be negative"
            )

        self.latest_planner = None
        self.latest_safe = None
        self.latest_safe_received = None
        self.latest_state = None
        self.uncertainty_factor = None

        self.ema_error = None
        self.sample_count = 0
        self.last_log_time = 0.0
        self.last_waiting_reason = None
        self.last_waiting_log_time = 0.0

        self.planner_sub = self.create_subscription(
            String,
            "/decision/planner_intent",
            self.planner_callback,
            10,
        )

        self.safe_sub = self.create_subscription(
            String,
            "/decision/safe_motion",
            self.safe_callback,
            10,
        )

        self.state_sub = self.create_subscription(
            String,
            "/vehicle/state",
            self.state_callback,
            10,
        )

        self.uncertainty_sub = self.create_subscription(
            String,
            "/perception/uncertainty",
            self.uncertainty_callback,
            10,
        )

        self.feedback_pub = self.create_publisher(
            String,
            "/decision/execution_feedback",
            10,
        )

        self.create_timer(2.0, self.log_input_status)

        self.get_logger().info("==========================================")
        self.get_logger().info("AI CORRECTOR STARTED")
        self.get_logger().info(
            "Mode: execution monitoring and advisory only"
        )
        self.get_logger().info(
            "Feedback topic: /decision/execution_feedback"
        )
        self.get_logger().info(
            "Speed recommendation: preserves positive approved target"
        )
        self.get_logger().info(
            "Tracking reliability: diagnostic only"
        )
        self.get_logger().info(
            "Vehicle commands: NOT published by this node"
        )
        self.get_logger().info(
            "Safety authority: Safety Supervisor"
        )
        self.get_logger().info(
            "Trained ML model: NO (rule-based diagnostic)"
        )
        self.get_logger().info("Waiting for live input topics...")
        self.get_logger().info("==========================================")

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
        except (TypeError, ValueError):
            return None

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

        environment = data.get("environment", {})
        if not isinstance(environment, dict):
            environment = {}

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
        planner_ok = self.latest_planner is not None
        state_ok = self.latest_state is not None

        safe_fresh = (
            self.latest_safe_received is not None
            and time.monotonic() - self.latest_safe_received
            <= self.max_command_age
        )

        self.get_logger().info(
            "[INPUT STATUS] "
            f"planner={'OK' if planner_ok else 'WAITING'} | "
            f"safe_motion="
            f"{'FRESH' if safe_fresh else 'MISSING/STALE'} | "
            f"vehicle_state={'OK' if state_ok else 'WAITING'} | "
            f"uncertainty="
            f"{'AVAILABLE' if self.uncertainty_factor is not None else 'NOT AVAILABLE'}"
        )

    def evaluate_feedback(self):
        now = time.monotonic()
        state = self.latest_state
        safe = self.latest_safe

        if state is None or safe is None:
            self.publish_waiting(
                "waiting_for_vehicle_or_safety_data"
            )
            return

        if self.latest_safe_received is None:
            self.publish_waiting("missing_safety_timestamp")
            return

        safe_age = now - self.latest_safe_received

        if safe_age > self.max_command_age:
            self.publish_waiting("stale_safety_command")
            return

        actual_speed = self.finite_number(
            state.get("speed_mps", state.get("speed"))
        )

        target_speed = self.finite_number(
            safe.get("target_speed")
        )

        if actual_speed is None or target_speed is None:
            self.publish_waiting("missing_speed_measurement")
            return

        if actual_speed < 0.0 or target_speed < 0.0:
            self.publish_waiting("invalid_negative_speed")
            return

        action = str(
            safe.get("action_name", safe.get("action", "unknown"))
        ).lower()

        # A supervisor stop must always remain a stop recommendation.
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
                uncertainty_scale=1.0,
            )
            return

        # Positive approved target: calculate diagnostics only.
        error = abs(target_speed - actual_speed)
        self.update_error_ema(error)
        self.sample_count += 1

        reliability = math.exp(
            -self.ema_error / self.error_scale
        )
        reliability = min(1.0, max(0.0, reliability))

        # Calculate uncertainty as diagnostic information.
        # Do not multiply the target by this factor: doing so repeatedly
        # can shrink the next approved target on every feedback cycle.
        if self.uncertainty_factor is None:
            uncertainty_scale = 1.0
        else:
            excess_uncertainty = max(
                0.0, self.uncertainty_factor - 1.0
            )
            uncertainty_scale = 1.0 / (
                1.0
                + self.uncertainty_penalty_gain
                * excess_uncertainty
            )

        # Key fix: preserve the latest positive supervisor-approved
        # target. Tracking and uncertainty remain diagnostic signals.
        recommendation = target_speed

        status = (
            "tracking"
            if abs(target_speed - actual_speed) <= 1.0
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
            uncertainty_scale=uncertainty_scale,
        )

    def update_error_ema(self, error):
        if self.ema_error is None:
            self.ema_error = error
        else:
            self.ema_error = (
                self.alpha * error
                + (1.0 - self.alpha) * self.ema_error
            )

    def publish_waiting(self, reason):
        output = {
            "timestamp": time.time(),
            "source": "ai_corrector",
            "status": "waiting",
            "reason": reason,
            "simulated": True,
            "model_trained": False,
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
        self,
        status,
        actual_speed,
        target_speed,
        raw_error,
        reliability,
        recommendation,
        action,
        uncertainty_scale=1.0,
    ):
        planner_action = "unknown"

        if self.latest_planner:
            planner_action = self.latest_planner.get(
                "action_name",
                self.latest_planner.get("action", "unknown"),
            )

        bounded_recommendation = min(
            target_speed,
            max(0.0, recommendation),
        )

        output = {
            "timestamp": time.time(),
            "source": "ai_corrector",
            "status": status,
            "simulated": True,
            "model_trained": False,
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
            "recommendation_only": True,
            "safety_authority": "safety_supervisor",
        }

        self.publish_json(output)

        now = time.monotonic()

        if now - self.last_log_time >= self.log_interval:
            self.get_logger().info(
                f"[FEEDBACK] status={status} | "
                f"planner={planner_action} | "
                f"supervisor={action} | "
                f"actual={actual_speed:.2f} m/s | "
                f"approved_target={target_speed:.2f} m/s | "
                f"error={raw_error:.2f} m/s | "
                f"EMA_error={self.ema_error:.2f} m/s | "
                f"reliability={reliability:.3f} | "
                f"uncertainty_factor={self.uncertainty_factor} | "
                f"uncertainty_scale={uncertainty_scale:.3f} | "
                f"recommended_ceiling={bounded_recommendation:.2f} m/s"
            )
            self.last_log_time = now

    def publish_json(self, data):
        message = String()
        message.data = json.dumps(
            data,
            separators=(",", ":"),
        )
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
            node.get_logger().error(
                f"AI Corrector failed: {exc}"
            )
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
