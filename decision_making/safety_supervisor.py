
#!/usr/bin/env python3

import copy
import json
import math
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


ACTIONS = {
    0: "cruise",
    1: "accelerate",
    2: "decelerate",
    3: "keep_left",
    4: "keep_right",
    5: "stop",
}

ACTION_IDS = {name: number for number, name in ACTIONS.items()}


class SafetySupervisor(Node):
    """
    Final intent-level safety verification.

    Inputs:
      /decision/planner_intent
      /perception/uncertainty

    Output:
      /decision/safe_motion

    Preserves the planner JSON fields and adds safety_supervisor metadata.
    This node publishes intent only; it is not a vehicle actuator controller.
    """

    def __init__(self):
        super().__init__("safety_supervisor")

        self.declare_parameter("max_message_age", 1.0)
        self.declare_parameter("critical_clearance", 0.75)
        self.declare_parameter("caution_clearance", 1.5)
        self.declare_parameter("high_collision_cost", 5000.0)
        self.declare_parameter("critical_sensor_health", 0.25)
        self.declare_parameter("severe_event_threshold", 0.85)

        # Input 1: planner intent
        self.planner_sub = self.create_subscription(
            String,
            "/decision/planner_intent",
            self.planner_callback,
            10,
        )

        # Input 2: perception uncertainty
        self.uncertainty_sub = self.create_subscription(
            String,
            "/perception/uncertainty",
            self.uncertainty_callback,
            10,
        )

        # Safety decision output
        self.publisher = self.create_publisher(
            String,
            "/decision/safe_motion",
            10,
        )

        self.latest_planner = None
        self.latest_uncertainty = None

        self.last_planner_received = None
        self.last_uncertainty_received = None

        self.planner_sequence = 0
        self.last_evaluated_sequence = 0

        self.last_warning_time = 0.0
        self.last_logged_trigger = None
        self.last_stale_state = None

        self.timer = self.create_timer(0.1, self.evaluate)

        self.get_logger().info(
            "Safety Supervisor ready: subscribed to "
            "/decision/planner_intent and /perception/uncertainty; "
            "publishing /decision/safe_motion."
        )

    @staticmethod
    def number(value, default=None):
        try:
            result = float(value)
            if math.isfinite(result):
                return result
        except (TypeError, ValueError, OverflowError):
            pass
        return default

    def planner_callback(self, msg):
        try:
            data = json.loads(msg.data)

            if not isinstance(data, dict):
                raise ValueError("Planner JSON must be an object")

            action_name = data.get("action_name")
            action_id = data.get("action")

            if action_name not in ACTION_IDS:
                if (
                    isinstance(action_id, int)
                    and not isinstance(action_id, bool)
                    and action_id in ACTIONS
                ):
                    action_name = ACTIONS[action_id]
                else:
                    raise ValueError(
                        "Planner action is missing or unknown"
                    )

            # Normalize action identifiers without changing the planner.
            data["action_name"] = action_name
            data["action"] = ACTION_IDS[action_name]
            data.setdefault("planner_action", ACTION_IDS[action_name])

            self.latest_planner = data
            self.last_planner_received = time.monotonic()
            self.planner_sequence += 1

        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            self.warn_throttled(f"Invalid planner message: {exc}")

    def uncertainty_callback(self, msg):
        try:
            data = json.loads(msg.data)

            if not isinstance(data, dict):
                raise ValueError("Uncertainty JSON must be an object")

            if not isinstance(data.get("ego_state"), dict):
                raise ValueError("Missing ego_state")

            if not isinstance(data.get("objects"), list):
                raise ValueError("Missing objects list")

            self.latest_uncertainty = data
            self.last_uncertainty_received = time.monotonic()

        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            self.warn_throttled(f"Invalid uncertainty message: {exc}")

    def warn_throttled(self, message):
        now = time.monotonic()
        if now - self.last_warning_time >= 2.0:
            self.get_logger().warning(message)
            self.last_warning_time = now

    def publish_output(self, output):
        msg = String()
        msg.data = json.dumps(output, separators=(",", ":"))
        self.publisher.publish(msg)

    def estimate_speed(self):
        if self.latest_uncertainty:
            ego = self.latest_uncertainty.get("ego_state", {})
            speed = self.number(ego.get("speed"), None)

            if speed is not None and speed >= 0.0:
                return speed

        if self.latest_planner:
            trajectory = self.latest_planner.get("trajectory", [])

            if trajectory and isinstance(trajectory[0], dict):
                speed = self.number(
                    trajectory[0].get("speed"), None
                )

                if speed is not None and speed >= 0.0:
                    return speed

        return None

    @staticmethod
    def braking_trajectory(speed):
        """Generate a simple illustrative braking trajectory."""
        points = []
        dt = 0.25
        deceleration = 4.0

        for step in range(13):
            t = step * dt
            x = max(
                0.0,
                speed * t - 0.5 * deceleration * t * t,
            )
            velocity = max(0.0, speed - deceleration * t)

            points.append({
                "t": round(t, 2),
                "x": round(x, 3),
                "y": 0.0,
                "speed": round(velocity, 3),
            })

        return points

    def publish_fail_safe(self, reason):
        # Avoid publishing the same stale-input fallback on every timer tick.
        if self.last_stale_state == reason:
            return

        self.last_stale_state = reason

        output = (
            copy.deepcopy(self.latest_planner)
            if self.latest_planner
            else {}
        )

        output.update({
            "timestamp": time.time(),
            "planner": output.get(
                "planner", "hybrid_uncertainty_aware"
            ),
            "action": 5,
            "planner_action": 5,
            "action_name": "stop",
            "target_speed": 0.0,
            "reason": reason,
            "trajectory": [],
            "safety_supervisor": {
                "status": "fail_safe",
                "overridden": True,
                "trigger": reason,
            },
        })

        self.publish_output(output)
        self.get_logger().error(
            f"Safety fallback published: {reason}"
        )

    def evaluate(self):
        if self.latest_planner is None:
            self.warn_throttled("Waiting for planner intent.")
            return

        now = time.monotonic()
        max_age = float(
            self.get_parameter("max_message_age").value
        )

        # Fail safe if planner messages become stale.
        if (
            self.last_planner_received is None
            or now - self.last_planner_received > max_age
        ):
            self.publish_fail_safe("stale_planner_input")
            return

        if self.latest_uncertainty is None:
            self.warn_throttled("Waiting for uncertainty data.")
            return

        # Fail safe if uncertainty messages become stale.
        if (
            self.last_uncertainty_received is None
            or now - self.last_uncertainty_received > max_age
        ):
            self.publish_fail_safe("stale_uncertainty_input")
            return

        self.last_stale_state = None

        # Evaluate each new planner message only once.
        if self.planner_sequence == self.last_evaluated_sequence:
            return

        self.last_evaluated_sequence = self.planner_sequence

        output = copy.deepcopy(self.latest_planner)
        state = self.latest_uncertainty

        original_action = output["action_name"]
        action_name = original_action

        environment = state.get("environment", {})
        event = environment.get("sudden_event", {})
        sensors = state.get("sensor_health", {})

        clearance = self.number(
            output.get("minimum_clearance"), None
        )
        collision_cost = self.number(
            output.get("collision_cost"), None
        )

        sensor_values = [
            self.number(value, None)
            for value in sensors.values()
        ]
        sensor_values = [
            value for value in sensor_values
            if value is not None
        ]
        minimum_health = (
            min(sensor_values) if sensor_values else None
        )

        critical_clearance = float(
            self.get_parameter("critical_clearance").value
        )
        caution_clearance = float(
            self.get_parameter("caution_clearance").value
        )
        high_collision_cost = float(
            self.get_parameter("high_collision_cost").value
        )
        critical_sensor_health = float(
            self.get_parameter("critical_sensor_health").value
        )
        severe_event_threshold = float(
            self.get_parameter("severe_event_threshold").value
        )

        trigger = None
        override_action = None

        # Missing collision information is not safe evidence.
        if collision_cost is None:
            trigger = "missing_collision_cost"
            override_action = "stop"

        # Preserve the full-stop rule for very high collision cost
        # combined with insufficient clearance.
        elif (
            collision_cost >= high_collision_cost
            and (
                clearance is None
                or clearance < caution_clearance
            )
        ):
            trigger = "high_collision_cost_with_low_clearance"
            override_action = "stop"

        # UPDATED CONDITION:
        # Critical clearance with a positive collision cost now requests
        # deceleration rather than automatically forcing a full stop.
        elif (
            clearance is not None
            and clearance < critical_clearance
            and collision_cost > 0.0
            and action_name in ("accelerate", "cruise")
        ):
            trigger = "critical_clearance_with_collision_cost"
            override_action = "decelerate"

        # Preserve the existing poor-sensor-health safety condition.
        elif (
            minimum_health is not None
            and minimum_health < critical_sensor_health
            and action_name == "accelerate"
        ):
            trigger = "poor_sensor_health_during_acceleration"
            override_action = "stop"

        # Preserve the existing severe-event safety condition.
        elif (
            bool(event.get("active", False))
            and self.number(event.get("severity"), 0.0)
            >= severe_event_threshold
            and action_name == "accelerate"
        ):
            trigger = "severe_event_during_acceleration"
            override_action = "stop"

        # Preserve the planner's explicit stop decision.
        if original_action == "stop":
            trigger = None
            override_action = None

        if override_action is not None:
            speed = self.estimate_speed()

            output["action"] = ACTION_IDS[override_action]
            output["planner_action"] = ACTION_IDS[override_action]
            output["action_name"] = override_action
            output["reason"] = trigger

            if override_action == "decelerate":
                # Request a lower target speed, never below zero.
                reference_speed = (
                    speed
                    if speed is not None
                    else self.number(
                        output.get("target_speed"), 0.0
                    )
                )

                output["target_speed"] = max(
                    0.0, reference_speed - 2.0
                )

                if speed is not None:
                    output["trajectory"] = (
                        self.braking_trajectory(speed)
                    )
            else:
                output["target_speed"] = 0.0

                if speed is not None:
                    output["trajectory"] = (
                        self.braking_trajectory(speed)
                    )
                else:
                    output["trajectory"] = []

        output["safety_supervisor"] = {
            "status": "override" if trigger else "accepted",
            "overridden": trigger is not None,
            "trigger": trigger,
            "original_action": original_action,
            "minimum_clearance": clearance,
            "collision_cost": collision_cost,
            "minimum_sensor_health": minimum_health,
        }

        self.publish_output(output)

        # Log only when the safety decision changes.
        if trigger != self.last_logged_trigger:
            if trigger:
                self.get_logger().warning(
                    f"Safety override: {trigger}; "
                    f"planner action was {original_action}; "
                    f"supervisor action is {override_action}."
                )
            elif self.last_logged_trigger is not None:
                self.get_logger().info(
                    "Safety override cleared; accepting planner "
                    f"action {original_action}."
                )

        self.last_logged_trigger = trigger


def main(args=None):
    rclpy.init(args=args)
    node = SafetySupervisor()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
