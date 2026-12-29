
#!/usr/bin/env python3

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


class HybridPlanner(Node):
    def __init__(self):
        super().__init__("hybrid_planner")

        self.subscription = self.create_subscription(
            String,
            "/perception/uncertainty",
            self.input_callback,
            10,
        )

        self.feedback_subscription = self.create_subscription(
            String,
            "/decision/execution_feedback",
            self.feedback_callback,
            10,
        )

        self.publisher = self.create_publisher(
            String,
            "/decision/planner_intent",
            10,
        )

        self.latest_state = None
        self.latest_feedback = None
        self.last_plan_time = 0.0
        self.last_feedback_warning_time = 0.0

        self.horizon = 3.0
        self.dt = 0.25
        self.lane_width = 3.5
        self.vehicle_width = 1.9
        self.base_margin = 2.0
        self.max_speed = 15.0
        self.max_acceleration = 2.0
        self.max_deceleration = 4.0

        self.feedback_max_age_sec = 1.5

        self.timer = self.create_timer(0.1, self.plan)

        self.get_logger().info(
            "Hybrid planner started; waiting for uncertainty input. "
            "AI Corrector feedback is advisory only."
        )

    @staticmethod
    def number(value, default=0.0):
        try:
            value = float(value)
            return value if math.isfinite(value) else default
        except (TypeError, ValueError):
            return default

    @staticmethod
    def clamp(value, low, high):
        return max(low, min(high, value))

    def input_callback(self, msg):
        try:
            state = json.loads(msg.data)

            if not isinstance(state, dict):
                return

            if not isinstance(state.get("ego_state"), dict):
                return

            if not isinstance(state.get("objects", []), list):
                return

            self.latest_state = state

        except (json.JSONDecodeError, TypeError):
            self.get_logger().warning(
                "Invalid uncertainty JSON."
            )

    def feedback_callback(self, msg):
        try:
            feedback = json.loads(msg.data)

            if not isinstance(feedback, dict):
                return

            self.latest_feedback = feedback

        except (json.JSONDecodeError, TypeError):
            self.get_logger().warning(
                "Invalid execution feedback JSON; "
                "feedback will not be applied."
            )

    def get_feedback_ceiling(self, now, planner_target):
        """
        Return a validated advisory speed ceiling.

        Only fresh feedback explicitly identifying itself as
        recommendation-only and preserving Safety Supervisor
        authority is eligible.

        Invalid, stale, stop-state, or incompatible feedback
        is ignored. It never overrides the safety supervisor.
        """
        feedback = self.latest_feedback

        result = {
            "applied": False,
            "reason": "no_valid_feedback",
            "recommended_speed_ceiling": None,
            "feedback_age_sec": None,
        }

        if not isinstance(feedback, dict):
            return result

        if feedback.get("recommendation_only") is not True:
            result["reason"] = "not_advisory_feedback"
            return result

        if feedback.get("safety_authority") != "safety_supervisor":
            result["reason"] = "invalid_safety_authority"
            return result

        status = str(feedback.get("status", "")).strip().lower()

        # A supervisor stop must not be weakened by feedback.
        if (
            "stop" in status
            or self.number(
                feedback.get("approved_target_speed_mps"), -1.0
            ) <= 0.0
        ):
            result["reason"] = "supervisor_stop_or_zero_target"
            return result

        timestamp = self.number(
            feedback.get("timestamp"), -1.0
        )

        if timestamp <= 0.0:
            result["reason"] = "missing_feedback_timestamp"
            return result

        age = now - timestamp

        result["feedback_age_sec"] = round(age, 3)

        if age < -0.25:
            result["reason"] = "future_feedback_timestamp"
            return result

        if age > self.feedback_max_age_sec:
            result["reason"] = "stale_feedback"
            return result

        approved_target = self.number(
            feedback.get("approved_target_speed_mps"), -1.0
        )

        recommendation = self.number(
            feedback.get("recommended_speed_ceiling_mps"), -1.0
        )

        # Accept the alternative field name used by versions
        # of the Corrector that publish recommended_speed_ceiling.
        if recommendation < 0.0:
            recommendation = self.number(
                feedback.get("recommended_speed_ceiling"), -1.0
            )

        if approved_target < 0.0 or recommendation < 0.0:
            result["reason"] = "invalid_speed_values"
            return result

        if recommendation > approved_target + 1e-6:
            result["reason"] = "recommendation_exceeds_approved_target"
            return result

        # Never allow feedback to increase the planner's speed.
        ceiling = min(
            planner_target,
            approved_target,
            recommendation,
            self.max_speed,
        )

        result.update({
            "applied": ceiling < planner_target - 1e-6,
            "reason": (
                "fresh_feedback_speed_ceiling"
                if ceiling < planner_target - 1e-6
                else "feedback_did_not_reduce_speed"
            ),
            "recommended_speed_ceiling": round(ceiling, 3),
        })

        return result

    def get_risk_context(self, state):
        environment = state.get("environment", {})
        sensors = state.get("sensor_health", {})
        scenario = state.get("stochastic_scenario", {})

        env_factor = self.number(
            environment.get("combined_uncertainty_factor"), 1.0
        )

        stochastic_factor = self.number(
            scenario.get("combined_factor"), 1.0
        )

        health_values = [
            self.clamp(self.number(value, 0.5), 0.0, 1.0)
            for value in sensors.values()
        ]

        sensor_health = (
            sum(health_values) / len(health_values)
            if health_values else 0.5
        )

        event = environment.get("sudden_event", {})
        event_active = bool(
            isinstance(event, dict)
            and event.get("active", False)
        )

        risk_scale = self.clamp(
            env_factor
            * stochastic_factor
            * (1.0 + (1.0 - sensor_health)),
            1.0,
            12.0,
        )

        return risk_scale, event_active

    def normalize_objects(self, state):
        result = []

        for obj in state.get("objects", []):
            if not isinstance(obj, dict):
                continue

            position = obj.get("position", {})
            velocity = obj.get("velocity", {})
            uncertainty = obj.get("uncertainty", {})

            if not all(
                isinstance(part, dict)
                for part in (position, velocity, uncertainty)
            ):
                continue

            x = self.number(position.get("x"), float("inf"))
            y = self.number(position.get("y"), float("inf"))

            if not math.isfinite(x) or not math.isfinite(y):
                continue

            result.append({
                "track_id": obj.get("track_id", -1),
                "class": str(obj.get("class", "unknown")),
                "x": x,
                "y": y,
                "vx": self.number(
                    velocity.get("vx", velocity.get("x", 0.0))
                ),
                "vy": self.number(
                    velocity.get("vy", velocity.get("y", 0.0))
                ),
                "position_uncertainty": self.clamp(
                    self.number(uncertainty.get("position"), 3.0),
                    0.1,
                    15.0,
                ),
                "velocity_uncertainty": self.clamp(
                    self.number(uncertainty.get("velocity"), 2.0),
                    0.05,
                    8.0,
                ),
            })

        return result

    def simulate_candidate(
        self,
        action,
        speed,
        yaw,
        objects,
        risk_scale,
        speed_cap=None,
    ):
        """
        Simulate a candidate trajectory.

        When speed_cap is supplied, trajectory speeds are capped
        and the trajectory is regenerated consistently. Collision
        evaluation uses the resulting trajectory.
        """
        if action == 1:
            acceleration = 1.2
            lateral_target = 0.0
        elif action == 2:
            acceleration = -2.0
            lateral_target = 0.0
        elif action == 5:
            acceleration = -self.max_deceleration
            lateral_target = 0.0
        else:
            acceleration = 0.0
            lateral_target = (
                self.lane_width if action == 3
                else -self.lane_width if action == 4
                else 0.0
            )

        if action in (3, 4):
            acceleration = -0.3

        trajectory = []
        collision_cost = 0.0
        minimum_clearance = float("inf")
        previous_speed = speed

        steps = int(self.horizon / self.dt)

        for step in range(steps + 1):
            t = step * self.dt

            unconstrained_speed = self.clamp(
                speed + acceleration * t,
                0.0,
                self.max_speed,
            )

            if speed_cap is not None:
                current_speed = min(
                    unconstrained_speed,
                    max(0.0, speed_cap),
                )
            else:
                current_speed = unconstrained_speed

            # Integrate distance using the average of adjacent
            # bounded speeds so the trajectory matches its speeds.
            if step == 0:
                forward_x = 0.0
            else:
                forward_x = (
                    trajectory[-1]["x"]
                    + 0.5 * (previous_speed + current_speed) * self.dt
                )

            previous_speed = current_speed

            blend = self.clamp(t / 1.5, 0.0, 1.0)
            ego_y = lateral_target * (
                blend * blend * (3.0 - 2.0 * blend)
            )

            trajectory.append({
                "t": round(t, 2),
                "x": round(max(0.0, forward_x), 3),
                "y": round(ego_y, 3),
                "speed": round(current_speed, 3),
            })

            for obj in objects:
                # Constant-velocity prediction.
                ox = obj["x"] + obj["vx"] * t
                oy = obj["y"] + obj["vy"] * t

                dx = ox - forward_x
                dy = oy - ego_y

                longitudinal_gap = abs(dx)
                lateral_gap = abs(dy)

                expanded_margin = (
                    self.base_margin
                    + 0.5 * obj["position_uncertainty"]
                    + 0.25 * obj["velocity_uncertainty"] * t
                ) * math.sqrt(risk_scale)

                longitudinal_safe = max(
                    2.5, expanded_margin
                )

                lateral_safe = (
                    self.vehicle_width / 2.0
                    + 0.9
                    + 0.25 * expanded_margin
                )

                clearance = math.sqrt(dx * dx + dy * dy)
                minimum_clearance = min(
                    minimum_clearance, clearance
                )

                if (
                    longitudinal_gap < longitudinal_safe
                    and lateral_gap < lateral_safe
                ):
                    collision_cost += (
                        (
                            longitudinal_safe
                            - longitudinal_gap
                            + 0.1
                        )
                        * (
                            lateral_safe
                            - lateral_gap
                            + 0.1
                        )
                        * (1.0 + 0.2 * step)
                    )

        progress_cost = -trajectory[-1]["x"]
        comfort_cost = abs(acceleration) * 1.5
        lane_change_cost = 1.5 if action in (3, 4) else 0.0
        stop_cost = 2.0 if action == 5 else 0.0

        score = (
            8.0 * collision_cost
            + progress_cost
            + comfort_cost
            + lane_change_cost
            + stop_cost
        )

        # Without map/lane data, lateral actions are provisional.
        if action in (3, 4):
            score += 3.0

        final_speed = trajectory[-1]["speed"]

        return {
            "action": action,
            "action_name": ACTIONS[action],
            "score": score,
            "trajectory": trajectory,
            "target_speed": round(final_speed, 3),
            "minimum_clearance": (
                None if math.isinf(minimum_clearance)
                else round(minimum_clearance, 3)
            ),
            "collision_cost": round(collision_cost, 4),
        }

    def plan(self):
        state = self.latest_state

        if state is None:
            return

        now = time.time()

        if now - self.last_plan_time < 0.15:
            return

        self.last_plan_time = now

        ego = state.get("ego_state", {})

        speed = self.clamp(
            self.number(ego.get("speed"), 0.0),
            0.0,
            self.max_speed,
        )

        yaw = self.number(ego.get("yaw"), 0.0)

        objects = self.normalize_objects(state)
        risk_scale, event_active = self.get_risk_context(state)

        # First select the safest candidate using normal scoring.
        candidates = [
            self.simulate_candidate(
                action,
                speed,
                yaw,
                objects,
                risk_scale,
            )
            for action in range(6)
        ]

        candidates.sort(key=lambda candidate: candidate["score"])
        best = candidates[0]

        # Conservative fallback for major events.
        if event_active and best["action"] == 1:
            best = next(
                candidate
                for candidate in candidates
                if candidate["action"] == 2
            )

        original_target = best["target_speed"]

        feedback = self.get_feedback_ceiling(
            now,
            original_target,
        )

        # Never apply a feedback recommendation to a stop action.
        # A valid ceiling only reduces the selected action's speed.
        if (
            feedback["applied"]
            and best["action"] != 5
            and feedback["recommended_speed_ceiling"] is not None
        ):
            speed_cap = feedback["recommended_speed_ceiling"]

            best = self.simulate_candidate(
                best["action"],
                speed,
                yaw,
                objects,
                risk_scale,
                speed_cap=speed_cap,
            )

            best["score"] = round(best["score"], 4)

        output = {
            "timestamp": now,
            "planner": "hybrid_uncertainty_aware",
            "action": best["action"],
            "planner_action": best["action"],
            "action_name": best["action_name"],
            "target_speed": best["target_speed"],
            "reason": (
                "Lowest-scored candidate using predicted object motion, "
                "uncertainty-expanded clearance, progress and comfort."
            ),
            "risk_scale": round(risk_scale, 3),
            "event_active": event_active,
            "object_count": len(objects),
            "minimum_clearance": best["minimum_clearance"],
            "collision_cost": best["collision_cost"],
            "trajectory": best["trajectory"],
            "candidate_scores": [
                {
                    "action": candidate["action_name"],
                    "score": round(candidate["score"], 3),
                }
                for candidate in candidates
            ],
            "execution_feedback": {
                "applied": feedback["applied"],
                "reason": feedback["reason"],
                "feedback_age_sec": feedback["feedback_age_sec"],
                "original_target_speed": round(original_target, 3),
                "recommended_speed_ceiling": (
                    feedback["recommended_speed_ceiling"]
                ),
            },
            "safety_authority": "safety_supervisor",
        }

        msg = String()
        msg.data = json.dumps(output, separators=(",", ":"))
        self.publisher.publish(msg)

        feedback_text = (
            "applied"
            if feedback["applied"]
            else f"inactive:{feedback['reason']}"
        )

        self.get_logger().info(
            f"Planner | action={best['action_name']} | "
            f"speed={best['target_speed']:.2f} m/s | "
            f"objects={len(objects)} | risk={risk_scale:.2f} | "
            f"AI feedback={feedback_text}"
        )


def main(args=None):
    rclpy.init(args=args)
    node = HybridPlanner()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
