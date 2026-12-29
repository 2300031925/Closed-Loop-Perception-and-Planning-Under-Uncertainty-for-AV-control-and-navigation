
#!/usr/bin/env python3

import json
import math
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class MotionExecution(Node):
    """Stateful vehicle simulation controlled by safety-approved commands."""

    MAX_SPEED = 15.0                  # m/s
    MAX_STEERING_ANGLE = 25.0         # degrees
    WHEELBASE = 2.7                   # metres
    LANE_WIDTH = 3.5                  # metres

    MAX_ACCELERATION = 2.0            # m/s^2
    MAX_BRAKING_ACCELERATION = 5.0    # m/s^2
    CONTROLLED_DECELERATION = 1.5     # m/s^2

    SPEED_GAIN = 1.0
    LANE_HEADING_GAIN = 1.8
    MIN_LOOKAHEAD = 4.0               # metres

    COMMAND_TIMEOUT = 1.0             # seconds
    UPDATE_INTERVAL = 0.1              # seconds (10 Hz)

    ACTION_IDS = {
        0: "cruise",
        1: "accelerate",
        2: "decelerate",
        3: "keep_left",
        4: "keep_right",
        5: "stop",
    }

    VALID_ACTIONS = set(ACTION_IDS.values())

    def __init__(self):
        super().__init__("motion_execution")

        # Latest planner proposal
        self.planner_action = None
        self.planner_target_speed = 0.0
        self.planner_time = None

        # Latest safety-approved command
        self.supervisor_action = None
        self.supervisor_target_speed = 0.0
        self.supervisor_time = None
        self.supervisor_command_invalid = False

        # Simulated vehicle state
        # x: forward position, y: lateral position
        # Positive y and positive yaw represent leftward direction.
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.speed = 0.0
        self.acceleration = 0.0

        # Lane-change target persists until another lane-change
        # command changes it.
        self.target_lane = 0
        self.decelerate_target_speed = 0.0

        self.last_update_time = time.monotonic()
        self.last_logged_controls = None

        self.planner_subscription = self.create_subscription(
            String,
            "/decision/planner_intent",
            self.planner_callback,
            10,
        )

        self.supervisor_subscription = self.create_subscription(
            String,
            "/decision/safe_motion",
            self.supervisor_callback,
            10,
        )

        self.command_publisher = self.create_publisher(
            String,
            "/vehicle/actuator_commands",
            10,
        )

        self.state_publisher = self.create_publisher(
            String,
            "/vehicle/state",
            10,
        )

        self.timer = self.create_timer(
            self.UPDATE_INTERVAL,
            self.update_vehicle,
        )

        self.get_logger().info(
            "Motion Execution with lane and vehicle-state feedback started."
        )
        self.get_logger().info(
            "Planner input: /decision/planner_intent"
        )
        self.get_logger().info(
            "Supervisor input: /decision/safe_motion"
        )
        self.get_logger().info(
            "Actuator output: /vehicle/actuator_commands"
        )
        self.get_logger().info(
            "Vehicle state output: /vehicle/state"
        )

    @staticmethod
    def clamp(value, minimum, maximum):
        return max(minimum, min(value, maximum))

    @staticmethod
    def wrap_angle(angle):
        return math.atan2(math.sin(angle), math.cos(angle))

    def current_lane(self):
        """Estimate the lane from lateral position."""
        return int(round(self.y / self.LANE_WIDTH))

    def parse_command(self, message):
        """Validate JSON and extract the action and target speed."""

        data = json.loads(message.data)

        if not isinstance(data, dict):
            raise ValueError("Command must be a JSON object")

        action = data.get("action_name", data.get("action"))

        if isinstance(action, int) and not isinstance(action, bool):
            action = self.ACTION_IDS.get(action)

        if not isinstance(action, str):
            raise ValueError("Missing or invalid action_name")

        action = action.strip().lower()

        aliases = {
            "lane_shift_left": "keep_left",
            "lane_shift_right": "keep_right",
        }
        action = aliases.get(action, action)

        if action not in self.VALID_ACTIONS:
            raise ValueError(f"Unsupported action: {action}")

        target_speed = data.get("target_speed", 0.0)

        if isinstance(target_speed, bool):
            raise ValueError("target_speed must be numeric")

        target_speed = float(target_speed)

        if not math.isfinite(target_speed):
            raise ValueError("target_speed must be finite")

        target_speed = self.clamp(
            target_speed,
            0.0,
            self.MAX_SPEED,
        )

        if action == "stop":
            target_speed = 0.0

        return action, target_speed

    def planner_callback(self, message):
        """Store the latest planner proposal without executing it directly."""

        try:
            action, target_speed = self.parse_command(message)

            self.planner_action = action
            self.planner_target_speed = target_speed
            self.planner_time = time.monotonic()

        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self.get_logger().warning(
                f"Invalid planner command: {error}"
            )

    def supervisor_callback(self, message):
        """Store the supervisor command and process action transitions."""

        try:
            action, target_speed = self.parse_command(message)
            now = time.monotonic()

            previous_action = self.supervisor_action

            # Start a new lane target only when a new lane-change action
            # is received. Repeated messages do not restart the manoeuvre.
            if action != previous_action:
                if action == "keep_left":
                    self.target_lane = self.current_lane() + 1

                elif action == "keep_right":
                    self.target_lane = self.current_lane() - 1

                if action == "decelerate":
                    # If the requested target is not below current speed,
                    # request a modest reduction from the entry speed.
                    if target_speed < self.speed - 0.2:
                        self.decelerate_target_speed = target_speed
                    else:
                        self.decelerate_target_speed = max(
                            0.0,
                            self.speed - 1.0,
                        )

            self.supervisor_action = action
            self.supervisor_target_speed = target_speed
            self.supervisor_time = now
            self.supervisor_command_invalid = False

        except (ValueError, TypeError, json.JSONDecodeError) as error:
            # Never bypass an invalid safety command with planner output.
            self.supervisor_action = None
            self.supervisor_time = None
            self.supervisor_command_invalid = True

            self.get_logger().error(
                f"Invalid supervisor command; fail-safe stop: {error}"
            )

    def calculate_steering(self, action):
        """Steer toward a target lane using lateral and heading feedback."""

        if action not in ("keep_left", "keep_right"):
            return 0.0

        target_y = self.target_lane * self.LANE_WIDTH
        lateral_error = target_y - self.y

        lookahead = max(
            self.MIN_LOOKAHEAD,
            self.speed * 1.5,
        )

        # Desired heading points toward the target lane centre.
        desired_yaw = math.atan2(lateral_error, lookahead)
        heading_error = self.wrap_angle(desired_yaw - self.yaw)

        # Steering convention retained:
        # negative = left; positive = right.
        steering_angle = (
            -self.LANE_HEADING_GAIN
            * math.degrees(heading_error)
        )

        return self.clamp(
            steering_angle,
            -self.MAX_STEERING_ANGLE,
            self.MAX_STEERING_ANGLE,
        )

    def calculate_acceleration(self, action, target_speed):
        """Calculate longitudinal acceleration for the approved action."""

        if action == "stop":
            return -self.MAX_BRAKING_ACCELERATION

        if action == "decelerate":
            # A decelerate action should reduce speed toward a lower
            # target rather than silently becoming a cruise command.
            speed_error = self.decelerate_target_speed - self.speed

            if speed_error < -0.05:
                return self.clamp(
                    self.SPEED_GAIN * speed_error,
                    -self.CONTROLLED_DECELERATION,
                    0.0,
                )

            return 0.0

        speed_error = target_speed - self.speed
        desired_acceleration = self.SPEED_GAIN * speed_error

        if action == "accelerate" and speed_error > 0.2:
            desired_acceleration = max(
                desired_acceleration,
                0.6,
            )

        return self.clamp(
            desired_acceleration,
            -self.MAX_BRAKING_ACCELERATION,
            self.MAX_ACCELERATION,
        )

    def integrate_vehicle_state(self, steering_angle, commanded_acceleration, dt):
        """Advance the simulated vehicle using a kinematic bicycle model."""

        previous_speed = self.speed

        self.speed += commanded_acceleration * dt
        self.speed = self.clamp(
            self.speed,
            0.0,
            self.MAX_SPEED,
        )

        self.acceleration = (self.speed - previous_speed) / dt

        # Use average speed over the integration interval.
        average_speed = 0.5 * (previous_speed + self.speed)

        steering_rad = math.radians(steering_angle)

        # Negative steering produces positive yaw (left turn).
        yaw_rate = (
            -average_speed
            / self.WHEELBASE
            * math.tan(steering_rad)
        )

        self.yaw = self.wrap_angle(self.yaw + yaw_rate * dt)

        self.x += average_speed * math.cos(self.yaw) * dt
        self.y += average_speed * math.sin(self.yaw) * dt

    def publish_json(self, publisher, data):
        message = String()
        message.data = json.dumps(data)
        publisher.publish(message)

    def update_vehicle(self):
        """Apply safe commands, update vehicle state, and publish outputs."""

        now = time.monotonic()
        elapsed = now - self.last_update_time
        self.last_update_time = now

        # Avoid unrealistic jumps after a scheduling delay.
        dt = self.clamp(elapsed, 0.001, 0.2)

        supervisor_fresh = (
            self.supervisor_time is not None
            and now - self.supervisor_time <= self.COMMAND_TIMEOUT
        )

        planner_fresh = (
            self.planner_time is not None
            and now - self.planner_time <= self.COMMAND_TIMEOUT
        )

        # The Safety Supervisor remains authoritative.
        if supervisor_fresh:
            action = self.supervisor_action
            target_speed = self.supervisor_target_speed
            source = "safety_supervisor"
            status = "active"
        else:
            action = "stop"
            target_speed = 0.0
            source = "failsafe"

            if self.supervisor_command_invalid:
                status = "invalid_supervisor_command"
            elif self.supervisor_time is None:
                status = "waiting_for_supervisor"
            else:
                status = "stale_supervisor_command"

        steering_angle = self.calculate_steering(action)

        desired_acceleration = self.calculate_acceleration(
            action,
            target_speed,
        )

        self.integrate_vehicle_state(
            steering_angle,
            desired_acceleration,
            dt,
        )

        # Convert the commanded longitudinal action into simulated pedals.
        if action == "stop":
            accelerator = 0.0
            brake = 1.0

        elif desired_acceleration > 0.0:
            accelerator = self.clamp(
                desired_acceleration / self.MAX_ACCELERATION,
                0.0,
                1.0,
            )
            brake = 0.0

        elif desired_acceleration < 0.0:
            accelerator = 0.0
            brake = self.clamp(
                -desired_acceleration / self.MAX_BRAKING_ACCELERATION,
                0.0,
                1.0,
            )

        else:
            accelerator = 0.0
            brake = 0.0

        # Actuator output
        actuator_output = {
            "timestamp": time.time(),
            "source": source,
            "status": status,
            "action_name": action,
            "planner_action": self.planner_action,
            "planner_command_fresh": planner_fresh,
            "steering_angle_deg": round(steering_angle, 3),
            "accelerator": round(accelerator, 3),
            "brake": round(brake, 3),
            "target_speed": round(target_speed, 3),
            "command_type": "simulated_actuator_commands",
        }

        # Vehicle state output
        state_output = {
            "timestamp": time.time(),
            "source": "motion_execution_simulation",
            "status": status,
            "simulated": True,
            "x_m": round(self.x, 4),
            "y_m": round(self.y, 4),
            "yaw_rad": round(self.yaw, 5),
            "yaw_deg": round(math.degrees(self.yaw), 3),
            "speed_mps": round(self.speed, 3),
            "speed_kmh": round(self.speed * 3.6, 3),
            "acceleration_mps2": round(self.acceleration, 3),
            "lane_index": self.current_lane(),
            "target_lane": self.target_lane,
            "lane_error_m": round(
                self.target_lane * self.LANE_WIDTH - self.y,
                3,
            ),
            "steering_angle_deg": round(steering_angle, 3),
            "accelerator": round(accelerator, 3),
            "brake": round(brake, 3),
            "action_name": action,
            "target_speed_mps": round(target_speed, 3),
        }

        self.publish_json(
            self.command_publisher,
            actuator_output,
        )
        self.publish_json(
            self.state_publisher,
            state_output,
        )

        # Log only when meaningful state or command values change.
        controls = (
            action,
            source,
            status,
            round(self.speed, 1),
            round(self.x, 1),
            round(self.y, 1),
            round(math.degrees(self.yaw), 1),
            round(steering_angle, 1),
            round(accelerator, 2),
            round(brake, 2),
        )

        if controls != self.last_logged_controls:
            self.get_logger().info(
                f"Action={action} | Source={source} | Status={status} | "
                f"Speed={self.speed:.2f} m/s "
                f"({self.speed * 3.6:.1f} km/h) | "
                f"Position=({self.x:.2f}, {self.y:.2f}) m | "
                f"Heading={math.degrees(self.yaw):.1f} deg | "
                f"Lane={self.current_lane()} "
                f"(target={self.target_lane}) | "
                f"Steering={steering_angle:.2f} deg | "
                f"Throttle={accelerator:.2f} | Brake={brake:.2f}"
            )
            self.last_logged_controls = controls


def main(args=None):
    rclpy.init(args=args)
    node = MotionExecution()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
