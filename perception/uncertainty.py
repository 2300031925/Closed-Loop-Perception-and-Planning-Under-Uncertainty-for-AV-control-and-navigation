#!/usr/bin/env python3

import json
import math
import random
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class UncertaintyNode(Node):

    def __init__(self):
        super().__init__("uncertainty_node")

        self.subscription = self.create_subscription(
            String,
            "/perception/state",
            self.perception_callback,
            10,
        )

        self.publisher = self.create_publisher(
            String,
            "/perception/uncertainty",
            10,
        )

        # Dynamic environmental simulation.
        self.weather_states = [
            "clear",
            "light_rain",
            "heavy_rain",
            "fog",
            "poor_visibility",
        ]

        self.current_weather = "clear"
        self.weather_factor = 1.0
        self.weather_severity = 0.0
        self.last_weather_change = time.time()

        # Dynamic road-condition simulation.
        self.road_conditions = [
            "dry",
            "wet",
            "slippery",
            "rough",
            "pothole",
            "debris",
            "uneven_surface",
        ]

        self.current_road_condition = "dry"
        self.road_factor = 1.0
        self.road_severity = 0.0
        self.last_road_change = time.time()

        # Sudden road/environment events.
        self.sudden_events = [
            "none",
            "sudden_braking",
            "road_obstacle",
            "lane_obstruction",
            "temporary_occlusion",
        ]

        self.current_event = "none"
        self.event_factor = 1.0
        self.event_severity = 0.0
        self.event_end_time = 0.0

        # Dynamic sensor-health state.
        self.sensor_health = {
            "camera": 1.0,
            "radar": 1.0,
            "lidar": 1.0,
            "imu": 1.0,
            "encoder": 1.0,
        }

        self.last_sensor_update = time.time()

        # ==================================================
        # Stochastic uncertainty scenario generator
        # ==================================================
        # This remains internal to the uncertainty module.
        # It introduces highly variable but bounded disturbances
        # instead of using a fixed uncertainty pattern.
        self.stochastic_modes = [
            "normal_variation",
            "measurement_noise",
            "sensor_stress",
            "temporary_occlusion",
            "information_delay",
            "mixed_disturbance",
        ]

        self.stochastic_mode = "normal_variation"
        self.stochastic_intensity = 0.0
        self.stochastic_factor = 1.0
        self.measurement_noise_factor = 1.0
        self.detection_instability = 0.0
        self.information_delay_factor = 1.0
        self.random_sensor_stress = 0.0
        self.randomized_sensor = "none"

        self.last_stochastic_change = time.time()
        self.next_stochastic_change = (
            self.last_stochastic_change
            + random.uniform(0.8, 2.8)
        )

        self.get_logger().info(
            "Uncertainty node started | "
            "subscribing to /perception/state"
        )

    @staticmethod
    def clamp(value, minimum, maximum):
        return max(minimum, min(maximum, value))

    @staticmethod
    def safe_float(value, default=0.0):
        try:
            value = float(value)
            if math.isfinite(value):
                return value
        except (TypeError, ValueError):
            pass
        return default

    @staticmethod
    def safe_int(value, default=0):
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    def update_environment(self):
        """
        Slowly and randomly change the simulated environment.
        The environment is not fixed during execution.
        """

        now = time.time()

        if now - self.last_weather_change >= random.uniform(15.0, 25.0):

            self.current_weather = random.choice(
                self.weather_states
            )

            weather_factors = {
                "clear": 1.0,
                "light_rain": 1.15,
                "heavy_rain": 1.40,
                "fog": 1.55,
                "poor_visibility": 1.70,
            }

            self.weather_factor = weather_factors[
                self.current_weather
            ]

            self.weather_severity = random.uniform(
                0.2,
                1.0,
            )

            self.last_weather_change = now

        if now - self.last_road_change >= random.uniform(
            3.0, 7.0
        ):
            self.current_road_condition = random.choice(
                self.road_conditions
            )

            road_factors = {
                "dry": 1.0,
                "wet": 1.15,
                "slippery": 1.35,
                "rough": 1.20,
                "pothole": 1.45,
                "debris": 1.50,
                "uneven_surface": 1.30,
            }

            self.road_factor = road_factors[
                self.current_road_condition
            ]

            self.road_severity = random.uniform(
                0.2,
                1.0,
            )

            self.last_road_change = now

        # Sudden events occur independently and last
        # for a randomly selected short duration.
        if now >= self.event_end_time:
            if random.random() < 0.12:
                self.current_event = random.choice(
                    self.sudden_events[1:]
                )
                self.event_severity = random.uniform(
                    0.4,
                    1.0,
                )
                self.event_factor = random.uniform(
                    1.25,
                    1.80,
                )
                self.event_end_time = (
                    now + random.uniform(4.0, 8.0)
                )
            else:
                self.current_event = "none"
                self.event_severity = 0.0
                self.event_factor = 1.0
                self.event_end_time = (
                    now + random.uniform(3.0, 6.0)
                )

    def update_stochastic_scenario(self):
        """
        Generate a highly variable stochastic uncertainty scenario.

        The generator changes independently from weather, road,
        sudden events, and sensor-health simulation. It does not
        directly replace the uncertainty estimate; instead it
        provides additional disturbance factors that are propagated
        into the uncertainty calculation.
        """

        now = time.time()

        if now < self.next_stochastic_change:
            return

        self.stochastic_mode = random.choices(
            self.stochastic_modes,
            weights=[
                0.18,
                0.20,
                0.16,
                0.14,
                0.12,
                0.20,
            ],
            k=1,
        )[0]

        # Broad stochastic intensity. Beta distribution gives
        # frequent moderate values while still allowing strong
        # disturbance cases.
        self.stochastic_intensity = random.betavariate(
            1.4,
            1.2,
        )

        self.measurement_noise_factor = (
            1.0
            + random.uniform(0.0, 1.8)
            * self.stochastic_intensity
        )

        self.detection_instability = (
            random.uniform(0.0, 0.25)
            * self.stochastic_intensity
        )

        self.information_delay_factor = (
            1.0
            + random.uniform(0.0, 0.9)
            * self.stochastic_intensity
        )

        self.random_sensor_stress = (
            random.uniform(0.0, 0.75)
            * self.stochastic_intensity
        )

        if self.stochastic_mode == "normal_variation":
            self.measurement_noise_factor = random.uniform(
                1.0,
                1.15,
            )

        elif self.stochastic_mode == "measurement_noise":
            self.measurement_noise_factor = random.uniform(
                1.25,
                2.80,
            )

        elif self.stochastic_mode == "sensor_stress":
            self.random_sensor_stress = random.uniform(
                0.45,
                0.95,
            )

        elif self.stochastic_mode == "temporary_occlusion":
            self.detection_instability = random.uniform(
                0.15,
                0.40,
            )

        elif self.stochastic_mode == "information_delay":
            self.information_delay_factor = random.uniform(
                1.25,
                2.00,
            )

        elif self.stochastic_mode == "mixed_disturbance":
            self.measurement_noise_factor = random.uniform(
                1.30,
                2.60,
            )
            self.detection_instability = random.uniform(
                0.10,
                0.35,
            )
            self.information_delay_factor = random.uniform(
                1.15,
                1.90,
            )
            self.random_sensor_stress = random.uniform(
                0.30,
                0.90,
            )

        # Select a sensor randomly for the current stochastic case.
        if random.random() < 0.65:
            self.randomized_sensor = random.choice(
                [
                    "camera",
                    "radar",
                    "lidar",
                    "imu",
                    "encoder",
                ]
            )
        else:
            self.randomized_sensor = "none"

        # Combined stochastic multiplier.
        self.stochastic_factor = (
            1.0
            + self.stochastic_intensity
            * random.uniform(0.15, 1.25)
        )

        self.last_stochastic_change = now

        self.next_stochastic_change = (
            now
            + random.uniform(0.8, 2.8)
        )

    def update_sensor_health(self):
        """
        Randomly simulate temporary sensor degradation.

        Sensors normally remain healthy, but occasional
        degradation increases the uncertainty contributed
        by that sensor.
        """

        now = time.time()

        if now - self.last_sensor_update >= random.uniform(
            2.0, 5.0
        ):

            for sensor in self.sensor_health:

                # Small natural variation.
                health = random.uniform(0.95, 1.0)

                # Occasional degradation/failure event.
                if random.random() < 0.08:
                    health = random.uniform(0.35, 0.75)

                self.sensor_health[sensor] = health

            self.last_sensor_update = now

    def source_reliability(self, sources):
        """
        Calculate reliability from the sensors contributing
        to an object track.
        """

        if not sources:
            return 0.5

        valid_health = []

        for source in sources:
            source_name = str(source).lower()

            for sensor, health in self.sensor_health.items():
                if sensor in source_name:
                    valid_health.append(health)

        if not valid_health:
            return 0.75

        return sum(valid_health) / len(valid_health)

    def calculate_object_uncertainty(self, obj):
        """
        Calculate dynamic position and velocity uncertainty
        for one tracked object.
        """

        confidence = self.clamp(
            self.safe_float(
                obj.get("confidence"),
                0.5,
            ),
            0.05,
            1.0,
        )

        hits = max(
            1,
            self.safe_int(obj.get("hits"), 1),
        )

        sources = obj.get("sources", [])

        reliability = self.source_reliability(
            sources
        )

        # Higher confidence and longer track persistence
        # reduce the base uncertainty.
        confidence_factor = 1.0 - confidence

        persistence_factor = 1.0 / math.sqrt(hits)

        # Environmental degradation.
        environment_factor = (
            self.weather_factor
            * self.road_factor
            * self.event_factor
        )

        # Sensor degradation.
        sensor_factor = 1.0 + (
            1.0 - reliability
        )

        # Internal stochastic scenario generator.
        stochastic_factor = (
            self.stochastic_factor
            * self.measurement_noise_factor
            * self.information_delay_factor
        )

        # Random stress on one selected sensor.
        if self.randomized_sensor != "none":
            source_text = " ".join(
                str(source).lower()
                for source in sources
            )

            if self.randomized_sensor in source_text:
                stochastic_factor *= (
                    1.0
                    + self.random_sensor_stress
                )

        # Simulate temporary detection instability without
        # deleting the perception object from the pipeline.
        if random.random() < self.detection_instability:
            stochastic_factor *= random.uniform(
                1.15,
                1.80,
            )

        # Small non-fixed stochastic component.
        random_factor = random.uniform(
            0.90,
            1.10,
        )

        position_uncertainty = (
            0.5
            + 2.0 * confidence_factor
            + persistence_factor
        )

        position_uncertainty *= (
            environment_factor
            * sensor_factor
            * stochastic_factor
            * random_factor
        )

        velocity_uncertainty = (
            0.25
            + 1.5 * confidence_factor
            + 0.5 * persistence_factor
        )

        velocity_uncertainty *= (
            environment_factor
            * sensor_factor
            * stochastic_factor
            * random.uniform(0.90, 1.10)
        )

        position_uncertainty = self.clamp(
            position_uncertainty,
            0.1,
            15.0,
        )

        velocity_uncertainty = self.clamp(
            velocity_uncertainty,
            0.05,
            8.0,
        )

        return {
            "position": position_uncertainty,
            "velocity": velocity_uncertainty,
            "confidence": confidence,
            "sensor_reliability": reliability,
        }

    def perception_callback(self, msg):

        try:
            perception_state = json.loads(msg.data)

            self.update_environment()
            self.update_sensor_health()
            self.update_stochastic_scenario()

            uncertain_objects = []

            for obj in perception_state.get(
                "objects",
                [],
            ):

                uncertainty = (
                    self.calculate_object_uncertainty(
                        obj
                    )
                )

                uncertain_object = {
                    "track_id": self.safe_int(
                        obj.get("track_id")
                    ),

                    "class": obj.get(
                        "class",
                        "unknown",
                    ),

                    "position": obj.get(
                        "position",
                        {},
                    ),

                    "velocity": obj.get(
                        "velocity",
                        {},
                    ),

                    "yaw": self.safe_float(
                        obj.get("yaw")
                    ),

                    "uncertainty": uncertainty,

                    "stochastic_effect": {
                        "mode": self.stochastic_mode,
                        "intensity": self.stochastic_intensity,
                        "factor": self.stochastic_factor,
                        "measurement_noise": (
                            self.measurement_noise_factor
                        ),
                        "detection_instability": (
                            self.detection_instability
                        ),
                        "information_delay": (
                            self.information_delay_factor
                        ),
                    },

                    "sources": obj.get(
                        "sources",
                        [],
                    ),

                    "hits": self.safe_int(
                        obj.get("hits")
                    ),
                }

                uncertain_objects.append(
                    uncertain_object
                )

            environment_factor = (
                self.weather_factor
                * self.road_factor
                * self.event_factor
            )

            environment_factor = (
                self.weather_factor
                * self.road_factor
                * self.event_factor
            )

            output_state = {
                "timestamp": perception_state.get(
                    "timestamp",
                    time.time(),
                ),

                "environment": {
                    "weather": {
                        "condition": self.current_weather,
                        "severity": self.weather_severity,
                        "factor": self.weather_factor,
                    },

                    "road": {
                        "condition": self.current_road_condition,
                        "severity": self.road_severity,
                        "factor": self.road_factor,
                    },

                    "sudden_event": {
                        "active": self.current_event != "none",
                        "type": self.current_event,
                        "severity": self.event_severity,
                        "factor": self.event_factor,
                    },

                    "combined_uncertainty_factor": (
                        environment_factor
                    ),
                },

                "sensor_health": self.sensor_health.copy(),

                "stochastic_scenario": {
                    "mode": self.stochastic_mode,
                    "intensity": self.stochastic_intensity,
                    "combined_factor": self.stochastic_factor,
                    "measurement_noise_factor": (
                        self.measurement_noise_factor
                    ),
                    "detection_instability": (
                        self.detection_instability
                    ),
                    "information_delay_factor": (
                        self.information_delay_factor
                    ),
                    "random_sensor": self.randomized_sensor,
                    "random_sensor_stress": (
                        self.random_sensor_stress
                    ),
                },

                "ego_state": perception_state.get(
                    "ego_state",
                    {},
                ),

                "objects": uncertain_objects,

                "object_count": len(
                    uncertain_objects
                ),
            }

            output = String()
            output.data = json.dumps(
                output_state,
                separators=(",", ":"),
            )

            self.publisher.publish(output)

            average_position_uncertainty = 0.0

            if uncertain_objects:
                average_position_uncertainty = (
                    sum(
                        obj["uncertainty"]["position"]
                        for obj in uncertain_objects
                    )
                    / len(uncertain_objects)
                )

            self.get_logger().info(
                f"Uncertainty state | "
                f"objects={len(uncertain_objects)} | "
                f"weather={self.current_weather} | "
                f"road={self.current_road_condition} | "
                f"event={self.current_event} | "
                f"stochastic={self.stochastic_mode} | "
                f"stochastic_factor="
                f"{self.stochastic_factor:.2f} | "
                f"avg_position_uncertainty="
                f"{average_position_uncertainty:.3f}"
            )

        except json.JSONDecodeError:
            self.get_logger().warning(
                "Invalid perception-state JSON received."
            )

        except Exception as exc:
            self.get_logger().error(
                f"Uncertainty processing error: {exc}"
            )


def main(args=None):
    rclpy.init(args=args)

    node = UncertaintyNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
