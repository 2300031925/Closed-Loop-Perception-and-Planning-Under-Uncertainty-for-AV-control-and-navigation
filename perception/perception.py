#!/usr/bin/env python3

import json
import math

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class PerceptionNode(Node):

    def __init__(self):
        super().__init__("perception_node")

        self.subscription = self.create_subscription(
            String,
            "/perception/world_model",
            self.world_model_callback,
            10,
        )

        self.publisher = self.create_publisher(
            String,
            "/perception/state",
            10,
        )

        self.get_logger().info(
            "Perception node started | "
            "subscribing to /perception/world_model"
        )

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

    def extract_object_features(self, obj):
        """
        Extract only the features required by downstream
        uncertainty estimation, prediction and planning.
        """

        position = obj.get("position", {})
        velocity = obj.get("velocity", {})
        dimensions = obj.get("dimensions", {})
        uncertainty = obj.get("uncertainty", {})

        extracted = {
            "track_id": self.safe_int(obj.get("track_id")),
            "class": obj.get("class", "unknown"),

            "position": {
                "x": self.safe_float(position.get("x")),
                "y": self.safe_float(position.get("y")),
            },

            "velocity": {
                "vx": self.safe_float(velocity.get("vx")),
                "vy": self.safe_float(velocity.get("vy")),
            },

            "dimensions": {
                "length": self.safe_float(dimensions.get("length")),
                "width": self.safe_float(dimensions.get("width")),
                "height": self.safe_float(dimensions.get("height")),
            },

            "yaw": self.safe_float(obj.get("yaw")),

            "confidence": self.safe_float(
                obj.get("confidence")
            ),

            "uncertainty": {
                "position": self.safe_float(
                    uncertainty.get("position")
                ),
                "velocity": self.safe_float(
                    uncertainty.get("velocity")
                ),
            },

            "sources": obj.get("sources", []),
            "hits": self.safe_int(obj.get("hits")),
        }

        return extracted

    def extract_ego_state(self, ego):
        """
        Keep the ego-state variables relevant to
        uncertainty estimation and downstream planning.
        """

        position = ego.get("position", {})
        velocity = ego.get("velocity", {})

        vx = self.safe_float(velocity.get("x"))
        vy = self.safe_float(velocity.get("y"))
        vz = self.safe_float(velocity.get("z"))

        speed = math.sqrt(
            vx * vx +
            vy * vy +
            vz * vz
        )

        return {
            "position": {
                "x": self.safe_float(position.get("x")),
                "y": self.safe_float(position.get("y")),
            },

            "velocity": {
                "x": vx,
                "y": vy,
                "z": vz,
            },

            "speed": speed,

            "yaw": self.safe_float(
                ego.get("yaw")
            ),

            "yaw_rate": self.safe_float(
                ego.get("yaw_rate")
            ),
        }

    def world_model_callback(self, msg):
        try:
            world_model = json.loads(msg.data)

            objects = world_model.get("objects", [])
            ego_vehicle = world_model.get("ego_vehicle", {})

            perception_state = {
                "timestamp": world_model.get("timestamp"),

                "ego_state": self.extract_ego_state(
                    ego_vehicle
                ),

                "objects": [
                    self.extract_object_features(obj)
                    for obj in objects
                ],

                "object_count": len(objects),
            }

            output = String()
            output.data = json.dumps(
                perception_state,
                separators=(",", ":")
            )

            self.publisher.publish(output)

            self.get_logger().info(
                f"Perception state | "
                f"objects={len(objects)} | "
                f"ego_speed="
                f"{perception_state['ego_state']['speed']:.3f} m/s"
            )

        except json.JSONDecodeError:
            self.get_logger().warning(
                "Invalid world-model JSON received."
            )

        except Exception as exc:
            self.get_logger().error(
                f"Perception processing error: {exc}"
            )


def main(args=None):
    rclpy.init(args=args)

    node = PerceptionNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
