#!/usr/bin/env python3

import json
import math
import time

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String


class SensorFusionNode(Node):

    def __init__(self):
        super().__init__("sensor_fusion_node")

        # ============================================================
        # Latest sensor measurements
        # ============================================================

        self.camera_data = None
        self.radar_data = None
        self.lidar_data = None
        self.imu_data = None
        self.encoder_data = None

        self.sensor_status = {
            "camera": False,
            "radar": False,
            "lidar": False,
            "imu": False,
            "encoder": False,
        }

        self.sensor_last_update = {
            "camera": 0.0,
            "radar": 0.0,
            "lidar": 0.0,
            "imu": 0.0,
            "encoder": 0.0,
        }

        # ============================================================
        # Ego vehicle state
        # ============================================================

        self.ego_state = {
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "vx": 0.0,
            "vy": 0.0,
            "vz": 0.0,
            "yaw": 0.0,
            "yaw_rate": 0.0,
        }

        self.previous_fusion_time = time.monotonic()

        # ============================================================
        # Persistent object tracks
        # ============================================================

        self.tracks = {}
        self.next_track_id = 0

        # Radar-LiDAR association threshold
        self.sensor_association_distance = 8.0

        # Track-to-track persistence threshold
        self.track_association_distance = 4.0

        # ============================================================
        # Local world model
        # ============================================================

        self.world_model = {
            "timestamp": 0.0,
            "frame_id": "world",

            "ego_vehicle": {
                "position": {
                    "x": 0.0,
                    "y": 0.0,
                    "z": 0.0,
                },
                "velocity": {
                    "x": 0.0,
                    "y": 0.0,
                    "z": 0.0,
                },
                "yaw": 0.0,
                "yaw_rate": 0.0,
            },

            "objects": [],

            "map": {
                "type": "local_world_map",
                "frame_id": "world",
                "origin": {
                    "x": 0.0,
                    "y": 0.0,
                    "z": 0.0,
                },
                "ego_position": {
                    "x": 0.0,
                    "y": 0.0,
                    "z": 0.0,
                },
            },

            "camera_context": {
                "object_count": 0,
                "average_confidence": 0.0,
                "classes": [],
            },

            "sensors": {
                "camera": {"active": False, "last_update": 0.0},
                "radar": {"active": False, "last_update": 0.0},
                "lidar": {"active": False, "last_update": 0.0},
                "imu": {"active": False, "last_update": 0.0},
                "encoder": {"active": False, "last_update": 0.0},
            },
        }

        # ============================================================
        # ROS 2 subscriptions
        # ============================================================

        self.camera_subscription = self.create_subscription(
            String,
            "/sensor_fusion/camera_detections",
            self.camera_callback,
            10,
        )

        self.radar_subscription = self.create_subscription(
            String,
            "/sensor_fusion/radar_detections",
            self.radar_callback,
            10,
        )

        self.lidar_subscription = self.create_subscription(
            String,
            "/sensor_fusion/lidar_detections",
            self.lidar_callback,
            10,
        )

        self.imu_subscription = self.create_subscription(
            String,
            "/sensor_fusion/imu_state",
            self.imu_callback,
            10,
        )

        self.encoder_subscription = self.create_subscription(
            String,
            "/sensor_fusion/encoder_state",
            self.encoder_callback,
            10,
        )

        # ============================================================
        # World-model publisher
        # ============================================================

        self.world_model_publisher = self.create_publisher(
            String,
            "/perception/world_model",
            10,
        )

        # 0.3 seconds = approximately 3.3 Hz.
        self.fusion_timer = self.create_timer(
            0.3,
            self.fusion_update,
        )

        self.get_logger().info("Sensor Fusion Node started.")
        self.get_logger().info("Radar + LiDAR geometric fusion enabled.")
        self.get_logger().info("Persistent object tracking enabled.")
        self.get_logger().info(
            "Camera is used as semantic context because its current "
            "output is image-space only."
        )

    # ================================================================
    # Generic JSON parser
    # ================================================================

    def parse_sensor_message(self, msg, sensor_name):

        try:
            data = json.loads(msg.data)

            self.sensor_status[sensor_name] = True
            self.sensor_last_update[sensor_name] = time.time()

            return data

        except Exception as error:

            self.get_logger().error(
                f"{sensor_name} JSON error: {error}"
            )

            return None

    # ================================================================
    # Sensor callbacks
    # ================================================================

    def camera_callback(self, msg):

        data = self.parse_sensor_message(
            msg,
            "camera",
        )

        if data is not None:
            self.camera_data = data

    def radar_callback(self, msg):

        data = self.parse_sensor_message(
            msg,
            "radar",
        )

        if data is not None:
            self.radar_data = data

    def lidar_callback(self, msg):

        data = self.parse_sensor_message(
            msg,
            "lidar",
        )

        if data is not None:
            self.lidar_data = data

    def imu_callback(self, msg):

        data = self.parse_sensor_message(
            msg,
            "imu",
        )

        if data is not None:
            self.imu_data = data

    def encoder_callback(self, msg):

        data = self.parse_sensor_message(
            msg,
            "encoder",
        )

        if data is not None:
            self.encoder_data = data

    # ================================================================
    # Helper
    # ================================================================

    @staticmethod
    def get_value(data, *keys, default=0.0):

        current = data

        for key in keys:

            if not isinstance(current, dict):
                return default

            if key not in current:
                return default

            current = current[key]

        try:
            return float(current)

        except (TypeError, ValueError):
            return default

    @staticmethod
    def distance_3d(a, b):

        # Radar and LiDAR may have larger vertical measurement
        # differences. For object association, use horizontal
        # ground-plane distance as the primary geometric gate.
        return math.sqrt(
            (a["x"] - b["x"]) ** 2
            + (a["y"] - b["y"]) ** 2
        )

    @staticmethod
    def weighted_average(a, b, wa, wb):

        total = wa + wb

        if total <= 0.0:
            return (a + b) / 2.0

        return (a * wa + b * wb) / total

    # ================================================================
    # Ego vehicle state
    # ================================================================

    def update_ego_state(self):

        now = time.monotonic()
        dt = now - self.previous_fusion_time

        if dt <= 0.0 or dt > 1.0:
            dt = 0.3

        self.previous_fusion_time = now

        # Encoder -> vehicle speed
        if self.encoder_data is not None:

            vehicle_speed = self.get_value(
                self.encoder_data,
                "vehicle_speed",
                default=0.0,
            )

            self.ego_state["vx"] = vehicle_speed

        # IMU -> yaw rate
        if self.imu_data is not None:

            yaw_rate = self.get_value(
                self.imu_data,
                "angular_velocity",
                "gz",
                default=0.0,
            )

            self.ego_state["yaw_rate"] = yaw_rate

        # Integrate yaw
        self.ego_state["yaw"] += (
            self.ego_state["yaw_rate"] * dt
        )

        self.ego_state["yaw"] = math.atan2(
            math.sin(self.ego_state["yaw"]),
            math.cos(self.ego_state["yaw"]),
        )

        # Propagate local position
        self.ego_state["x"] += (
            self.ego_state["vx"]
            * math.cos(self.ego_state["yaw"])
            * dt
        )

        self.ego_state["y"] += (
            self.ego_state["vx"]
            * math.sin(self.ego_state["yaw"])
            * dt
        )

    # ================================================================
    # Detection extraction
    # ================================================================

    @staticmethod
    def extract_detection_list(data):

        if data is None:
            return []

        if isinstance(data, list):
            return data

        if isinstance(data, dict):

            for key in (
                "detections",
                "objects",
                "targets",
                "results",
            ):

                value = data.get(key)

                if isinstance(value, list):
                    return value

            # Radar publishes one object directly.
            if "position" in data and "sensor" in data:
                return [data]

        return []

    # ================================================================
    # Camera semantic context
    # ================================================================

    def camera_context(self):

        detections = self.extract_detection_list(
            self.camera_data
        )

        if not detections:
            return {
                "object_count": 0,
                "average_confidence": 0.0,
                "classes": [],
            }

        confidences = []
        classes = []

        for detection in detections:

            confidence = self.get_value(
                detection,
                "confidence",
                default=0.0,
            )

            class_name = detection.get(
                "class_name",
                detection.get(
                    "class",
                    "unknown",
                ),
            )

            confidences.append(confidence)

            if class_name not in classes:
                classes.append(class_name)

        average_confidence = (
            sum(confidences) / len(confidences)
            if confidences
            else 0.0
        )

        return {
            "object_count": len(detections),
            "average_confidence": average_confidence,
            "classes": classes,
        }

    # ================================================================
    # Radar observations
    # ================================================================

    def radar_objects(self):

        objects = []

        for detection in self.extract_detection_list(
            self.radar_data
        ):

            position = detection.get(
                "position",
                {},
            )

            velocity = detection.get(
                "velocity",
                {},
            )

            objects.append(
                {
                    "source": "radar",
                    "sensor_id": detection.get(
                        "object_id",
                        -1,
                    ),

                    "confidence": self.get_value(
                        detection,
                        "confidence",
                        default=0.0,
                    ),

                    "position": {
                        "x": self.get_value(
                            position,
                            "x",
                            default=0.0,
                        ),
                        "y": self.get_value(
                            position,
                            "y",
                            default=0.0,
                        ),
                        "z": self.get_value(
                            position,
                            "z",
                            default=0.0,
                        ),
                    },

                    "velocity": {
                        "x": self.get_value(
                            velocity,
                            "vx",
                            default=0.0,
                        ),
                        "y": self.get_value(
                            velocity,
                            "vy",
                            default=0.0,
                        ),
                        "z": self.get_value(
                            velocity,
                            "vz",
                            default=0.0,
                        ),
                    },

                    "range": self.get_value(
                        detection,
                        "range",
                        default=0.0,
                    ),

                    "radial_velocity": self.get_value(
                        detection,
                        "radial_velocity",
                        default=0.0,
                    ),
                }
            )

        return objects

    # ================================================================
    # LiDAR observations
    # ================================================================

    def lidar_objects(self):

        objects = []

        for detection in self.extract_detection_list(
            self.lidar_data
        ):

            objects.append(
                {
                    "source": "lidar",
                    "sensor_id": detection.get(
                        "object_id",
                        -1,
                    ),

                    "class_id": detection.get(
                        "class_id",
                        -1,
                    ),

                    "class_name": detection.get(
                        "class_name",
                        "unknown",
                    ),

                    "confidence": self.get_value(
                        detection,
                        "confidence",
                        default=0.0,
                    ),

                    "position": {
                        "x": self.get_value(
                            detection,
                            "x",
                            default=0.0,
                        ),
                        "y": self.get_value(
                            detection,
                            "y",
                            default=0.0,
                        ),
                        "z": self.get_value(
                            detection,
                            "z",
                            default=0.0,
                        ),
                    },

                    "dimensions": {
                        "width": self.get_value(
                            detection,
                            "width",
                            default=0.0,
                        ),
                        "length": self.get_value(
                            detection,
                            "length",
                            default=0.0,
                        ),
                        "height": self.get_value(
                            detection,
                            "height",
                            default=0.0,
                        ),
                    },

                    "yaw": self.get_value(
                        detection,
                        "yaw",
                        default=0.0,
                    ),
                }
            )

        return objects

    # ================================================================
    # Radar-LiDAR measurement association
    # ================================================================

    def associate_radar_lidar(
        self,
        radar_objects,
        lidar_objects,
    ):

        fused_measurements = []

        used_lidar = set()

        for radar in radar_objects:

            best_lidar = None
            best_index = -1
            best_distance = float("inf")

            for index, lidar in enumerate(lidar_objects):

                if index in used_lidar:
                    continue

                distance = self.distance_3d(
                    radar["position"],
                    lidar["position"],
                )

                if (
                    distance
                    < self.sensor_association_distance
                    and distance < best_distance
                ):
                    best_distance = distance
                    best_lidar = lidar
                    best_index = index

            if best_lidar is not None:

                used_lidar.add(best_index)

                radar_conf = max(
                    radar["confidence"],
                    0.01,
                )

                lidar_conf = max(
                    best_lidar["confidence"],
                    0.01,
                )

                fused_position = {
                    "x": self.weighted_average(
                        radar["position"]["x"],
                        best_lidar["position"]["x"],
                        radar_conf,
                        lidar_conf,
                    ),
                    "y": self.weighted_average(
                        radar["position"]["y"],
                        best_lidar["position"]["y"],
                        radar_conf,
                        lidar_conf,
                    ),
                    "z": self.weighted_average(
                        radar["position"]["z"],
                        best_lidar["position"]["z"],
                        radar_conf,
                        lidar_conf,
                    ),
                }

                fused_measurements.append(
                    {
                        "source": "radar+lidar",
                        "sources": [
                            "radar",
                            "lidar",
                        ],
                        "position": fused_position,
                        "velocity": radar["velocity"],
                        "class_name": best_lidar["class_name"],
                        "class_id": best_lidar["class_id"],
                        "confidence": min(
                            1.0,
                            0.5
                            * (
                                radar["confidence"]
                                + best_lidar["confidence"]
                            )
                            + 0.1,
                        ),
                        "dimensions": best_lidar[
                            "dimensions"
                        ],
                        "yaw": best_lidar["yaw"],
                        "sensor_distance": best_distance,
                        "radar_range": radar["range"],
                    }
                )

            else:

                fused_measurements.append(
                    {
                        "source": "radar",
                        "sources": ["radar"],
                        "position": radar["position"],
                        "velocity": radar["velocity"],
                        "class_name": "unknown",
                        "class_id": -1,
                        "confidence": radar["confidence"],
                        "dimensions": {},
                        "yaw": 0.0,
                        "sensor_distance": None,
                        "radar_range": radar["range"],
                    }
                )

        # Add unmatched LiDAR detections.
        for index, lidar in enumerate(lidar_objects):

            if index in used_lidar:
                continue

            fused_measurements.append(
                {
                    "source": "lidar",
                    "sources": ["lidar"],
                    "position": lidar["position"],
                    "velocity": {
                        "x": 0.0,
                        "y": 0.0,
                        "z": 0.0,
                    },
                    "class_name": lidar["class_name"],
                    "class_id": lidar["class_id"],
                    "confidence": lidar["confidence"],
                    "dimensions": lidar["dimensions"],
                    "yaw": lidar["yaw"],
                    "sensor_distance": None,
                    "radar_range": None,
                }
            )

        return fused_measurements

    # ================================================================
    # Persistent tracking
    # ================================================================

    def update_tracks(self, measurements):

        now = time.time()

        # Predict existing tracks using their current velocity.
        for track in self.tracks.values():

            dt = now - track["last_update"]

            if dt <= 0.0 or dt > 2.0:
                dt = 0.3

            track["position"]["x"] += (
                track["velocity"]["x"] * dt
            )

            track["position"]["y"] += (
                track["velocity"]["y"] * dt
            )

            track["position"]["z"] += (
                track["velocity"]["z"] * dt
            )

        matched_tracks = set()

        for measurement in measurements:

            best_track_id = None
            best_distance = float("inf")

            for track_id, track in self.tracks.items():

                if track_id in matched_tracks:
                    continue

                distance = self.distance_3d(
                    measurement["position"],
                    track["position"],
                )

                if (
                    distance < self.track_association_distance
                    and distance < best_distance
                ):
                    best_distance = distance
                    best_track_id = track_id

            if best_track_id is None:

                track_id = self.next_track_id
                self.next_track_id += 1

                self.tracks[track_id] = {
                    "track_id": track_id,
                    "position": dict(
                        measurement["position"]
                    ),
                    "velocity": dict(
                        measurement["velocity"]
                    ),
                    "class_name": measurement[
                        "class_name"
                    ],
                    "class_id": measurement[
                        "class_id"
                    ],
                    "dimensions": dict(
                        measurement["dimensions"]
                    ),
                    "yaw": measurement["yaw"],
                    "confidence": measurement[
                        "confidence"
                    ],
                    "sources": list(
                        measurement["sources"]
                    ),
                    "hits": 1,
                    "age": 1,
                    "last_update": now,
                    "position_uncertainty": (
                        2.0
                        if len(
                            measurement["sources"]
                        ) == 1
                        else max(
                            0.25,
                            measurement[
                                "sensor_distance"
                            ]
                            if measurement[
                                "sensor_distance"
                            ] is not None
                            else 0.5,
                        )
                    ),
                }

                matched_tracks.add(track_id)

            else:

                track = self.tracks[best_track_id]

                alpha = 0.65

                track["position"]["x"] = (
                    alpha
                    * measurement["position"]["x"]
                    + (1.0 - alpha)
                    * track["position"]["x"]
                )

                track["position"]["y"] = (
                    alpha
                    * measurement["position"]["y"]
                    + (1.0 - alpha)
                    * track["position"]["y"]
                )

                track["position"]["z"] = (
                    alpha
                    * measurement["position"]["z"]
                    + (1.0 - alpha)
                    * track["position"]["z"]
                )

                # Radar supplies the useful velocity estimate.
                if "radar" in measurement["sources"]:

                    track["velocity"] = dict(
                        measurement["velocity"]
                    )

                if (
                    measurement["class_name"]
                    != "unknown"
                ):
                    track["class_name"] = (
                        measurement["class_name"]
                    )

                    track["class_id"] = (
                        measurement["class_id"]
                    )

                if measurement["dimensions"]:
                    track["dimensions"] = dict(
                        measurement["dimensions"]
                    )

                track["yaw"] = measurement["yaw"]

                track["confidence"] = min(
                    1.0,
                    0.6 * track["confidence"]
                    + 0.4 * measurement["confidence"],
                )

                track["sources"] = sorted(
                    set(
                        track["sources"]
                        + measurement["sources"]
                    )
                )

                track["hits"] += 1
                track["age"] += 1
                track["last_update"] = now

                if len(track["sources"]) >= 2:
                    track["position_uncertainty"] = max(
                        0.25,
                        best_distance,
                    )
                else:
                    track["position_uncertainty"] = 2.0

                matched_tracks.add(best_track_id)

        # Remove stale tracks.
        stale_tracks = []

        for track_id, track in self.tracks.items():

            if now - track["last_update"] > 2.0:
                stale_tracks.append(track_id)

        for track_id in stale_tracks:
            del self.tracks[track_id]

        return list(self.tracks.values())

    # ================================================================
    # Build fused object list
    # ================================================================

    def fuse_objects(self):

        radar = self.radar_objects()
        lidar = self.lidar_objects()

        measurements = self.associate_radar_lidar(
            radar,
            lidar,
        )

        tracks = self.update_tracks(
            measurements
        )

        objects = []

        for track in tracks:

            objects.append(
                {
                    "track_id": track["track_id"],
                    "class_id": track["class_id"],
                    "class_name": track["class_name"],
                    "position": track["position"],
                    "velocity": track["velocity"],
                    "dimensions": track["dimensions"],
                    "yaw": track["yaw"],
                    "confidence": round(
                        track["confidence"],
                        4,
                    ),
                    "uncertainty": {
                        "position_std_m": round(
                            track[
                                "position_uncertainty"
                            ],
                            3,
                        ),
                    },
                    "sources": track["sources"],
                    "hits": track["hits"],
                }
            )

        return objects

    # ================================================================
    # Build world model
    # ================================================================

    def build_world_model(self):

        self.update_ego_state()

        ego = self.ego_state

        self.world_model["timestamp"] = time.time()

        self.world_model["ego_vehicle"] = {
            "position": {
                "x": ego["x"],
                "y": ego["y"],
                "z": ego["z"],
            },
            "velocity": {
                "x": ego["vx"],
                "y": ego["vy"],
                "z": ego["vz"],
            },
            "yaw": ego["yaw"],
            "yaw_rate": ego["yaw_rate"],
        }

        self.world_model["objects"] = (
            self.fuse_objects()
        )

        self.world_model["camera_context"] = (
            self.camera_context()
        )

        self.world_model["map"]["ego_position"] = {
            "x": ego["x"],
            "y": ego["y"],
            "z": ego["z"],
        }

        for sensor_name in self.sensor_status:

            self.world_model["sensors"][sensor_name] = {
                "active": self.sensor_status[
                    sensor_name
                ],
                "last_update": self.sensor_last_update[
                    sensor_name
                ],
            }

        return self.world_model

    # ================================================================
    # Publish world model
    # ================================================================

    def fusion_update(self):

        world_model = self.build_world_model()

        msg = String()

        msg.data = json.dumps(
            world_model
        )

        self.world_model_publisher.publish(
            msg
        )

        active_count = sum(
            self.sensor_status.values()
        )

        source_counts = {
            "radar_lidar": 0,
            "radar": 0,
            "lidar": 0,
        }

        for obj in world_model["objects"]:

            sources = set(
                obj["sources"]
            )

            if sources == {"radar", "lidar"}:
                source_counts["radar_lidar"] += 1

            elif sources == {"radar"}:
                source_counts["radar"] += 1

            elif sources == {"lidar"}:
                source_counts["lidar"] += 1

        self.get_logger().info(
            f"World model | "
            f"sensors={active_count}/5 | "
            f"tracks={len(world_model['objects'])} | "
            f"radar+lidar="
            f"{source_counts['radar_lidar']} | "
            f"radar-only="
            f"{source_counts['radar']} | "
            f"lidar-only="
            f"{source_counts['lidar']} | "
            f"camera="
            f"{world_model['camera_context']['object_count']} | "
            f"ego_speed="
            f"{world_model['ego_vehicle']['velocity']['x']:.3f} m/s"
        )


# ====================================================================
# Main
# ====================================================================

def main():

    rclpy.init()

    node = SensorFusionNode()

    executor = MultiThreadedExecutor(
        num_threads=5
    )

    executor.add_node(node)

    try:
        executor.spin()

    except KeyboardInterrupt:
        pass

    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
