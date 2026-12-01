#!/usr/bin/env python3

import argparse
import json
import math
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# CONFIGURATION
# ============================================================

NUM_POINTS = 64

# LRRSim radar point input:
# x, y, z, doppler/range-rate, intensity, additional radar
# attributes retained from the stored 8-D representation.
INPUT_FEATURES = 8

# Target:
# cx, cy, cz
# length, width, height
# yaw
# vx, vy, vz
TARGET_FEATURES = 10


# ============================================================
# POINTNET MODEL
# ============================================================

class RadarPointNet(nn.Module):
    """
    PointNet-style radar network for LRRSim.

    Input:
        [batch, points, 8]

    Output:
        [batch, 10]

    Output represents:
        cx, cy, cz,
        length, width, height,
        yaw,
        vx, vy, vz
    """

    def __init__(self, input_features=INPUT_FEATURES,
                 output_features=TARGET_FEATURES):

        super().__init__()

        self.feature_extractor = nn.Sequential(
            nn.Linear(input_features, 64),
            nn.ReLU(),

            nn.Linear(64, 128),
            nn.ReLU(),

            nn.Linear(128, 256),
            nn.ReLU(),
        )

        self.regressor = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, output_features),
        )

    def forward(self, x):

        # x: [batch, points, features]

        x = self.feature_extractor(x)

        # PointNet global feature
        x = torch.max(x, dim=1)[0]

        return self.regressor(x)


# ============================================================
# LRRSim DATASET
# ============================================================

class LRRSimRadarDataset(Dataset):
    """
    Loads LRRSim radar frames.

    Each visible target becomes one training sample.

    Radar points are associated with a target using the
    target's 3D bounding box.
    """

    def __init__(self, split_dir):

        self.split_dir = Path(split_dir)
        self.samples = []

        self.load_dataset()

        print(
            f"{self.split_dir}: "
            f"{len(self.samples)} target samples loaded."
        )

    # --------------------------------------------------------
    # Load frame files
    # --------------------------------------------------------

    def load_dataset(self):

        files = sorted(
            self.split_dir.glob("*.pkl")
        )

        if not files:
            raise RuntimeError(
                f"No .pkl files found in {self.split_dir}"
            )

        for file_path in files:

            try:

                with open(file_path, "rb") as f:
                    data = pickle.load(f)

                radar_pts = data["radar_pts"]
                boxes = data["targets_bboxes"]
                velocities = data["targets_vel"]
                visible = data["target_is_visible"]

                if len(boxes) == 0:
                    continue

                for target_index in range(len(boxes)):

                    if not bool(visible[target_index]):
                        continue

                    self.samples.append(
                        (
                            file_path,
                            target_index,
                        )
                    )

            except Exception as exc:

                print(
                    f"Warning: could not load "
                    f"{file_path.name}: {exc}"
                )

    # --------------------------------------------------------
    # Length
    # --------------------------------------------------------

    def __len__(self):
        return len(self.samples)

    # --------------------------------------------------------
    # Extract target-associated radar points
    # --------------------------------------------------------

    @staticmethod
    def points_in_box(points, box):

        cx, cy, cz = box[:3]
        length, width, height = box[3:6]
        yaw = box[6]

        # Translate points to target center
        local = points[:, :3].copy()

        local[:, 0] -= cx
        local[:, 1] -= cy
        local[:, 2] -= cz

        # Rotate into target-local coordinates
        c = math.cos(-yaw)
        s = math.sin(-yaw)

        x = local[:, 0] * c - local[:, 1] * s
        y = local[:, 0] * s + local[:, 1] * c
        z = local[:, 2]

        mask = (
            (np.abs(x) <= length / 2.0) &
            (np.abs(y) <= width / 2.0) &
            (np.abs(z) <= height / 2.0)
        )

        return points[mask]

    # --------------------------------------------------------
    # Normalize radar points
    # --------------------------------------------------------

    @staticmethod
    def normalize_points(points):

        points = points.astype(np.float32).copy()

        # Position
        points[:, 0] /= 120.0
        points[:, 1] /= 300.0
        points[:, 2] /= 30.0

        # Doppler / radial velocity
        points[:, 3] = np.clip(
            points[:, 3] / 60.0,
            -1.0,
            1.0
        )

        # Intensity
        points[:, 4] = np.clip(
            points[:, 4] / 20.0,
            -5.0,
            5.0
        )

        # Remaining radar attributes
        points[:, 5] /= 300.0
        points[:, 6] /= 40.0
        points[:, 7] /= 250.0

        return points

    # --------------------------------------------------------
    # Fixed number of points
    # --------------------------------------------------------

    @staticmethod
    def fixed_points(points):

        count = len(points)

        if count == 0:
            return None

        if count >= NUM_POINTS:

            indices = np.random.choice(
                count,
                NUM_POINTS,
                replace=False
            )

        else:

            indices = np.random.choice(
                count,
                NUM_POINTS,
                replace=True
            )

        return points[indices]

    # --------------------------------------------------------
    # Get training sample
    # --------------------------------------------------------

    def __getitem__(self, index):

        file_path, target_index = self.samples[index]

        with open(file_path, "rb") as f:
            data = pickle.load(f)

        radar_pts = data["radar_pts"].astype(np.float32)

        boxes = data["targets_bboxes"].astype(np.float32)
        velocities = data["targets_vel"].astype(np.float32)

        box = boxes[target_index]
        velocity = velocities[target_index]

        # Associate radar points with target bounding box
        target_points = self.points_in_box(
            radar_pts,
            box
        )

        # If no points are inside the box, use nearest
        # radar points to the target center.
        if len(target_points) < 2:

            distances = np.linalg.norm(
                radar_pts[:, :3] - box[:3],
                axis=1
            )

            count = min(
                max(2, len(radar_pts)),
                NUM_POINTS
            )

            indices = np.argsort(distances)[:count]

            target_points = radar_pts[indices]

        target_points = self.normalize_points(
            target_points
        )

        target_points = self.fixed_points(
            target_points
        )

        # Target normalization
        target = np.concatenate(
            [
                box[:3] / np.array(
                    [120.0, 300.0, 30.0],
                    dtype=np.float32
                ),

                box[3:6] / np.array(
                    [10.0, 5.0, 5.0],
                    dtype=np.float32
                ),

                np.array(
                    [box[6] / math.pi],
                    dtype=np.float32
                ),

                velocity / np.array(
                    [30.0, 30.0, 10.0],
                    dtype=np.float32
                )
            ]
        )

        return (
            torch.tensor(
                target_points,
                dtype=torch.float32
            ),
            torch.tensor(
                target,
                dtype=torch.float32
            )
        )


# ============================================================
# TRAINING
# ============================================================

def train_model(
    train_dir,
    epochs=30,
    batch_size=32,
    learning_rate=0.001,
    save_path="sensor_data_generation/radar_model.pt",
):

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print()
    print("=" * 60)
    print("LRRSIM RADAR POINTNET TRAINING")
    print("=" * 60)
    print(f"Device: {device}")

    train_dataset = LRRSimRadarDataset(
        train_dir
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    model = RadarPointNet().to(device)

    criterion = nn.SmoothL1Loss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    for epoch in range(epochs):

        model.train()

        running_loss = 0.0
        total = 0

        for batch_index, (points, targets) in enumerate(
            train_loader
        ):

            points = points.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            predictions = model(points)

            loss = criterion(
                predictions,
                targets
            )

            loss.backward()
            optimizer.step()

            running_loss += (
                loss.item() *
                targets.size(0)
            )

            total += targets.size(0)

            if (batch_index + 1) % 100 == 0:

                print(
                    f"Epoch {epoch + 1}/{epochs} | "
                    f"Batch {batch_index + 1}/"
                    f"{len(train_loader)} | "
                    f"Loss {loss.item():.5f}"
                )

        epoch_loss = (
            running_loss / total
            if total > 0
            else 0.0
        )

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"completed | "
            f"Training Loss: {epoch_loss:.5f}"
        )

    torch.save(
        {
            "model_state_dict":
                model.state_dict(),

            "input_features":
                INPUT_FEATURES,

            "output_features":
                TARGET_FEATURES,

            "num_points":
                NUM_POINTS,
        },
        save_path
    )

    print()
    print(
        f"Trained radar model saved to: "
        f"{save_path}"
    )

    return model


# ============================================================
# TESTING
# ============================================================

def test_model(
    test_dir,
    model_path="sensor_data_generation/radar_model.pt",
    batch_size=32,
):

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print()
    print("=" * 60)
    print("LRRSIM RADAR POINTNET TESTING")
    print("=" * 60)
    print(f"Device: {device}")

    test_dataset = LRRSimRadarDataset(
        test_dir
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = RadarPointNet().to(device)

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    criterion = nn.SmoothL1Loss()

    total_loss = 0.0
    total = 0

    with torch.no_grad():

        for points, targets in test_loader:

            points = points.to(device)
            targets = targets.to(device)

            predictions = model(points)

            loss = criterion(
                predictions,
                targets
            )

            total_loss += (
                loss.item() *
                targets.size(0)
            )

            total += targets.size(0)

    test_loss = (
        total_loss / total
        if total > 0
        else 0.0
    )

    print()
    print(f"Test samples: {total}")
    print(f"Test SmoothL1 Loss: {test_loss:.6f}")

    return test_loss


# ============================================================
# ROS 2 RADAR NODE
# ============================================================

try:

    import rclpy
    from rclpy.node import Node

    from sensor_msgs.msg import PointCloud2, PointField
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import String, Header

    ROS_AVAILABLE = True

except ImportError:

    rclpy = None
    Node = object
    PointCloud2 = None
    point_cloud2 = None
    String = None

    ROS_AVAILABLE = False


@dataclass
class RadarDetection:

    object_id: int

    confidence: float

    x: float
    y: float
    z: float

    length: float
    width: float
    height: float

    yaw: float

    vx: float
    vy: float
    vz: float

    range: float
    radial_velocity: float

    point_count: int


class RadarProcessingNode(Node):

    def __init__(self):

        super().__init__(
            "radar_processing_node"
        )

        self.declare_parameter(
            "input_topic",
            "/radar/points"
        )

        self.declare_parameter(
            "output_topic",
            "/sensor_fusion/radar_detections"
        )

        self.declare_parameter(
            "model_path",
            "sensor_data_generation/radar_model.pt"
        )

        self.declare_parameter(
            "dataset_path",
            "dataset/radardata/radar_data/test"
        )

        self.declare_parameter(
            "publish_rate",
            5.0
        )

        self.input_topic = self.get_parameter(
            "input_topic"
        ).value

        self.dataset_path = Path(
            self.get_parameter("dataset_path").value
        )

        self.publish_rate = float(
            self.get_parameter("publish_rate").value
        )

        self.output_topic = self.get_parameter(
            "output_topic"
        ).value

        self.model_path = self.get_parameter(
            "model_path"
        ).value

        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.model = RadarPointNet().to(
            self.device
        )

        checkpoint_path = Path(
            self.model_path
        )

        if checkpoint_path.exists():

            checkpoint = torch.load(
                checkpoint_path,
                map_location=self.device,
                weights_only=False
            )

            self.model.load_state_dict(
                checkpoint["model_state_dict"]
            )

            self.get_logger().info(
                f"Loaded radar model: "
                f"{self.model_path}"
            )

        else:

            self.get_logger().warning(
                "Radar model not found. "
                "Using untrained PointNet."
            )

        self.model.eval()

        # --------------------------------------------------------
        # Dataset publisher
        # --------------------------------------------------------

        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Radar dataset not found: {self.dataset_path}"
            )

        self.dataset_files = sorted(
            self.dataset_path.glob("*.pkl")
        )

        if not self.dataset_files:
            raise RuntimeError(
                f"No radar .pkl files found in {self.dataset_path}"
            )

        self.dataset_index = 0
        self.frame_counter = 0

        self.raw_radar_publisher = self.create_publisher(
            PointCloud2,
            self.input_topic,
            10
        )

        self.subscription = self.create_subscription(
            PointCloud2,
            self.input_topic,
            self.radar_callback,
            10
        )

        self.publisher = self.create_publisher(
            String,
            self.output_topic,
            10
        )

        self.dataset_timer = self.create_timer(
            1.0 / self.publish_rate,
            self.publish_dataset_frame
        )

        self.get_logger().info(
            f"Loaded {len(self.dataset_files)} radar dataset frames."
        )

        self.get_logger().info(
            f"Publishing radar dataset to: {self.input_topic}"
        )

        self.get_logger().info(
            f"Publishing radar detections to: {self.output_topic}"
        )

    # --------------------------------------------------------
    # Radar dataset publishing
    # --------------------------------------------------------

    def publish_dataset_frame(self):

        if self.dataset_index >= len(self.dataset_files):
            self.dataset_index = 0

            self.get_logger().info(
                "Radar dataset completed. Restarting from first frame."
            )

        file_path = self.dataset_files[self.dataset_index]

        try:
            with open(file_path, "rb") as f:
                data = pickle.load(f)

            radar_pts = np.asarray(
                data["radar_pts"],
                dtype=np.float32
            )

            if radar_pts.ndim != 2 or radar_pts.shape[1] < 8:
                raise ValueError(
                    f"Expected radar_pts with at least 8 features, "
                    f"got shape {radar_pts.shape}"
                )

            # Use the first 8 features required by RadarPointNet.
            radar_pts = radar_pts[:, :8]

            header = Header()
            header.stamp = self.get_clock().now().to_msg()
            header.frame_id = "radar_link"

            fields = [
                PointField(
                    name="x",
                    offset=0,
                    datatype=PointField.FLOAT32,
                    count=1
                ),
                PointField(
                    name="y",
                    offset=4,
                    datatype=PointField.FLOAT32,
                    count=1
                ),
                PointField(
                    name="z",
                    offset=8,
                    datatype=PointField.FLOAT32,
                    count=1
                ),
                PointField(
                    name="doppler",
                    offset=12,
                    datatype=PointField.FLOAT32,
                    count=1
                ),
                PointField(
                    name="intensity",
                    offset=16,
                    datatype=PointField.FLOAT32,
                    count=1
                ),
                PointField(
                    name="range",
                    offset=20,
                    datatype=PointField.FLOAT32,
                    count=1
                ),
                PointField(
                    name="azimuth",
                    offset=24,
                    datatype=PointField.FLOAT32,
                    count=1
                ),
                PointField(
                    name="elevation",
                    offset=28,
                    datatype=PointField.FLOAT32,
                    count=1
                )
            ]

            points = [
                tuple(float(value) for value in point)
                for point in radar_pts
            ]

            msg = point_cloud2.create_cloud(
                header,
                fields,
                points
            )

            self.raw_radar_publisher.publish(msg)

            self.frame_counter += 1

            self.get_logger().info(
                f"Radar frame {self.frame_counter} | "
                f"Dataset: {file_path.name} | "
                f"Points: {len(radar_pts)}"
            )

            self.dataset_index += 1

        except Exception as exc:
            self.get_logger().error(
                f"Radar dataset publishing error: {exc}"
            )
            self.dataset_index += 1

    # --------------------------------------------------------
    # PointCloud conversion
    # --------------------------------------------------------

    def pointcloud_to_numpy(self, msg):

        field_names = [
            field.name
            for field in msg.fields
        ]

        points = []

        for point in point_cloud2.read_points(
            msg,
            field_names=field_names,
            skip_nans=True
        ):

            values = dict(
                zip(field_names, point)
            )

            x = self.get_value(
                values,
                ["x"]
            )

            y = self.get_value(
                values,
                ["y"]
            )

            z = self.get_value(
                values,
                ["z"]
            )

            velocity = self.get_value(
                values,
                [
                    "doppler",
                    "range_rate",
                    "radial_velocity",
                    "velocity"
                ]
            )

            intensity = self.get_value(
                values,
                [
                    "intensity",
                    "rcs",
                    "RCS"
                ]
            )

            # ROS input may contain fewer than 8 fields.
            # Missing fields are represented as zero.
            extra_1 = self.get_value(
                values,
                ["range", "distance"]
            )

            extra_2 = self.get_value(
                values,
                ["azimuth", "azimuth_angle"]
            )

            extra_3 = self.get_value(
                values,
                ["elevation", "elevation_angle"]
            )

            points.append(
                [
                    x,
                    y,
                    z,
                    velocity,
                    intensity,
                    extra_1,
                    extra_2,
                    extra_3
                ]
            )

        if not points:

            return np.empty(
                (0, INPUT_FEATURES),
                dtype=np.float32
            )

        return np.asarray(
            points,
            dtype=np.float32
        )

    @staticmethod
    def get_value(values, names):

        for name in names:

            if name in values:

                try:
                    return float(
                        values[name]
                    )

                except (
                    TypeError,
                    ValueError
                ):
                    return 0.0

        return 0.0

    # --------------------------------------------------------
    # Preprocess
    # --------------------------------------------------------

    @staticmethod
    def preprocess(points):

        if len(points) == 0:
            return points

        points = points[
            np.all(
                np.isfinite(points),
                axis=1
            )
        ]

        if len(points) == 0:
            return points

        ranges = np.sqrt(
            points[:, 0] ** 2 +
            points[:, 1] ** 2 +
            points[:, 2] ** 2
        )

        valid = (
            (ranges > 0.5) &
            (ranges < 300.0)
        )

        points = points[valid]

        if len(points) == 0:
            return points

        points = points.copy()

        points[:, 0] /= 120.0
        points[:, 1] /= 300.0
        points[:, 2] /= 30.0

        points[:, 3] = np.clip(
            points[:, 3] / 60.0,
            -1.0,
            1.0
        )

        points[:, 4] = np.clip(
            points[:, 4] / 20.0,
            -5.0,
            5.0
        )

        points[:, 5] /= 300.0
        points[:, 6] /= 40.0
        points[:, 7] /= 250.0

        return points

    # --------------------------------------------------------
    # ROS callback
    # --------------------------------------------------------

    def radar_callback(self, msg):

        try:

            points = self.pointcloud_to_numpy(
                msg
            )

            points = self.preprocess(
                points
            )

            if len(points) == 0:
                return

            if len(points) >= NUM_POINTS:

                indices = np.random.choice(
                    len(points),
                    NUM_POINTS,
                    replace=False
                )

            else:

                indices = np.random.choice(
                    len(points),
                    NUM_POINTS,
                    replace=True
                )

            points = points[indices]

            tensor = torch.tensor(
                points,
                dtype=torch.float32,
                device=self.device
            ).unsqueeze(0)

            with torch.no_grad():

                prediction = self.model(
                    tensor
                )[0].cpu().numpy()

            # Recover physical values
            x = float(
                prediction[0] * 120.0
            )

            y = float(
                prediction[1] * 300.0
            )

            z = float(
                prediction[2] * 30.0
            )

            length = abs(
                float(prediction[3] * 10.0)
            )

            width = abs(
                float(prediction[4] * 5.0)
            )

            height = abs(
                float(prediction[5] * 5.0)
            )

            yaw = float(
                prediction[6] * math.pi
            )

            vx = float(
                prediction[7] * 30.0
            )

            vy = float(
                prediction[8] * 30.0
            )

            vz = float(
                prediction[9] * 10.0
            )

            radar_range = math.sqrt(
                x * x +
                y * y +
                z * z
            )

            confidence = 1.0 / (
                1.0 +
                abs(prediction).mean()
            )

            output = {

                "sensor": "radar",

                "object_id": 0,

                "confidence":
                    float(confidence),

                "position": {

                    "x": x,
                    "y": y,
                    "z": z,
                },

                "dimensions": {

                    "length": length,
                    "width": width,
                    "height": height,
                },

                "yaw": yaw,

                "velocity": {

                    "vx": vx,
                    "vy": vy,
                    "vz": vz,
                },

                "range":
                    radar_range,

                "radial_velocity":
                    float(points[:, 3].mean() * 60.0),

                "point_count":
                    len(points),
            }

            message = String()

            message.data = json.dumps(
                output
            )

            self.publisher.publish(
                message
            )

        except Exception as exc:

            self.get_logger().error(
                f"Radar processing error: {exc}"
            )


# ============================================================
# ROS MAIN
# ============================================================

def ros_main():

    if not ROS_AVAILABLE:

        raise RuntimeError(
            "ROS 2 is not available. "
            "Source /opt/ros/jazzy/setup.bash first."
        )

    rclpy.init()

    node = RadarProcessingNode()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        node.destroy_node()
        rclpy.shutdown()


# ============================================================
# COMMAND LINE
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=[
            "train",
            "test",
            "ros"
        ],
        default="train"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=30
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--train-dir",
        default="dataset/radardata/radar_data/train"
    )

    parser.add_argument(
        "--test-dir",
        default="dataset/radardata/radar_data/test"
    )

    parser.add_argument(
        "--model",
        default="sensor_data_generation/radar_model.pt"
    )

    args = parser.parse_args()

    if args.mode == "train":

        train_model(
            train_dir=args.train_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            save_path=args.model
        )

    elif args.mode == "test":

        test_model(
            test_dir=args.test_dir,
            model_path=args.model,
            batch_size=args.batch_size
        )

    elif args.mode == "ros":

        ros_main()


if __name__ == "__main__":
    main()
