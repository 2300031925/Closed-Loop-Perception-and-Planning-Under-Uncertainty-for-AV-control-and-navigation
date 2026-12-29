#!/usr/bin/env python3

import os
import json
import math
import argparse
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from pyquaternion import Quaternion

from nuscenes.utils.data_classes import Box
from nuscenes.utils.geometry_utils import points_in_box


# ============================================================
# Configuration
# ============================================================

DATASET_ROOT = "dataset/nuScenes"
VERSION = "v1.0-mini"

MODEL_PATH = "sensor_data_generation/lidar_model.pt"

NUM_POINTS = 256
NUM_FEATURES = 5

TRAIN_RATIO = 0.80

BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-3

MIN_LIDAR_POINTS = 5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# nuScenes category mapping
# ============================================================

CATEGORIES = [
    "human.pedestrian.adult",
    "human.pedestrian.child",
    "human.pedestrian.construction_worker",
    "human.pedestrian.personal_mobility",
    "human.pedestrian.police_officer",
    "movable_object.barrier",
    "movable_object.debris",
    "movable_object.pushable_pullable",
    "movable_object.trafficcone",
    "static_object.bicycle_rack",
    "vehicle.bicycle",
    "vehicle.bus.bendy",
    "vehicle.bus.rigid",
    "vehicle.car",
    "vehicle.construction",
    "vehicle.motorcycle",
    "vehicle.trailer",
    "vehicle.truck",
]

CLASS_TO_ID = {
    name: i for i, name in enumerate(CATEGORIES)
}

ID_TO_CLASS = {
    i: name for name, i in CLASS_TO_ID.items()
}


# ============================================================
# Utility
# ============================================================

def quaternion_yaw(q):
    """
    Extract yaw from a quaternion.
    """
    return Quaternion(q).yaw_pitch_roll[0]


def transform_box_to_lidar(annotation, ego_pose, calibrated_sensor):
    """
    Transform a global nuScenes annotation box into the LiDAR frame.
    """

    box = Box(
        annotation["translation"],
        annotation["size"],
        Quaternion(annotation["rotation"]),
    )

    # Global -> ego vehicle
    box.translate(-np.array(ego_pose["translation"]))
    box.rotate(Quaternion(ego_pose["rotation"]).inverse)

    # Ego vehicle -> LiDAR
    box.translate(-np.array(calibrated_sensor["translation"]))
    box.rotate(
        Quaternion(calibrated_sensor["rotation"]).inverse
    )

    return box


def sample_points(points, num_points):
    """
    Convert an arbitrary number of points into a fixed-size point set.
    """

    n = len(points)

    if n == 0:
        return np.zeros(
            (num_points, NUM_FEATURES),
            dtype=np.float32
        )

    if n >= num_points:
        indices = np.random.choice(
            n,
            num_points,
            replace=False
        )
    else:
        indices = np.random.choice(
            n,
            num_points,
            replace=True
        )

    return points[indices].astype(np.float32)


# ============================================================
# nuScenes LiDAR dataset
# ============================================================

class NuScenesLidarDataset(Dataset):

    def __init__(
        self,
        root=DATASET_ROOT,
        split="train",
        num_points=NUM_POINTS,
        min_points=MIN_LIDAR_POINTS,
    ):

        self.root = root
        self.num_points = num_points
        self.min_points = min_points

        metadata = os.path.join(root, VERSION)

        with open(
            os.path.join(metadata, "sample.json"),
            "r"
        ) as f:
            self.samples = json.load(f)

        with open(
            os.path.join(metadata, "sample_data.json"),
            "r"
        ) as f:
            self.sample_data = json.load(f)

        with open(
            os.path.join(metadata, "calibrated_sensor.json"),
            "r"
        ) as f:
            self.calibrated_sensors = json.load(f)

        with open(
            os.path.join(metadata, "ego_pose.json"),
            "r"
        ) as f:
            self.ego_poses = json.load(f)

        with open(
            os.path.join(metadata, "sample_annotation.json"),
            "r"
        ) as f:
            self.annotations = json.load(f)

        with open(
            os.path.join(metadata, "instance.json"),
            "r"
        ) as f:
            self.instances = json.load(f)

        with open(
            os.path.join(metadata, "category.json"),
            "r"
        ) as f:
            self.categories = json.load(f)

        self.calibrated_sensor_map = {
            x["token"]: x
            for x in self.calibrated_sensors
        }

        self.ego_pose_map = {
            x["token"]: x
            for x in self.ego_poses
        }

        instance_category = {
            x["token"]: x["category_token"]
            for x in self.instances
        }

        category_name = {
            x["token"]: x["name"]
            for x in self.categories
        }

        self.annotation_category = {}

        for annotation in self.annotations:

            instance_token = annotation["instance_token"]

            category_token = instance_category.get(
                instance_token
            )

            if category_token is None:
                continue

            category = category_name.get(
                category_token
            )

            if category in CLASS_TO_ID:

                self.annotation_category[
                    annotation["token"]
                ] = category

        # ----------------------------------------------------
        # Deterministic 80/20 split by sample
        # ----------------------------------------------------

        split_index = int(
            len(self.samples) * TRAIN_RATIO
        )

        if split == "train":
            selected_samples = self.samples[:split_index]
        else:
            selected_samples = self.samples[split_index:]

        selected_tokens = {
            sample["token"]
            for sample in selected_samples
        }

        # ----------------------------------------------------
        # Create sample -> LiDAR keyframe mapping
        # ----------------------------------------------------

        self.lidar_records = {}

        for record in self.sample_data:

            if not record["is_key_frame"]:
                continue

            if "LIDAR_TOP" not in record["filename"]:
                continue

            self.lidar_records[
                record["sample_token"]
            ] = record

        # ----------------------------------------------------
        # Create sample -> annotations mapping
        # ----------------------------------------------------

        annotation_map = {}

        for annotation in self.annotations:

            sample_token = annotation["sample_token"]

            if sample_token not in selected_tokens:
                continue

            if annotation["token"] not in self.annotation_category:
                continue

            if annotation["num_lidar_pts"] < min_points:
                continue

            annotation_map.setdefault(
                sample_token,
                []
            ).append(annotation)

        # ----------------------------------------------------
        # Build object-level training samples
        # ----------------------------------------------------

        self.samples_data = []

        print(
            f"Building LiDAR {split} dataset..."
        )

        for sample in selected_samples:

            sample_token = sample["token"]

            if sample_token not in self.lidar_records:
                continue

            if sample_token not in annotation_map:
                continue

            record = self.lidar_records[
                sample_token
            ]

            lidar_path = os.path.join(
                root,
                record["filename"]
            )

            if not os.path.exists(lidar_path):
                continue

            points = np.fromfile(
                lidar_path,
                dtype=np.float32
            ).reshape(-1, 5)

            calibrated_sensor = (
                self.calibrated_sensor_map[
                    record["calibrated_sensor_token"]
                ]
            )

            ego_pose = (
                self.ego_pose_map[
                    record["ego_pose_token"]
                ]
            )

            xyz = points[:, :3].T

            for annotation in annotation_map[
                sample_token
            ]:

                try:

                    box = transform_box_to_lidar(
                        annotation,
                        ego_pose,
                        calibrated_sensor
                    )

                    mask = points_in_box(
                        box,
                        xyz
                    )

                    object_points = points[
                        mask
                    ]

                    if len(object_points) < min_points:
                        continue

                    category = self.annotation_category[
                        annotation["token"]
                    ]

                    class_id = CLASS_TO_ID[
                        category
                    ]

                    self.samples_data.append(
                        (
                            object_points,
                            box,
                            class_id
                        )
                    )

                except Exception:
                    continue

        print(
            f"LiDAR {split} object samples: "
            f"{len(self.samples_data)}"
        )

    def __len__(self):
        return len(self.samples_data)

    def __getitem__(self, index):

        points, box, class_id = (
            self.samples_data[index]
        )

        points = sample_points(
            points,
            self.num_points
        )

        # ----------------------------------------------------
        # Normalize point cloud around centroid
        # ----------------------------------------------------

        centroid = points[:, :3].mean(
            axis=0
        )

        points[:, :3] -= centroid

        # Normalize intensity/ring
        points[:, 3] /= 255.0
        points[:, 4] /= max(
            points[:, 4].max(),
            1.0
        )

        # ----------------------------------------------------
        # Bounding-box target
        # ----------------------------------------------------

        center = np.asarray(
            box.center,
            dtype=np.float32
        )

        dimensions = np.asarray(
            box.wlh,
            dtype=np.float32
        )

        yaw = float(
            box.orientation.yaw_pitch_roll[0]
        )

        relative_center = (
            center - (
                centroid +
                np.zeros(3, dtype=np.float32)
            )
        )

        bbox_target = np.concatenate(
            [
                relative_center,
                np.log(
                    np.maximum(
                        dimensions,
                        1e-3
                    )
                ),
                [
                    np.sin(yaw),
                    np.cos(yaw)
                ],
            ]
        ).astype(np.float32)

        return (
            torch.from_numpy(
                points
            ),
            torch.tensor(
                class_id,
                dtype=torch.long
            ),
            torch.from_numpy(
                bbox_target
            )
        )


# ============================================================
# PointNet
# ============================================================

class PointNetLiDAR(nn.Module):

    def __init__(
        self,
        num_classes=len(CATEGORIES)
    ):

        super().__init__()

        # Point-wise feature extraction
        self.point_features = nn.Sequential(

            nn.Conv1d(
                NUM_FEATURES,
                64,
                1
            ),

            nn.BatchNorm1d(64),

            nn.ReLU(),

            nn.Conv1d(
                64,
                128,
                1
            ),

            nn.BatchNorm1d(128),

            nn.ReLU(),

            nn.Conv1d(
                128,
                256,
                1
            ),

            nn.BatchNorm1d(256),

            nn.ReLU(),

            nn.Conv1d(
                256,
                512,
                1
            ),

            nn.BatchNorm1d(512),

            nn.ReLU(),
        )

        # Global object representation
        self.global_features = nn.Sequential(

            nn.Linear(
                512,
                256
            ),

            nn.BatchNorm1d(256),

            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(
                256,
                128
            ),

            nn.ReLU(),
        )

        # Object classification
        self.class_head = nn.Linear(
            128,
            num_classes
        )

        # 3D bounding-box regression
        #
        # 3 center offsets
        # 3 dimensions
        # sin(yaw)
        # cos(yaw)
        #
        # total = 8
        self.bbox_head = nn.Linear(
            128,
            8
        )

    def forward(self, x):

        # [B,N,5] -> [B,5,N]
        x = x.transpose(
            1,
            2
        )

        x = self.point_features(x)

        # PointNet symmetric aggregation
        x = torch.max(
            x,
            dim=2
        )[0]

        x = self.global_features(x)

        class_logits = self.class_head(x)

        bbox = self.bbox_head(x)

        return (
            class_logits,
            bbox
        )


# ============================================================
# Training
# ============================================================

def train_model(
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
):

    print(
        f"Using device: {DEVICE}"
    )

    train_dataset = NuScenesLidarDataset(
        split="train"
    )

    if len(train_dataset) == 0:
        raise RuntimeError(
            "No LiDAR training samples found."
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    model = PointNetLiDAR().to(
        DEVICE
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    classification_loss = nn.CrossEntropyLoss()

    regression_loss = nn.SmoothL1Loss()

    for epoch in range(epochs):

        model.train()

        total_loss = 0.0
        total_cls_loss = 0.0
        total_reg_loss = 0.0

        correct = 0
        total = 0

        for points, labels, targets in train_loader:

            points = points.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            targets = targets.to(
                DEVICE,
                non_blocking=True
            )

            optimizer.zero_grad()

            class_logits, bbox = model(
                points
            )

            loss_cls = classification_loss(
                class_logits,
                labels
            )

            loss_reg = regression_loss(
                bbox,
                targets
            )

            loss = (
                loss_cls +
                loss_reg
            )

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

            total_cls_loss += (
                loss_cls.item()
            )

            total_reg_loss += (
                loss_reg.item()
            )

            predictions = (
                class_logits.argmax(
                    dim=1
                )
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

        average_loss = (
            total_loss /
            len(train_loader)
        )

        average_cls = (
            total_cls_loss /
            len(train_loader)
        )

        average_reg = (
            total_reg_loss /
            len(train_loader)
        )

        accuracy = (
            correct / total
        ) * 100.0

        print(
            f"Epoch "
            f"{epoch + 1:02d}/{epochs} | "
            f"Loss: {average_loss:.4f} | "
            f"Cls: {average_cls:.4f} | "
            f"Reg: {average_reg:.4f} | "
            f"Accuracy: {accuracy:.2f}%"
        )

    torch.save(
        {
            "model_state_dict":
                model.state_dict(),

            "classes":
                CATEGORIES,

            "num_points":
                NUM_POINTS,

            "num_features":
                NUM_FEATURES,
        },
        MODEL_PATH
    )

    print(
        f"\nLiDAR model saved to: "
        f"{MODEL_PATH}"
    )


# ============================================================
# Testing
# ============================================================

def test_model(
    batch_size=BATCH_SIZE
):

    if not os.path.exists(
        MODEL_PATH
    ):
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    print(
        f"Using device: {DEVICE}"
    )

    dataset = NuScenesLidarDataset(
        split="test"
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    model = PointNetLiDAR(
        num_classes=len(
            checkpoint["classes"]
        )
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model.eval()

    classification_loss = nn.CrossEntropyLoss()

    regression_loss = nn.SmoothL1Loss()

    total_cls_loss = 0.0
    total_reg_loss = 0.0

    correct = 0
    total = 0

    with torch.no_grad():

        for points, labels, targets in loader:

            points = points.to(
                DEVICE
            )

            labels = labels.to(
                DEVICE
            )

            targets = targets.to(
                DEVICE
            )

            class_logits, bbox = model(
                points
            )

            loss_cls = classification_loss(
                class_logits,
                labels
            )

            loss_reg = regression_loss(
                bbox,
                targets
            )

            total_cls_loss += (
                loss_cls.item()
            )

            total_reg_loss += (
                loss_reg.item()
            )

            predictions = (
                class_logits.argmax(
                    dim=1
                )
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    cls_loss = (
        total_cls_loss /
        len(loader)
    )

    reg_loss = (
        total_reg_loss /
        len(loader)
    )

    accuracy = (
        correct / total
    ) * 100.0

    print(
        "\nLiDAR Test Results"
    )

    print(
        f"Test samples: {total}"
    )

    print(
        f"Classification loss: "
        f"{cls_loss:.6f}"
    )

    print(
        f"Bounding-box SmoothL1 loss: "
        f"{reg_loss:.6f}"
    )

    print(
        f"Classification accuracy: "
        f"{accuracy:.2f}%"
    )


# ============================================================
# ROS 2 LiDAR Node
# ============================================================

class LiDARNode:

    def __init__(self):

        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import PointCloud2, PointField
        from std_msgs.msg import String
        from sensor_msgs_py import point_cloud2

        class ROSLiDARNode(Node):

            def __init__(self):

                super().__init__(
                    "lidar_perception_node"
                )

                self.pc2 = point_cloud2

                # ------------------------------------------------
                # Load trained LiDAR PointNet
                # ------------------------------------------------

                self.model = PointNetLiDAR().to(DEVICE)

                if os.path.exists(MODEL_PATH):

                    checkpoint = torch.load(
                        MODEL_PATH,
                        map_location=DEVICE,
                        weights_only=False
                    )

                    self.model.load_state_dict(
                        checkpoint["model_state_dict"]
                    )

                    self.get_logger().info(
                        "Loaded trained LiDAR model."
                    )

                else:

                    self.get_logger().warning(
                        "LiDAR model not found. "
                        "Train the model first."
                    )

                self.model.eval()

                # ------------------------------------------------
                # nuScenes dataset playback
                # ------------------------------------------------

                self.dataset_root = DATASET_ROOT
                self.metadata_root = os.path.join(
                    self.dataset_root,
                    VERSION
                )

                with open(
                    os.path.join(
                        self.metadata_root,
                        "sample_data.json"
                    ),
                    "r"
                ) as f:
                    sample_data_records = json.load(f)

                self.lidar_files = []

                for record in sample_data_records:
                    if not record["is_key_frame"]:
                        continue

                    if "LIDAR_TOP" not in record["filename"]:
                        continue

                    lidar_path = os.path.join(
                        self.dataset_root,
                        record["filename"]
                    )

                    if os.path.exists(lidar_path):
                        self.lidar_files.append(
                            lidar_path
                        )

                if not self.lidar_files:
                    raise RuntimeError(
                        "No nuScenes LiDAR frames found."
                    )

                self.dataset_index = 0
                self.frame_counter = 0

                self.get_logger().info(
                    f"Loaded {len(self.lidar_files)} "
                    f"nuScenes LiDAR frames."
                )

                if os.path.exists(
                    MODEL_PATH
                ):

                    checkpoint = torch.load(
                        MODEL_PATH,
                        map_location=DEVICE
                    )

                    self.model.load_state_dict(
                        checkpoint[
                            "model_state_dict"
                        ]
                    )

                    self.get_logger().info(
                        "Loaded trained LiDAR model."
                    )

                else:

                    self.get_logger().warning(
                        "LiDAR model not found. "
                        "Train the model first."
                    )

                self.model.eval()

                # Raw LiDAR dataset publisher
                self.raw_lidar_publisher = (
                    self.create_publisher(
                        PointCloud2,
                        "/lidar/points",
                        10
                    )
                )

                # LiDAR perception subscriber
                self.subscription = (
                    self.create_subscription(
                        PointCloud2,
                        "/lidar/points",
                        self.pointcloud_callback,
                        10
                    )
                )

                # Sensor-fusion output
                self.publisher = (
                    self.create_publisher(
                        String,
                        "/sensor_fusion/lidar_detections",
                        10
                    )
                )

                # Dataset playback timer
                self.dataset_timer = self.create_timer(
                    0.2,
                    self.publish_dataset_frame
                )

                self.get_logger().info(
                    "LiDAR dataset publisher started."
                )

                self.get_logger().info(
                    "Publishing nuScenes data to: "
                    "/lidar/points"
                )

                self.get_logger().info(
                    "Publishing LiDAR detections to: "
                    "/sensor_fusion/lidar_detections"
                )

            def publish_dataset_frame(self):

                if self.dataset_index >= len(
                    self.lidar_files
                ):
                    self.dataset_index = 0

                    self.get_logger().info(
                        "LiDAR dataset completed. "
                        "Restarting from first frame."
                    )

                lidar_path = self.lidar_files[
                    self.dataset_index
                ]

                try:
                    raw_points = np.fromfile(
                        lidar_path,
                        dtype=np.float32
                    ).reshape(-1, 5)

                    # nuScenes format:
                    # x, y, z, intensity, ring
                    points = [
                        (
                            float(p[0]),
                            float(p[1]),
                            float(p[2]),
                            float(p[3]),
                            float(p[4])
                        )
                        for p in raw_points
                    ]

                    header = (
                        __import__(
                            "std_msgs.msg",
                            fromlist=["Header"]
                        ).Header()
                    )

                    header.stamp = (
                        self.get_clock()
                        .now()
                        .to_msg()
                    )

                    header.frame_id = "lidar_link"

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
                            name="intensity",
                            offset=12,
                            datatype=PointField.FLOAT32,
                            count=1
                        ),
                        PointField(
                            name="ring",
                            offset=16,
                            datatype=PointField.FLOAT32,
                            count=1
                        )
                    ]

                    msg = self.pc2.create_cloud(
                        header,
                        fields,
                        points
                    )

                    self.raw_lidar_publisher.publish(
                        msg
                    )

                    self.frame_counter += 1

                    self.get_logger().info(
                        f"LiDAR frame "
                        f"{self.frame_counter} | "
                        f"{os.path.basename(lidar_path)} | "
                        f"Points: {len(points)}"
                    )

                    self.dataset_index += 1

                except Exception as e:

                    self.get_logger().error(
                        f"LiDAR dataset publishing "
                        f"error: {e}"
                    )

                    self.dataset_index += 1


            def pointcloud_callback(
                self,
                msg
            ):

                points = []

                try:

                    for p in self.pc2.read_points(
                        msg,
                        field_names=(
                            "x",
                            "y",
                            "z",
                            "intensity"
                        ),
                        skip_nans=True
                    ):

                        points.append(
                            [
                                p[0],
                                p[1],
                                p[2],
                                p[3],
                                0.0
                            ]
                        )

                except Exception as e:

                    self.get_logger().error(
                        f"PointCloud2 error: {e}"
                    )

                    return

                if len(points) < 10:
                    return

                points = np.asarray(
                    points,
                    dtype=np.float32
                )

                # ------------------------------------------------
                # Candidate object clustering
                # ------------------------------------------------

                try:

                    from sklearn.cluster import DBSCAN

                    clustering = DBSCAN(
                        eps=1.5,
                        min_samples=8
                    ).fit(
                        points[:, :2]
                    )

                    labels = clustering.labels_

                except Exception as e:

                    self.get_logger().error(
                        f"Clustering error: {e}"
                    )

                    return

                detections = []

                unique_labels = np.unique(
                    labels
                )

                for cluster_id in unique_labels:

                    if cluster_id == -1:
                        continue

                    cluster = points[
                        labels == cluster_id
                    ]

                    if len(cluster) < 10:
                        continue

                    cluster = sample_points(
                        cluster,
                        NUM_POINTS
                    )

                    centroid = cluster[
                        :, :3
                    ].mean(
                        axis=0
                    )

                    cluster[:, :3] -= (
                        centroid
                    )

                    cluster[:, 3] /= 255.0

                    cluster[:, 4] /= max(
                        cluster[:, 4].max(),
                        1.0
                    )

                    tensor = torch.from_numpy(
                        cluster
                    ).unsqueeze(
                        0
                    ).to(
                        DEVICE
                    )

                    with torch.no_grad():

                        class_logits, bbox = (
                            self.model(tensor)
                        )

                        probabilities = (
                            torch.softmax(
                                class_logits,
                                dim=1
                            )
                        )

                        confidence, class_id = (
                            probabilities.max(
                                dim=1
                            )
                        )

                    confidence = (
                        confidence.item()
                    )

                    class_id = (
                        class_id.item()
                    )

                    bbox = bbox[
                        0
                    ].cpu().numpy()

                    center = (
                        bbox[:3] +
                        centroid
                    )

                    dimensions = np.exp(
                        bbox[3:6]
                    )

                    yaw = math.atan2(
                        bbox[6],
                        bbox[7]
                    )

                    detections.append(
                        {
                            "object_id":
                                len(detections),

                            "class_id":
                                class_id,

                            "class_name":
                                ID_TO_CLASS[
                                    class_id
                                ],

                            "confidence":
                                float(
                                    confidence
                                ),

                            "x":
                                float(
                                    center[0]
                                ),

                            "y":
                                float(
                                    center[1]
                                ),

                            "z":
                                float(
                                    center[2]
                                ),

                            "width":
                                float(
                                    dimensions[0]
                                ),

                            "length":
                                float(
                                    dimensions[1]
                                ),

                            "height":
                                float(
                                    dimensions[2]
                                ),

                            "yaw":
                                float(
                                    yaw
                                ),
                        }
                    )

                output = String()

                output.data = json.dumps(
                    {
                        "timestamp":
                            self.get_clock()
                            .now()
                            .nanoseconds
                            / 1e9,

                        "sensor":
                            "lidar",

                        "detections":
                            detections,
                    }
                )

                self.publisher.publish(
                    output
                )

        self.node = ROSLiDARNode()


# ============================================================
# ROS main
# ============================================================

def ros_main():

    import rclpy

    rclpy.init()

    lidar_node = LiDARNode()

    try:

        rclpy.spin(
            lidar_node.node
        )

    except KeyboardInterrupt:

        pass

    finally:

        lidar_node.node.destroy_node()

        rclpy.shutdown()


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=
        "LiDAR PointNet perception module"
    )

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
        default=EPOCHS
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE
    )

    args = parser.parse_args()

    if args.mode == "train":

        train_model(
            epochs=args.epochs,
            batch_size=args.batch_size
        )

    elif args.mode == "test":

        test_model(
            batch_size=args.batch_size
        )

    elif args.mode == "ros":

        ros_main()


if __name__ == "__main__":
    main()