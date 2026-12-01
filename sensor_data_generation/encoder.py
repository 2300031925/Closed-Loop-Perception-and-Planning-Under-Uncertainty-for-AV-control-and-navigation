#!/usr/bin/env python3

import os
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# Configuration
# ============================================================

DATASET_DIR = "dataset/excel"
MODEL_PATH = "sensor_data_generation/encoder_model.pt"

SEQUENCE_LENGTH = 40
NUM_FEATURES = 2

TRAIN_RATIO = 0.80

BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 1e-3

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

ENCODER_FILES = [
    "AV01_Encoder.xlsx",
    "AV01_Set_B_Encoder.xlsx",
    "AV01_Set_C_Encoder.xlsx",
]


# ============================================================
# Dataset
# ============================================================

class EncoderDataset(Dataset):

    def __init__(
        self,
        files,
        split="train",
        sequence_length=SEQUENCE_LENGTH
    ):

        self.sequence_length = sequence_length

        all_sequences = []
        all_targets = []

        for filename in files:

            path = os.path.join(
                DATASET_DIR,
                filename
            )

            df = pd.read_excel(path)

            values = df[
                [
                    "left_speed",
                    "right_speed"
                ]
            ].values.astype(
                np.float32
            )

            # ------------------------------------------------
            # Normalize each recording
            # ------------------------------------------------

            mean = values.mean(axis=0)

            std = values.std(axis=0)

            std[std < 1e-6] = 1.0

            normalized = (
                values - mean
            ) / std

            # ------------------------------------------------
            # 80/20 temporal split
            # ------------------------------------------------

            split_index = int(
                len(normalized)
                * TRAIN_RATIO
            )

            if split == "train":

                data = normalized[
                    :split_index
                ]

            else:

                data = normalized[
                    split_index:
                ]

            # ------------------------------------------------
            # Create temporal sequences
            # ------------------------------------------------

            for i in range(
                len(data) - sequence_length
            ):

                sequence = data[
                    i:
                    i + sequence_length
                ]

                target = data[
                    i + sequence_length
                ]

                all_sequences.append(
                    sequence
                )

                all_targets.append(
                    target
                )

        self.sequences = np.asarray(
            all_sequences,
            dtype=np.float32
        )

        self.targets = np.asarray(
            all_targets,
            dtype=np.float32
        )

        print(
            f"Encoder {split} sequences: "
            f"{len(self.sequences)}"
        )

    def __len__(self):

        return len(self.sequences)

    def __getitem__(self, index):

        return (
            torch.from_numpy(
                self.sequences[index]
            ),
            torch.from_numpy(
                self.targets[index]
            )
        )


# ============================================================
# Temporal Encoder Network
# ============================================================

class EncoderTemporalNetwork(nn.Module):

    def __init__(
        self,
        input_size=NUM_FEATURES
    ):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )

        self.attention = nn.Sequential(

            nn.Linear(
                128,
                64
            ),

            nn.Tanh(),

            nn.Linear(
                64,
                1
            )
        )

        self.output = nn.Sequential(

            nn.Linear(
                128,
                64
            ),

            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(
                64,
                NUM_FEATURES
            )
        )

    def forward(self, x):

        sequence_features, _ = self.lstm(x)

        attention_scores = (
            self.attention(
                sequence_features
            )
        )

        attention_weights = torch.softmax(
            attention_scores,
            dim=1
        )

        context = (
            sequence_features
            * attention_weights
        ).sum(dim=1)

        output = self.output(
            context
        )

        return output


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

    dataset = EncoderDataset(
        ENCODER_FILES,
        split="train"
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    model = EncoderTemporalNetwork().to(
        DEVICE
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = nn.SmoothL1Loss()

    for epoch in range(epochs):

        model.train()

        total_loss = 0.0

        for sequences, targets in loader:

            sequences = sequences.to(
                DEVICE
            )

            targets = targets.to(
                DEVICE
            )

            optimizer.zero_grad()

            predictions = model(
                sequences
            )

            loss = criterion(
                predictions,
                targets
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_loss += loss.item()

        average_loss = (
            total_loss /
            len(loader)
        )

        print(
            f"Epoch "
            f"{epoch + 1:02d}/{epochs} | "
            f"Loss: {average_loss:.6f}"
        )

    torch.save(
        {
            "model_state_dict":
                model.state_dict(),

            "sequence_length":
                SEQUENCE_LENGTH,

            "num_features":
                NUM_FEATURES,
        },
        MODEL_PATH
    )

    print(
        f"\nEncoder model saved to: "
        f"{MODEL_PATH}"
    )


# ============================================================
# Evaluation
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

    dataset = EncoderDataset(
        ENCODER_FILES,
        split="test"
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    model = EncoderTemporalNetwork().to(
        DEVICE
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model.eval()

    criterion = nn.SmoothL1Loss()

    total_loss = 0.0

    all_predictions = []
    all_targets = []

    with torch.no_grad():

        for sequences, targets in loader:

            sequences = sequences.to(
                DEVICE
            )

            targets = targets.to(
                DEVICE
            )

            predictions = model(
                sequences
            )

            loss = criterion(
                predictions,
                targets
            )

            total_loss += loss.item()

            all_predictions.append(
                predictions.cpu().numpy()
            )

            all_targets.append(
                targets.cpu().numpy()
            )

    predictions = np.concatenate(
        all_predictions
    )

    targets = np.concatenate(
        all_targets
    )

    average_loss = (
        total_loss /
        len(loader)
    )

    mae = np.mean(
        np.abs(
            predictions - targets
        ),
        axis=0
    )

    rmse = np.sqrt(
        np.mean(
            (predictions - targets) ** 2,
            axis=0
        )
    )

    print(
        "\nEncoder Test Results"
    )

    print(
        f"Test sequences: "
        f"{len(dataset)}"
    )

    print(
        f"SmoothL1 loss: "
        f"{average_loss:.6f}"
    )

    print(
        "\nMAE:"
    )

    print(
        f"left_speed: {mae[0]:.4f}"
    )

    print(
        f"right_speed: {mae[1]:.4f}"
    )

    print(
        "\nRMSE:"
    )

    print(
        f"left_speed: {rmse[0]:.4f}"
    )

    print(
        f"right_speed: {rmse[1]:.4f}"
    )


# ============================================================
# ROS 2 Encoder Node
# ============================================================

def ros_main():

    import rclpy

    from rclpy.node import Node

    from std_msgs.msg import String


    class EncoderNode(Node):

        def __init__(self):

            super().__init__(
                "wheel_encoder_state_node"
            )

            self.model = (
                EncoderTemporalNetwork()
                .to(DEVICE)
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
                    "Loaded trained encoder model."
                )

            else:

                self.get_logger().warning(
                    "Encoder model not found."
                )

            self.model.eval()

            self.buffer = []

            # Load HA-2 encoder dataset for ROS 2 playback
            self.dataset_data = []

            encoder_files = [
                Path(os.path.join(DATASET_DIR, "AV01_Encoder.xlsx")),
                Path(os.path.join(DATASET_DIR, "AV01_Set_B_Encoder.xlsx")),
                Path(os.path.join(DATASET_DIR, "AV01_Set_C_Encoder.xlsx")),
            ]

            for encoder_file in encoder_files:
                if encoder_file.exists():
                    df = pd.read_excel(encoder_file)

                    values = df[
                        ["left_speed", "right_speed"]
                    ].values.astype(np.float32)

                    self.dataset_data.append(values)

            if self.dataset_data:
                self.dataset_index = 0
                self.dataset_sample_index = 0

                self.raw_encoder_publisher = (
                    self.create_publisher(
                        String,
                        "/wheel_encoder/data",
                        10
                    )
                )

                # HA-2 encoder sampling interval = 0.01 s = 100 Hz
                self.dataset_timer = self.create_timer(
                    0.01,
                    self.publish_dataset_sample
                )

                self.get_logger().info(
                    f"Loaded {len(self.dataset_data)} encoder recordings for ROS 2 playback."
                )

            self.subscription = (
                self.create_subscription(
                    String,
                    "/wheel_encoder/data",
                    self.encoder_callback,
                    10
                )
            )

            self.publisher = (
                self.create_publisher(
                    String,
                    "/sensor_fusion/encoder_state",
                    10
                )
            )


        def publish_dataset_sample(self):
            if not self.dataset_data:
                return

            data = self.dataset_data[self.dataset_index]

            if self.dataset_sample_index >= len(data):
                self.dataset_index += 1
                self.dataset_sample_index = 0

                if self.dataset_index >= len(self.dataset_data):
                    self.dataset_index = 0

                data = self.dataset_data[self.dataset_index]

            sample = data[self.dataset_sample_index]
            self.dataset_sample_index += 1

            output = String()

            output.data = json.dumps(
                {
                    "timestamp":
                        self.get_clock()
                        .now()
                        .nanoseconds
                        / 1e9,

                    "left_speed":
                        float(sample[0]),

                    "right_speed":
                        float(sample[1])
                }
            )

            self.raw_encoder_publisher.publish(output)

            if self.dataset_sample_index % 100 == 0:
                self.get_logger().info(
                    f"Encoder dataset sample "
                    f"{self.dataset_sample_index}/{len(data)}"
                )


        def encoder_callback(
            self,
            msg
        ):

            try:

                data = json.loads(
                    msg.data
                )

                left_speed = float(
                    data["left_speed"]
                )

                right_speed = float(
                    data["right_speed"]
                )

            except Exception as e:

                self.get_logger().error(
                    f"Invalid encoder data: {e}"
                )

                return

            self.buffer.append(
                [
                    left_speed,
                    right_speed
                ]
            )

            if len(self.buffer) < SEQUENCE_LENGTH:
                return

            sequence = np.asarray(
                self.buffer[
                    -SEQUENCE_LENGTH:
                ],
                dtype=np.float32
            )

            mean = sequence.mean(
                axis=0
            )

            std = sequence.std(
                axis=0
            )

            std[std < 1e-6] = 1.0

            normalized = (
                sequence - mean
            ) / std

            tensor = torch.from_numpy(
                normalized
            ).unsqueeze(
                0
            ).to(
                DEVICE
            )

            with torch.no_grad():

                prediction = (
                    self.model(tensor)
                )

            prediction = (
                prediction[0]
                .cpu()
                .numpy()
            )

            prediction = (
                prediction * std
            ) + mean

            left = float(
                prediction[0]
            )

            right = float(
                prediction[1]
            )

            vehicle_speed = (
                left + right
            ) / 2.0

            wheel_speed_difference = (
                left - right
            )

            output = String()

            output.data = json.dumps(
                {
                    "timestamp":
                        self.get_clock()
                        .now()
                        .nanoseconds
                        / 1e9,

                    "left_speed":
                        left,

                    "right_speed":
                        right,

                    "vehicle_speed":
                        vehicle_speed,

                    "wheel_speed_difference":
                        wheel_speed_difference
                }
            )

            self.publisher.publish(
                output
            )


    rclpy.init()

    node = EncoderNode()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        node.destroy_node()

        rclpy.shutdown()


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=
        "Wheel encoder temporal neural-network module"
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