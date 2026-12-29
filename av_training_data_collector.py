#!/usr/bin/env python3
"""Collect timestamped ROS 2 topic messages for AV model development.

Run after sourcing ROS 2 and activating the project environment:
    python3 av_training_data_collector_fixed.py

Optional output directory:
    AV_DATA_DIR=data python3 av_training_data_collector_fixed.py

Output: data/av_runtime_raw.jsonl (JSON Lines; one message per line).
"""

import json
import math
import os
import signal
import time
from pathlib import Path
from typing import Any

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


TOPICS = (
    "/decision/planner_intent",
    "/decision/safe_motion",
    "/vehicle/state",
    "/perception/uncertainty",
    "/decision/execution_feedback",
)


def make_json_safe(value: Any) -> Any:
    """Replace non-finite floats so JSON serialization never fails."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): make_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_json_safe(v) for v in value]
    return value


class AVDataCollector(Node):
    def __init__(self) -> None:
        super().__init__("av_training_data_collector")

        output_dir = Path(os.environ.get("AV_DATA_DIR", "data")).expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)
        self.output_file = output_dir / "av_runtime_raw.jsonl"
        self.file_handle = self.output_file.open(
            "a", encoding="utf-8", buffering=1
        )

        self.counts = {topic: 0 for topic in TOPICS}
        self.total_messages = 0
        self.write_errors = 0

        # Do not name this attribute `subscriptions`: rclpy.Node exposes
        # a read-only property with that name.
        self.subscription_handles = []
        for topic in TOPICS:
            handle = self.create_subscription(
                String,
                topic,
                lambda msg, topic_name=topic: self.record(topic_name, msg),
                100,
            )
            self.subscription_handles.append(handle)

        self.report_timer = self.create_timer(10.0, self.report)
        self.get_logger().info(
            f"Recording ROS 2 messages to: {self.output_file.resolve()}"
        )
        self.get_logger().info(
            "Subscribed to: " + ", ".join(TOPICS)
        )
        self.get_logger().info(
            "Start the normal AV pipeline. Press Ctrl+C to stop collection."
        )

    def record(self, topic: str, msg: String) -> None:
        received_ns = time.time_ns()

        try:
            payload = json.loads(msg.data)
            if not isinstance(payload, dict):
                payload = {"_raw_value": payload}
        except (json.JSONDecodeError, TypeError):
            payload = {"_raw_text": msg.data}

        row = {
            "collector_timestamp_ns": received_ns,
            "collector_timestamp_sec": received_ns / 1_000_000_000,
            "topic": topic,
            "payload": make_json_safe(payload),
        }

        try:
            self.file_handle.write(
                json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
            )
            self.counts[topic] += 1
            self.total_messages += 1
        except (OSError, TypeError, ValueError) as exc:
            self.write_errors += 1
            self.get_logger().error(
                f"Failed to write message from {topic}: {exc}"
            )

    def report(self) -> None:
        summary = " | ".join(
            f"{topic.rsplit('/', 1)[-1]}={count}"
            for topic, count in self.counts.items()
        )
        self.get_logger().info(
            f"Recorded {self.total_messages} messages | {summary} | "
            f"write_errors={self.write_errors}"
        )

    def close_output(self) -> None:
        if not self.file_handle.closed:
            self.file_handle.flush()
            self.file_handle.close()

    def destroy_node(self) -> bool:
        try:
            self.close_output()
        finally:
            return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = AVDataCollector()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.report()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
