#!/usr/bin/env python3

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from ultralytics import YOLO


@dataclass
class CameraDetection:
    object_id: int
    class_id: int
    class_name: str
    confidence: float
    x: float
    y: float
    width: float
    height: float


class CameraPerceptionNode(Node):

    def __init__(self):
        super().__init__("camera_perception")

        # ---------------------------------------------------------
        # Parameters
        # ---------------------------------------------------------

        self.declare_parameter(
            "model_path",
            "runs/detect/train/weights/best.pt"
        )

        self.declare_parameter(
            "dataset_path",
            "dataset/kitti/images/val"
        )

        self.declare_parameter(
            "confidence_threshold",
            0.40
        )

        self.declare_parameter(
            "publish_rate",
            5.0
        )

        self.model_path = self.get_parameter(
            "model_path"
        ).value

        self.dataset_path = Path(
            self.get_parameter("dataset_path").value
        )

        self.confidence_threshold = float(
            self.get_parameter("confidence_threshold").value
        )

        publish_rate = float(
            self.get_parameter("publish_rate").value
        )

        # ---------------------------------------------------------
        # Load trained YOLO model
        # ---------------------------------------------------------

        self.get_logger().info(
            f"Loading camera model: {self.model_path}"
        )

        self.model = YOLO(self.model_path)

        self.get_logger().info(
            "Camera deep-learning model loaded."
        )

        # ---------------------------------------------------------
        # Dataset
        # ---------------------------------------------------------

        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Camera dataset not found: {self.dataset_path}"
            )

        self.image_files = sorted(
            [
                p for p in self.dataset_path.iterdir()
                if p.suffix.lower() in
                [".png", ".jpg", ".jpeg"]
            ]
        )

        if not self.image_files:
            raise RuntimeError(
                f"No camera images found in {self.dataset_path}"
            )

        self.image_index = 0

        self.get_logger().info(
            f"Loaded {len(self.image_files)} camera dataset images."
        )

        # ---------------------------------------------------------
        # ROS 2
        # ---------------------------------------------------------

        self.bridge = CvBridge()

        # Raw camera dataset publisher
        self.image_publisher = self.create_publisher(
            Image,
            "/camera/image_raw",
            10
        )

        # Camera perception output
        self.detection_publisher = self.create_publisher(
            String,
            "/sensor_fusion/camera_detections",
            10
        )

        # Annotated image
        self.annotated_image_publisher = self.create_publisher(
            Image,
            "/camera/detections_image",
            10
        )

        # Dataset playback timer
        self.timer = self.create_timer(
            1.0 / publish_rate,
            self.publish_dataset_frame
        )

        self.frame_counter = 0

        self.get_logger().info(
            "Publishing KITTI camera data to: /camera/image_raw"
        )

        self.get_logger().info(
            "Publishing camera detections to: "
            "/sensor_fusion/camera_detections"
        )

    # -------------------------------------------------------------
    # Dataset publishing
    # -------------------------------------------------------------

    def publish_dataset_frame(self):

        if self.image_index >= len(self.image_files):
            self.get_logger().info(
                "Camera dataset completed. Restarting from first frame."
            )
            self.image_index = 0

        image_path = self.image_files[self.image_index]

        frame = cv2.imread(
            str(image_path),
            cv2.IMREAD_COLOR
        )

        if frame is None:
            self.get_logger().warning(
                f"Could not read image: {image_path}"
            )
            self.image_index += 1
            return

        # ---------------------------------------------------------
        # Create ROS image message
        # ---------------------------------------------------------

        image_msg = self.bridge.cv2_to_imgmsg(
            frame,
            encoding="bgr8"
        )

        image_msg.header.stamp = self.get_clock().now().to_msg()
        image_msg.header.frame_id = "camera_link"

        # ---------------------------------------------------------
        # Publish raw camera frame
        # ---------------------------------------------------------

        self.image_publisher.publish(image_msg)

        # ---------------------------------------------------------
        # Run perception on the same published frame
        # ---------------------------------------------------------

        start_time = time.perf_counter()

        detections = self.run_inference(frame)

        self.publish_detections(
            image_msg.header,
            detections
        )

        # ---------------------------------------------------------
        # Annotated image
        # ---------------------------------------------------------

        annotated_frame = self.draw_detections(
            frame,
            detections
        )

        annotated_msg = self.bridge.cv2_to_imgmsg(
            annotated_frame,
            encoding="bgr8"
        )

        annotated_msg.header = image_msg.header

        self.annotated_image_publisher.publish(
            annotated_msg
        )

        # ---------------------------------------------------------
        # Logging
        # ---------------------------------------------------------

        processing_time = (
            time.perf_counter() - start_time
        )

        self.frame_counter += 1

        self.get_logger().info(
            f"Camera frame {self.frame_counter} | "
            f"Dataset: {image_path.name} | "
            f"Objects: {len(detections)} | "
            f"Inference: {processing_time * 1000:.2f} ms"
        )

        self.image_index += 1

    # -------------------------------------------------------------
    # Neural network inference
    # -------------------------------------------------------------

    def run_inference(
        self,
        frame: np.ndarray
    ) -> List[CameraDetection]:

        results = self.model.predict(
            source=frame,
            conf=self.confidence_threshold,
            verbose=False
        )

        detections = []

        next_object_id = 0

        for result in results:

            if result.boxes is None:
                continue

            boxes = result.boxes

            for index in range(len(boxes)):

                xyxy = boxes.xyxy[index].cpu().numpy()

                confidence = float(
                    boxes.conf[index].cpu().item()
                )

                class_id = int(
                    boxes.cls[index].cpu().item()
                )

                class_name = self.model.names[
                    class_id
                ]

                x1, y1, x2, y2 = xyxy

                detections.append(
                    CameraDetection(
                        object_id=next_object_id,
                        class_id=class_id,
                        class_name=class_name,
                        confidence=confidence,
                        x=float(x1),
                        y=float(y1),
                        width=float(x2 - x1),
                        height=float(y2 - y1)
                    )
                )

                next_object_id += 1

        return detections

    # -------------------------------------------------------------
    # Publish detections
    # -------------------------------------------------------------

    def publish_detections(
        self,
        header,
        detections: List[CameraDetection]
    ):

        objects = []

        for detection in detections:

            objects.append(
                {
                    "object_id": detection.object_id,
                    "class_id": detection.class_id,
                    "class_name": detection.class_name,
                    "confidence": detection.confidence,
                    "bbox": {
                        "x": detection.x,
                        "y": detection.y,
                        "width": detection.width,
                        "height": detection.height
                    }
                }
            )

        payload = {
            "timestamp": {
                "sec": header.stamp.sec,
                "nanosec": header.stamp.nanosec
            },
            "frame_id": header.frame_id,
            "sensor": "camera",
            "object_count": len(objects),
            "objects": objects
        }

        message = String()
        message.data = json.dumps(payload)

        self.detection_publisher.publish(
            message
        )

    # -------------------------------------------------------------
    # Visualization
    # -------------------------------------------------------------

    def draw_detections(
        self,
        frame: np.ndarray,
        detections: List[CameraDetection]
    ) -> np.ndarray:

        output = frame.copy()

        for detection in detections:

            x1 = int(detection.x)
            y1 = int(detection.y)

            x2 = int(
                detection.x +
                detection.width
            )

            y2 = int(
                detection.y +
                detection.height
            )

            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            label = (
                f"{detection.class_name} "
                f"{detection.confidence:.2f}"
            )

            cv2.putText(
                output,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        return output


def main(args=None):

    rclpy.init(args=args)

    node = CameraPerceptionNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
