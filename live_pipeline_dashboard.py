#!/usr/bin/env python3
"""
Live dashboard for the Closed-Loop Autonomous Driving capstone.

Subscribes to existing ROS 2 topics and plots only values actually received:
  /vehicle/state
  /decision/safe_motion
  /perception/uncertainty
  /decision/execution_feedback

Run in a sourced ROS 2 Jazzy environment with matplotlib installed:
  source /opt/ros/jazzy/setup.bash
  source ~/av_closed_loop/.venv/bin/activate
  python3 ~/av_closed_loop/live_pipeline_dashboard.py

No sample data is generated. Missing fields/topics remain empty and are reported
in the dashboard status line.
"""

import json
import math
import threading
import time
from collections import deque

import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.dates import DateFormatter

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


WINDOW_SECONDS = 120
MAX_POINTS = 1500

TOPICS = {
    "vehicle": "/vehicle/state",
    "safe": "/decision/safe_motion",
    "uncertainty": "/perception/uncertainty",
    "feedback": "/decision/execution_feedback",
}


def as_float(data, *keys):
    """Return the first finite numeric value found among candidate keys."""
    for key in keys:
        value = data.get(key)
        if isinstance(value, bool) or value is None:
            continue
        try:
            result = float(value)
            if math.isfinite(result):
                return result
        except (TypeError, ValueError):
            continue
    return None


def nested_dict(data, *keys):
    for key in keys:
        value = data.get(key)
        if isinstance(value, dict):
            return value
    return {}


class DashboardSubscriber(Node):
    def __init__(self, store, lock):
        super().__init__("av_live_dashboard")
        self.store = store
        self.lock = lock
        self.last_seen = {name: None for name in TOPICS}

        self.create_subscription(
            String, TOPICS["vehicle"],
            lambda msg: self.receive("vehicle", msg), 50
        )
        self.create_subscription(
            String, TOPICS["safe"],
            lambda msg: self.receive("safe", msg), 50
        )
        self.create_subscription(
            String, TOPICS["uncertainty"],
            lambda msg: self.receive("uncertainty", msg), 50
        )
        self.create_subscription(
            String, TOPICS["feedback"],
            lambda msg: self.receive("feedback", msg), 50
        )

        self.get_logger().info("Live dashboard subscribed to pipeline topics.")

    def receive(self, source, msg):
        now = time.time()
        try:
            data = json.loads(msg.data)
            if not isinstance(data, dict):
                return
        except (json.JSONDecodeError, TypeError):
            return

        # Support wrappers used by some nodes without assuming they exist.
        state = nested_dict(data, "vehicle_state", "state")
        safe = nested_dict(data, "safe_motion", "supervisor", "safety")
        uncertainty = nested_dict(data, "uncertainty_data", "uncertainty")
        feedback = nested_dict(data, "execution_feedback", "feedback")

        with self.lock:
            self.last_seen[source] = now

            if source == "vehicle":
                actual = as_float(data, "speed_mps", "actual_speed_mps", "speed")
                if actual is None:
                    actual = as_float(state, "speed_mps", "actual_speed_mps", "speed")
                if actual is not None:
                    self.store["actual_speed"].append((now, actual))

            elif source == "safe":
                target = as_float(
                    data, "target_speed_mps", "target_speed",
                    "approved_target_speed_mps", "safe_speed_mps"
                )
                if target is None:
                    target = as_float(
                        safe, "target_speed_mps", "target_speed",
                        "approved_target_speed_mps", "safe_speed_mps"
                    )
                if target is not None:
                    self.store["target_speed"].append((now, target))

                # Graph 2 records actual supervisor outcomes from the live message.
                supervisor = data.get("safety_supervisor", {})
                if not isinstance(supervisor, dict):
                    supervisor = {}
                overridden = supervisor.get("overridden", data.get("overridden"))
                status_text = str(supervisor.get("status", "")).lower()
                action_name = str(data.get("action_name", "")).lower()
                reason = str(data.get("trigger", supervisor.get("trigger", ""))).lower()

                # Use 1/0 event markers; do not infer missing supervisor fields.
                if isinstance(overridden, bool):
                    self.store["overridden"].append((now, 1.0 if overridden else 0.0))
                    self.store["accepted"].append((now, 0.0 if overridden else 1.0))
                elif status_text in ("accepted", "overridden", "rejected"):
                    did_override = status_text in ("overridden", "rejected")
                    self.store["overridden"].append((now, 1.0 if did_override else 0.0))
                    self.store["accepted"].append((now, 0.0 if did_override else 1.0))

            elif source == "uncertainty":
                # The current message nests the overall value at
                # environment.combined_uncertainty_factor.
                environment = nested_dict(data, "environment")
                stochastic = nested_dict(data, "stochastic_scenario")

                value = as_float(
                    data,
                    "combined_uncertainty_factor",
                    "uncertainty_factor",
                    "uncertainty",
                    "uncertainty_score",
                    "factor",
                )
                if value is None:
                    value = as_float(
                        environment,
                        "combined_uncertainty_factor",
                        "uncertainty_factor",
                        "uncertainty",
                        "uncertainty_score",
                        "factor",
                    )
                if value is None:
                    value = as_float(
                        uncertainty,
                        "combined_uncertainty_factor",
                        "uncertainty_factor",
                        "uncertainty",
                        "uncertainty_score",
                        "factor",
                    )

                # Plot this separately: it describes stochastic disturbance,
                # not the combined environmental uncertainty factor.
                stochastic_factor = as_float(stochastic, "combined_factor", "factor")

                if value is not None:
                    self.store["uncertainty"].append((now, value))
                if stochastic_factor is not None:
                    self.store["stochastic_factor"].append((now, stochastic_factor))

            elif source == "feedback":
                target = as_float(
                    data, "approved_target_speed_mps", "target_speed_mps",
                    "target_speed"
                )
                actual = as_float(data, "actual_speed_mps", "speed_mps")
                error = as_float(
                    data, "raw_speed_error_mps", "speed_error_mps",
                    "tracking_error_mps", "ema_speed_error_mps"
                )
                reliability = as_float(data, "reliability", "tracking_reliability")
                recommendation = as_float(
                    data, "recommended_speed_ceiling_mps",
                    "recommended_speed_mps", "recommendation_mps"
                )

                if target is None:
                    target = as_float(
                        feedback, "approved_target_speed_mps", "target_speed_mps",
                        "target_speed"
                    )
                if actual is None:
                    actual = as_float(feedback, "actual_speed_mps", "speed_mps")
                if error is None:
                    error = as_float(
                        feedback, "raw_speed_error_mps", "speed_error_mps",
                        "tracking_error_mps", "ema_speed_error_mps"
                    )
                if reliability is None:
                    reliability = as_float(feedback, "reliability", "tracking_reliability")
                if recommendation is None:
                    recommendation = as_float(
                        feedback, "recommended_speed_ceiling_mps",
                        "recommended_speed_mps", "recommendation_mps"
                    )

                if target is not None:
                    self.store["target_speed"].append((now, target))
                if actual is not None:
                    self.store["feedback_actual_speed"].append((now, actual))
                if error is not None:
                    self.store["tracking_error"].append((now, error))
                if reliability is not None:
                    self.store["reliability"].append((now, reliability))
                if recommendation is not None:
                    self.store["recommendation"].append((now, recommendation))


def main():
    rclpy.init()
    lock = threading.Lock()
    series_names = (
        "actual_speed", "target_speed", "accepted", "overridden",
        "uncertainty", "stochastic_factor", "feedback_actual_speed",
        "tracking_error", "reliability", "recommendation"
    )
    store = {name: deque(maxlen=MAX_POINTS) for name in series_names}

    node = DashboardSubscriber(store, lock)
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.canvas.manager.set_window_title("Autonomous Driving | Live Pipeline Dashboard")
    fig.suptitle("Closed-Loop Perception and Planning Under Uncertainty", fontsize=15)

    ax_speed, ax_risk, ax_uncertainty, ax_corrector = axes.flatten()
    ax_speed.set_title("1. Supervisor Target vs. Vehicle Speed")
    ax_speed.set_ylabel("Speed (m/s)")
    ax_speed.set_xlabel("Time")
    ax_speed.grid(True, alpha=0.3)

    ax_risk.set_title("2. Safety Supervisor Decisions")
    ax_risk.set_ylabel("Event marker (1 = yes, 0 = no)")
    ax_risk.set_xlabel("Time")
    ax_risk.grid(True, alpha=0.3)

    ax_uncertainty.set_title("3. Perception Uncertainty")
    ax_uncertainty.set_ylabel("Uncertainty value")
    ax_uncertainty.set_xlabel("Time")
    ax_uncertainty.grid(True, alpha=0.3)

    ax_corrector.set_title("4. AI Corrector Feedback")
    ax_corrector.set_ylabel("Speed error / reliability / recommendation")
    ax_corrector.set_xlabel("Time")
    ax_corrector.grid(True, alpha=0.3)

    status = fig.text(0.01, 0.01, "Waiting for live ROS 2 messages...", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))

    def plot_series(ax, series, label, style="-"):
        if not series:
            return
        xs = [time.strftime("%H:%M:%S", time.localtime(t)) for t, _ in series]
        ys = [v for _, v in series]
        ax.plot(xs, ys, style, linewidth=1.5, label=label)

    def update(_frame):
        cutoff = time.time() - WINDOW_SECONDS
        with lock:
            snapshot = {
                name: [(t, v) for t, v in values if t >= cutoff]
                for name, values in store.items()
            }
            last_seen = dict(node.last_seen)

        for ax in axes.flatten():
            ax.clear()
            ax.grid(True, alpha=0.3)
            ax.xaxis.set_major_locator(plt.MaxNLocator(6))

        ax_speed.set_title("1. Supervisor Target vs. Vehicle Speed")
        ax_speed.set_ylabel("Speed (m/s)")
        ax_speed.set_xlabel("Time")
        plot_series(ax_speed, snapshot["target_speed"], "Supervisor-approved target")
        plot_series(ax_speed, snapshot["actual_speed"], "Vehicle actual speed")
        plot_series(ax_speed, snapshot["feedback_actual_speed"], "Actual speed (feedback)")
        if ax_speed.lines:
            ax_speed.legend(fontsize=8, loc="best")

        ax_risk.set_title("2. Safety Supervisor Decisions")
        ax_risk.set_ylabel("Event marker (1 = yes, 0 = no)")
        ax_risk.set_xlabel("Time")
        plot_series(ax_risk, snapshot["accepted"], "Accepted by supervisor")
        plot_series(ax_risk, snapshot["overridden"], "Overridden by supervisor")
        ax_risk.set_ylim(-0.15, 1.15)
        ax_risk.set_yticks([0, 1], labels=["No", "Yes"])
        if ax_risk.lines:
            ax_risk.legend(fontsize=8, loc="best")
        else:
            ax_risk.text(
                0.5, 0.5,
                "Waiting for supervisor status / overridden / action_name fields",
                ha="center", va="center", transform=ax_risk.transAxes
            )

        ax_uncertainty.set_title("3. Perception Uncertainty")
        ax_uncertainty.set_ylabel("Uncertainty value")
        ax_uncertainty.set_xlabel("Time")
        plot_series(
            ax_uncertainty, snapshot["uncertainty"],
            "Combined uncertainty factor"
        )
        plot_series(
            ax_uncertainty, snapshot["stochastic_factor"],
            "Stochastic disturbance factor", "--"
        )
        if not ax_uncertainty.lines:
            ax_uncertainty.text(
                0.5, 0.5, "Waiting for uncertainty values",
                ha="center", va="center", transform=ax_uncertainty.transAxes
            )
        else:
            ax_uncertainty.legend(fontsize=8, loc="best")

        ax_corrector.set_title("4. AI Corrector Feedback")
        ax_corrector.set_ylabel("Value (units shown in legend)")
        ax_corrector.set_xlabel("Time")
        plot_series(ax_corrector, snapshot["tracking_error"], "Tracking error (m/s)")
        plot_series(ax_corrector, snapshot["reliability"], "Reliability")
        plot_series(ax_corrector, snapshot["recommendation"], "Recommended speed (m/s)")
        if ax_corrector.lines:
            ax_corrector.legend(fontsize=8, loc="best")
        else:
            ax_corrector.text(
                0.5, 0.5, "Waiting for Corrector feedback",
                ha="center", va="center", transform=ax_corrector.transAxes
            )

        for ax in axes.flatten():
            ax.tick_params(axis="x", labelrotation=25)
            # Keep a readable number of time labels on the x axis.
            for label in ax.get_xticklabels():
                label.set_fontsize(8)

        now = time.time()
        parts = []
        for key, topic in TOPICS.items():
            seen = last_seen.get(key)
            if seen is None:
                parts.append(f"{key}: waiting")
            else:
                age = now - seen
                parts.append(f"{key}: {age:.1f}s ago")
        status.set_text(
            "Live topic status | " + " | ".join(parts) +
            f" | Showing last {WINDOW_SECONDS}s | No sample data generated"
        )
        return []

    ani = animation.FuncAnimation(fig, update, interval=1000, blit=False, cache_frame_data=False)

    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        ani.event_source.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
