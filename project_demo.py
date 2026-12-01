#!/usr/bin/env python3
"""
Interactive architecture viewer for the Closed-Loop Autonomous Vehicle project.

Run:
    python project_demo.py

Important:
- This is an architecture visualization, not a live ROS 2 topic monitor.
- Topic names shown as exact paths are based on the known project interfaces;
  illustrative actuator/feedback paths are explicitly marked as simulated/planned.
- Vehicle Execution models kinematic simulation; it does not control a physical vehicle.
"""
import tkinter as tk
import math
import time

BG = "#101820"
PANEL = "#182631"
TEXT = "#EAF2F8"
MUTED = "#AAB7C4"

# Functional color palette
SENSOR_GREEN = "#46C37B"
PERCEPTION_RED = "#F28B82"
DECISION_BLUE = "#80BFFF"
EXECUTION_ORANGE = "#FFB36B"
FEEDBACK_PURPLE = "#C7A4FF"
WIRE = "#688394"
CYAN = "#54E0D0"
BLUE = "#57B8FF"
YELLOW = "#F4D35E"

MODULES = {
    "Camera": {"xy": (.035, .82), "group": "sensor",
               "desc": "Captures visual frames from the driving scene.",
               "pub": ["/sensors/camera"], "sub": []},
    "Radar": {"xy": (.035, .67), "group": "sensor",
              "desc": "Provides range and relative-velocity observations.",
              "pub": ["/sensors/radar"], "sub": []},
    "LiDAR": {"xy": (.035, .52), "group": "sensor",
              "desc": "Provides 3D point-cloud observations.",
              "pub": ["/sensors/lidar"], "sub": []},
    "IMU": {"xy": (.035, .37), "group": "sensor",
            "desc": "Provides inertial motion information.",
            "pub": ["/vehicle/imu"], "sub": []},
    "Encoder": {"xy": (.035, .22), "group": "sensor",
                "desc": "Provides wheel/encoder motion information.",
                "pub": ["/vehicle/encoder"], "sub": []},
    "Sensor Fusion": {"xy": (.235, .67), "group": "sensor",
                      "desc": "Combines sensor streams into a local-world representation.",
                      "pub": ["/perception/fused_data"],
                      "sub": ["/sensors/camera", "/sensors/radar", "/sensors/lidar",
                              "/vehicle/imu", "/vehicle/encoder"]},
    "Perception": {"xy": (.425, .67), "group": "perception",
                   "desc": "Interprets fused observations and extracts scene/object information.",
                   "pub": ["/perception/objects"], "sub": ["/perception/fused_data"]},
    "Uncertainty": {"xy": (.615, .67), "group": "perception",
                    "desc": "Provides confidence and risk information for decisions.",
                    "pub": ["/perception/uncertainty"], "sub": ["/perception/objects"]},
    "Motion Planner": {"xy": (.625, .43), "group": "decision",
                       "desc": "Chooses a motion intent from perception uncertainty.",
                       "pub": ["/decision/planner_intent"], "sub": ["/perception/uncertainty", "feedback signal"]},
    "Safety Supervisor": {"xy": (.425, .43), "group": "decision",
                          "desc": "Checks planner intent against uncertainty and publishes safe motion.",
                          "pub": ["/decision/safe_motion"],
                          "sub": ["/decision/planner_intent", "/perception/uncertainty", "feedback signal"]},
    "Vehicle Execution": {"xy": (.225, .43), "group": "execution",
                          "desc": "Consumes planner intent and safe motion; simulates actuator commands and kinematic state updates.",
                          "pub": ["/vehicle/actuator_commands", "/vehicle/state"],
                          "sub": ["/decision/planner_intent", "/decision/safe_motion"]},
    "Steering Actuator": {"xy": (.17, .25), "group": "execution",
                          "desc": "Visualizes the steering component of the simulated actuator command; not a physical actuator.",
                          "pub": ["simulated steering response"], "sub": ["/vehicle/actuator_commands"]},
    "Throttle Actuator": {"xy": (.36, .25), "group": "execution",
                          "desc": "Visualizes the throttle component of the simulated actuator command; not a physical actuator.",
                          "pub": ["simulated throttle response"], "sub": ["/vehicle/actuator_commands"]},
    "Brake Actuator": {"xy": (.55, .25), "group": "execution",
                       "desc": "Visualizes the brake component of the simulated actuator command; not a physical actuator.",
                       "pub": ["simulated brake response"], "sub": ["/vehicle/actuator_commands"]},
    "Vehicle State": {"xy": (.36, .06), "group": "execution",
                      "desc": "Represents the simulated vehicle pose, heading and speed published by the execution layer.",
                      "pub": ["/vehicle/state"], "sub": ["simulated motion update"]},
    "Closed-Loop Feedback": {"xy": (.805, .25), "group": "feedback",
                             "desc": "Planned future stage: compare planner intent with executed vehicle state and return measured error to planning. Feedback integration is not yet complete.",
                             "pub": ["feedback signal"],
                             "sub": ["/vehicle/state", "/decision/planner_intent"]},
}

# Detailed inspector content. These descriptions explain the architecture at a
# practical level without claiming that the viewer is reading live source code.
MODULE_DETAILS = {
    "Camera": {
        "purpose": "Capture visual information about lanes, road layout, vehicles, pedestrians, and other visible objects.",
        "code_type": "Sensor acquisition / ROS 2 publisher.",
        "input": "Image frames from the camera source or the project's camera-data generator.",
        "processing": "Supplies image observations to the sensor pipeline. Image interpretation belongs to downstream perception, not this sensor node.",
        "output": "Publishes image data on /sensors/camera.",
        "next": "Sensor Fusion receives the camera stream alongside radar, LiDAR, IMU, and encoder information.",
    },
    "Radar": {
        "purpose": "Provide range and relative-motion observations that help describe nearby objects.",
        "code_type": "Sensor acquisition / ROS 2 publisher.",
        "input": "Radar observations from the sensor source or simulator.",
        "processing": "Exposes radar measurements for fusion; object-level interpretation and cross-sensor association are downstream responsibilities.",
        "output": "Publishes radar data on /sensors/radar.",
        "next": "Sensor Fusion combines these observations with other sensor inputs.",
    },
    "LiDAR": {
        "purpose": "Provide 3D spatial observations of the surroundings.",
        "code_type": "Sensor acquisition / point-cloud publisher.",
        "input": "LiDAR scan or point-cloud data from the sensor source or simulator.",
        "processing": "Supplies geometric measurements. Scene/object interpretation is handled by downstream modules.",
        "output": "Publishes LiDAR data on /sensors/lidar.",
        "next": "Sensor Fusion combines LiDAR geometry with camera, radar, and vehicle-motion data.",
    },
    "IMU": {
        "purpose": "Provide inertial measurements relevant to vehicle motion.",
        "code_type": "Vehicle-state sensor / ROS 2 publisher.",
        "input": "Inertial readings such as angular-rate and acceleration information, according to the configured sensor source.",
        "processing": "Makes motion measurements available to the pipeline; it does not independently choose a driving action.",
        "output": "Publishes IMU data on /vehicle/imu.",
        "next": "Sensor Fusion uses the measurements as part of the local-world and vehicle-motion context.",
    },
    "Encoder": {
        "purpose": "Provide wheel/encoder measurements that help estimate vehicle movement.",
        "code_type": "Vehicle-motion sensor / ROS 2 publisher.",
        "input": "Encoder or wheel-motion readings from the configured source.",
        "processing": "Supplies motion-related measurements for fusion; higher-level state interpretation happens downstream.",
        "output": "Publishes encoder data on /vehicle/encoder.",
        "next": "Sensor Fusion combines the readings with the other sensor streams.",
    },
    "Sensor Fusion": {
        "purpose": "Combine heterogeneous sensor observations into a shared local representation of the driving scene and vehicle context.",
        "code_type": "ROS 2 subscriber/publisher; multi-sensor fusion and data-normalization logic.",
        "input": "Camera, radar, LiDAR, IMU, and encoder topics.",
        "processing": "Collects and aligns available observations and combines their information into a common fused representation. Exact association and filtering details depend on the implementation.",
        "output": "Publishes fused data on /perception/fused_data.",
        "next": "Perception interprets the fused representation rather than processing each sensor stream independently.",
    },
    "Perception": {
        "purpose": "Turn fused sensor observations into scene/object information usable by decision modules.",
        "code_type": "ROS 2 subscriber/publisher; perception and object-extraction logic.",
        "input": "Fused observations from /perception/fused_data.",
        "processing": "Interprets the fused input and extracts object/scene information. The viewer does not inspect the live algorithm or assert a particular neural-network model.",
        "output": "Publishes object/scene information on /perception/objects.",
        "next": "Uncertainty estimates confidence/risk information from the perception output.",
    },
    "Uncertainty": {
        "purpose": "Represent uncertainty or confidence in perception information so decisions can account for incomplete or unreliable observations.",
        "code_type": "ROS 2 subscriber/publisher; uncertainty/risk estimation logic.",
        "input": "Perception output from /perception/objects.",
        "processing": "Transforms object/scene information into an uncertainty-aware representation for planning and safety checks. The exact scoring formula is implementation-specific.",
        "output": "Publishes uncertainty information on /perception/uncertainty.",
        "next": "Motion Planner uses the uncertainty information to select intent; Safety Supervisor also checks it.",
    },
    "Motion Planner": {
        "purpose": "Select a proposed vehicle-motion intent based on the available scene and uncertainty information.",
        "code_type": "ROS 2 subscriber/publisher; rule-based or decision-logic motion planning.",
        "input": "Uncertainty information from /perception/uncertainty. The viewer also depicts a future feedback input, which is not yet integrated.",
        "processing": "Evaluates the input and selects a planner intent such as maintaining a lane, changing lane, slowing down, or stopping, according to supported planner behaviour.",
        "output": "Publishes proposed intent on /decision/planner_intent.",
        "next": "Safety Supervisor evaluates the proposed intent; Vehicle Execution consumes planner intent together with the supervisor's safe-motion output.",
    },
    "Safety Supervisor": {
        "purpose": "Apply safety checks to the proposed motion and issue a safe-motion decision for execution.",
        "code_type": "ROS 2 subscriber/publisher; safety rules, thresholds, and command supervision.",
        "input": "Planner intent from /decision/planner_intent and uncertainty information from /perception/uncertainty. Feedback input is shown as planned only.",
        "processing": "Checks the proposed action against safety conditions and can permit, modify, slow, or stop motion according to its rules. The execution layer treats a fresh valid supervisor output as authoritative.",
        "output": "Publishes safe motion on /decision/safe_motion.",
        "next": "Vehicle Execution uses this output with planner intent; the safety module is not a physical brake controller.",
    },
    "Vehicle Execution": {
        "purpose": "Convert the approved motion decision into simulated actuator commands and update the simulated vehicle's kinematic state.",
        "code_type": "ROS 2 subscriber/publisher; command mapping and kinematic simulation.",
        "input": "Planner intent from /decision/planner_intent and safe motion from /decision/safe_motion.",
        "processing": "Maps the motion decision to simulated steering/throttle/brake values and updates vehicle position, heading, and speed. A missing, stale, or invalid supervisor command is handled fail-safe rather than silently using planner intent alone.",
        "output": "Publishes simulated actuator commands on /vehicle/actuator_commands and simulated vehicle state on /vehicle/state.",
        "next": "The actuator boxes in this diagram are conceptual views of command components, not physical hardware. Vehicle State represents the simulation result.",
    },
    "Steering Actuator": {
        "purpose": "Show the steering component of the simulated command.",
        "code_type": "Conceptual output branch in the architecture visualization; not a separate physical actuator.",
        "input": "Steering component represented within /vehicle/actuator_commands.",
        "processing": "Visualizes the steering value produced by Vehicle Execution. It does not independently drive hardware.",
        "output": "A conceptual simulated steering response used to explain the vehicle-state update.",
        "next": "Its connection to Vehicle State is an explanatory diagram path, not a separate confirmed ROS 2 topic.",
    },
    "Throttle Actuator": {
        "purpose": "Show the throttle/propulsion component of the simulated command.",
        "code_type": "Conceptual output branch in the architecture visualization; not a separate physical actuator.",
        "input": "Throttle component represented within /vehicle/actuator_commands.",
        "processing": "Visualizes the throttle value produced by Vehicle Execution. It does not independently drive hardware.",
        "output": "A conceptual simulated throttle response used to explain the vehicle-state update.",
        "next": "Its connection to Vehicle State is an explanatory diagram path, not a separate confirmed ROS 2 topic.",
    },
    "Brake Actuator": {
        "purpose": "Show the braking component of the simulated command.",
        "code_type": "Conceptual output branch in the architecture visualization; not a separate physical actuator.",
        "input": "Brake component represented within /vehicle/actuator_commands.",
        "processing": "Visualizes the brake value produced by Vehicle Execution. It does not independently operate physical brakes.",
        "output": "A conceptual simulated braking response used to explain the vehicle-state update.",
        "next": "Its connection to Vehicle State is an explanatory diagram path, not a separate confirmed ROS 2 topic.",
    },
    "Vehicle State": {
        "purpose": "Represent the resulting simulated vehicle motion after the execution layer applies its command.",
        "code_type": "Kinematic state-update / ROS 2 publisher representation.",
        "input": "The simulated motion update produced by Vehicle Execution; actuator links are explanatory branches in this diagram.",
        "processing": "Tracks the simulated vehicle pose/position, heading, and speed as the execution model advances.",
        "output": "Publishes simulated state on /vehicle/state.",
        "next": "The planned feedback stage would compare this state with the planned intent to estimate execution error.",
    },
    "Closed-Loop Feedback": {
        "purpose": "Future feedback stage intended to compare planned motion with executed state and use the discrepancy to improve subsequent decisions.",
        "code_type": "Planned error calculation, feedback message, and adaptation logic; not yet integrated.",
        "input": "Planned intent and simulated /vehicle/state, as shown conceptually in the diagram.",
        "processing": "Would calculate differences between intended and executed motion, summarize tracking/error metrics, and send feedback to planning and safety logic.",
        "output": "Conceptual feedback signals to Motion Planner and Safety Supervisor. These are not claimed to be live implemented topics.",
        "next": "This stage remains pending; the current visualization does not represent a completed learning/adaptation loop.",
    },
}


CONNECTIONS = [
    ("Camera", "Sensor Fusion", "/sensors/camera", "sensor"),
    ("Radar", "Sensor Fusion", "/sensors/radar", "sensor"),
    ("LiDAR", "Sensor Fusion", "/sensors/lidar", "sensor"),
    ("IMU", "Sensor Fusion", "/vehicle/imu", "sensor"),
    ("Encoder", "Sensor Fusion", "/vehicle/encoder", "sensor"),
    ("Sensor Fusion", "Perception", "/perception/fused_data", "normal"),
    ("Perception", "Uncertainty", "/perception/objects", "normal"),
    ("Uncertainty", "Motion Planner", "/perception/uncertainty", "normal"),
    ("Uncertainty", "Safety Supervisor", "/perception/uncertainty", "normal"),
    ("Motion Planner", "Safety Supervisor", "/decision/planner_intent", "normal"),
    ("Motion Planner", "Vehicle Execution", "/decision/planner_intent", "normal"),
    ("Safety Supervisor", "Vehicle Execution", "/decision/safe_motion", "normal"),
    ("Vehicle Execution", "Steering Actuator", "steering branch (simulated)", "actuator"),
    ("Vehicle Execution", "Throttle Actuator", "throttle branch (simulated)", "actuator"),
    ("Vehicle Execution", "Brake Actuator", "brake branch (simulated)", "actuator"),
    ("Steering Actuator", "Vehicle State", "steering response (simulated)", "actuator"),
    ("Throttle Actuator", "Vehicle State", "throttle response (simulated)", "actuator"),
    ("Brake Actuator", "Vehicle State", "brake response (simulated)", "actuator"),
    ("Vehicle State", "Closed-Loop Feedback", "executed state (planned feedback)", "feedback"),
    ("Closed-Loop Feedback", "Motion Planner", "feedback to planner (planned)", "feedback"),
    ("Closed-Loop Feedback", "Safety Supervisor", "feedback to supervisor (planned)", "feedback"),
]


def group_colors(group):
    return {
        "sensor": (SENSOR_GREEN, "#123326"),
        "perception": (PERCEPTION_RED, "#3B2427"),
        "decision": (DECISION_BLUE, "#192F46"),
        "execution": (EXECUTION_ORANGE, "#3C2A1B"),
        "feedback": (FEEDBACK_PURPLE, "#302541"),
    }[group]


class Viewer:
    def __init__(self, root):
        self.root = root
        root.title("Closed-Loop Autonomous Vehicle | Communication Viewer")
        root.geometry("1650x980")
        root.minsize(1200, 760)
        root.configure(bg=BG)
        self.running = False
        self.phase = 0.0
        self.last_time = time.time()
        self.selected = None
        self.nodes = {}
        self.links = []
        self.packets = []
        self.build_ui()
        self.draw()
        self.refresh_inspector()
        root.after(35, self.animate)

    def build_ui(self):
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=16, pady=(12, 7))
        tk.Label(header, text="CLOSED-LOOP AUTONOMOUS VEHICLE", bg=BG, fg=TEXT,
                 font=("Segoe UI", 18, "bold")).pack(anchor="w")
        tk.Label(header, text="Sensor inputs • perception • planning • simulated actuation • feedback architecture",
                 bg=BG, fg=MUTED, font=("Segoe UI", 10)).pack(anchor="w", pady=(2, 0))

        bar = tk.Frame(self.root, bg=BG)
        bar.pack(fill="x", padx=16, pady=(0, 8))
        self.play_btn = tk.Button(bar, text="▶ Start Flow", command=self.toggle,
                                  bg=SENSOR_GREEN, fg="#0B151C", relief="flat",
                                  font=("Segoe UI", 10, "bold"), padx=12, pady=7)
        self.play_btn.pack(side="left")
        tk.Button(bar, text="Reset View", command=self.reset, bg="#2B4050", fg=TEXT,
                  relief="flat", padx=12, pady=7).pack(side="left", padx=7)
        self.flow_status = tk.Label(bar, text="FLOW PAUSED", bg=BG, fg=MUTED)
        self.flow_status.pack(side="left", padx=8)
        legend = tk.Frame(bar, bg=BG)
        legend.pack(side="right")
        for label, color in [("Sensors / Fusion", SENSOR_GREEN),
                             ("Perception / Uncertainty", PERCEPTION_RED),
                             ("Planner / Safety", DECISION_BLUE),
                             ("Execution / Simulation", EXECUTION_ORANGE),
                             ("Feedback loop", FEEDBACK_PURPLE)]:
            tk.Label(legend, text="● " + label, bg=BG, fg=color,
                     font=("Segoe UI", 8, "bold")).pack(side="left", padx=4)

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=16, pady=(0, 10))
        self.canvas = tk.Canvas(body, bg="#0B141B", highlightthickness=1,
                                highlightbackground="#2B4050")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _e: self.draw())
        self.canvas.bind("<Button-1>", self.on_click)

        side = tk.Frame(body, bg=PANEL, width=285)
        side.pack(side="right", fill="y", padx=(10, 0))
        side.pack_propagate(False)
        tk.Label(side, text="MODULE INSPECTOR", bg=PANEL, fg=TEXT,
                 font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=12, pady=(13, 8))
        self.inspect_title = tk.Label(side, text="Select a module or connection", bg=PANEL,
                                      fg=DECISION_BLUE, font=("Segoe UI", 10, "bold"),
                                      wraplength=255, justify="left")
        self.inspect_title.pack(anchor="w", padx=12, pady=(0, 8))
        self.inspect_text = tk.Text(side, bg="#111C25", fg=TEXT, relief="flat",
                                    wrap="word", font=("Consolas", 9), padx=9, pady=9)
        self.inspect_text.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.inspect_text.configure(state="disabled")
        tk.Label(self.root,
                 text="Illustrative architecture, not a live ROS 2 monitor. Actuator branches are simulated command components; closed-loop feedback is planned.",
                 bg=BG, fg=MUTED, font=("Segoe UI", 8)).pack(anchor="w", padx=16, pady=(0, 8))

    def layout(self):
        w = max(self.canvas.winfo_width(), 950)
        h = max(self.canvas.winfo_height(), 650)
        boxes = {}
        for name, m in MODULES.items():
            nx, ny = m["xy"]
            bw, bh = 138, 54
            if name in ("Sensor Fusion", "Safety Supervisor", "Vehicle Execution", "Closed-Loop Feedback"):
                bw = 154
            if "Actuator" in name:
                bw = 138
            x = int(nx * (w - bw - 30)) + 12
            y = int((1 - ny) * (h - bh - 52)) + 25
            boxes[name] = (x, y, bw, bh)
        return w, h, boxes

    def route(self, src, dst, boxes):
        sx, sy, sw, sh = boxes[src]
        dx, dy, dw, dh = boxes[dst]
        scx, scy = sx + sw/2, sy + sh/2
        dcx, dcy = dx + dw/2, dy + dh/2

        # Sensor streams trunk into Sensor Fusion
        if src in ("Camera", "Radar", "LiDAR", "IMU", "Encoder") and dst == "Sensor Fusion":
            p1, p2 = (sx + sw, scy), (dx, dcy)
            bus_x = sx + sw + 44
            return [p1, (bus_x, scy), (bus_x, dcy), p2]

        # Main perception chain
        if (src, dst) in (("Sensor Fusion", "Perception"), ("Perception", "Uncertainty")):
            return [(sx + sw, scy), (dx, dcy)]

        # Uncertainty to Planner & Safety
        if src == "Uncertainty" and dst == "Motion Planner":
            p1, p2 = (scx, sy + sh), (dcx, dy)
            lane_y = p1[1] + 18
            return [p1, (scx, lane_y), (dcx, lane_y), p2]
        if src == "Uncertainty" and dst == "Safety Supervisor":
            p1, p2 = (sx, sy + sh - 2), (dcx, dy)
            lane_y = p1[1] + 38
            return [p1, (p1[0], lane_y), (p2[0], lane_y), p2]

        # Decision layer connections
        if src == "Motion Planner" and dst == "Safety Supervisor":
            return [(sx, scy - 5), (dx + dw, dcy - 5)]

        # Motion Planner -> Vehicle Execution loop above Safety Supervisor
        if src == "Motion Planner" and dst == "Vehicle Execution":
            p1 = (sx + sw/2, sy)
            p2 = (dx + dw/2, dy)
            above_y = min(sy, dy) - 22
            return [p1, (scx, above_y), (dcx, above_y), p2]

        if src == "Safety Supervisor" and dst == "Vehicle Execution":
            return [(sx, scy), (dx + dw, scy)]

        # Vehicle Execution down to Actuators
        if src == "Vehicle Execution" and "Actuator" in dst:
            p1 = (scx, sy + sh)
            p2 = (dcx, dy)
            bus_y = max(sy + sh + 24, dy - 25)
            return [p1, (scx, bus_y), (dcx, bus_y), p2]

        # Actuators down to Vehicle State
        if "Actuator" in src and dst == "Vehicle State":
            p1 = (scx, sy + sh)
            p2 = (dcx, dy)
            bus_y = p1[1] + 20
            return [p1, (scx, bus_y), (dcx, bus_y), p2]

        # Vehicle State to Closed-Loop Feedback
        if src == "Vehicle State" and dst == "Closed-Loop Feedback":
            p1 = (sx + sw, scy)
            p2 = (dx + dw/2, dy + dh)
            lane_y = sy + sh + 25
            return [p1, (p1[0] + 30, scy), (p1[0] + 30, lane_y), (dcx, lane_y), p2]

        # Closed-Loop Feedback up and around to Motion Planner
        if src == "Closed-Loop Feedback" and dst == "Motion Planner":
            p1 = (sx + sw/2, sy)
            p2 = (dx + dw, dcy - 6)
            top_lane_y = sy - 28
            return [p1, (scx, top_lane_y), (dx + dw + 30, top_lane_y), (dx + dw + 30, p2[1]), p2]

        # Closed-Loop Feedback up and around to Safety Supervisor
        if src == "Closed-Loop Feedback" and dst == "Safety Supervisor":
            p1 = (sx + sw/2, sy)
            p2 = (dx + dw/2, dy)
            top_lane_y = sy - 48
            return [p1, (scx, top_lane_y), (dcx, top_lane_y), p2]

        # Default fallback route
        if dx >= sx + sw:
            return [(sx + sw, scy), (dx, dcy)]
        if sx >= dx + dw:
            return [(sx, scy), (dx + dw, dcy)]
        if dy >= sy + sh:
            return [(scx, sy + sh), (dcx, dy)]
        return [(scx, sy), (dcx, dy + dh)]

    def draw(self):
        if not hasattr(self, "canvas"):
            return
        self.canvas.delete("all")
        self.nodes, self.links, self.packets = {}, [], []
        w, h, boxes = self.layout()
        self.canvas.create_text(14, 12,
            text="SENSORS → FUSION → PERCEPTION / UNCERTAINTY → PLANNING / SAFETY → SIMULATED EXECUTION",
            anchor="nw", fill=MUTED, font=("Segoe UI", 8, "bold"))
        self.canvas.create_text(14, h - 16,
            text="PURPLE DASHED PATHS = PLANNED CLOSED-LOOP FEEDBACK • ORANGE PATHS = SIMULATED ACTUATION / STATE",
            anchor="sw", fill=FEEDBACK_PURPLE, font=("Segoe UI", 8, "bold"))

        for src, dst, topic, kind in CONNECTIONS:
            pts = self.route(src, dst, boxes)
            flat = [coord for point in pts for coord in point]
            is_feedback = kind == "feedback"
            color = FEEDBACK_PURPLE if is_feedback else EXECUTION_ORANGE if kind == "actuator" else WIRE
            line = self.canvas.create_line(*flat, fill=color, width=2,
                dash=(6, 4) if is_feedback else None, arrow=tk.LAST, arrowshape=(8, 10, 4))

            self.links.append({"line": line, "label": None, "label_bg": None,
                "src": src, "dst": dst, "topic": topic, "kind": kind, "pts": pts, "color": color})

        for name, (x, y, bw, bh) in boxes.items():
            m = MODULES[name]
            edge, fill = group_colors(m["group"])
            ids = [
                self.canvas.create_rectangle(x, y, x+bw, y+bh, fill=fill, outline=edge, width=2, tags=("node",)),
                self.canvas.create_text(x+bw/2, y+bh/2, text=name, fill=TEXT, width=bw-8,
                    font=("Segoe UI", 8, "bold"), tags=("node",))
            ]
            self.nodes[name] = {"box": (x, y, bw, bh), "items": ids}
        self.packets = [{"link": q, "item": None} for q in self.links]

    def point_along_path(self, pts, progress):
        lengths = [math.hypot(pts[i+1][0]-pts[i][0], pts[i+1][1]-pts[i][1])
                   for i in range(len(pts)-1)]
        total = sum(lengths)
        if total <= 0:
            return pts[0]
        target = progress * total
        walked = 0.0
        for i, length in enumerate(lengths):
            if walked + length >= target:
                t = (target - walked) / length if length else 0
                return (pts[i][0] + t*(pts[i+1][0]-pts[i][0]),
                        pts[i][1] + t*(pts[i+1][1]-pts[i][1]))
            walked += length
        return pts[-1]

    def on_click(self, event):
        for name, node in self.nodes.items():
            x, y, w, h = node["box"]
            if x <= event.x <= x+w and y <= event.y <= y+h:
                self.selected = ("module", name)
                self.refresh_inspector()
                return
        best, best_distance = None, float("inf")
        for link in self.links:
            pts = link["pts"]
            for i in range(len(pts)-1):
                x1, y1 = pts[i]
                x2, y2 = pts[i+1]
                dx, dy = x2-x1, y2-y1
                t = 0 if dx == dy == 0 else max(0, min(1,
                    ((event.x-x1)*dx + (event.y-y1)*dy)/(dx*dx+dy*dy)))
                distance = math.hypot(event.x-(x1+t*dx), event.y-(y1+t*dy))
                if distance < best_distance:
                    best, best_distance = link, distance
        if best and best_distance < 20:
            self.selected = ("link", best)
            self.refresh_inspector()

    def refresh_inspector(self):
        title = "Select a module or connection"
        lines = ["Click any module for its purpose, implementation type, input data, processing, outputs, and interfaces.",
                 "", "Click a connection to inspect its source, destination, and data path."]
        if self.selected:
            kind, obj = self.selected
            if kind == "module":
                m = MODULES[obj]
                d = MODULE_DETAILS.get(obj, {})
                title = obj
                lines = [
                    "OVERVIEW :-",
                    d.get("purpose", m["desc"]),
                    "",
                    "CODE / IMPLEMENTATION TYPE :-",
                    d.get("code_type", "Module implementation details not specified."),
                    "",
                    "INPUT DATA :-",
                    d.get("input", "No input details listed."),
                    "",
                    "WHAT IT DOES TO THE DATA :-",
                    d.get("processing", m["desc"]),
                    "",
                    "OUTPUT DATA :-",
                    d.get("output", "No output details listed."),
                    "",
                    "PUBLISHES: :-",
                ] + (["  " + x for x in m["pub"]] or ["  (none listed)"]) + [
                    "",
                    "SUBSCRIBES / INPUTS: :-",
                ] + (["  " + x for x in m["sub"]] or ["  (none listed)"]) + [
                    "",
                    "NEXT IN THE PIPELINE :-",
                    d.get("next", "See the connected modules in the architecture."),
                ]
            else:
                title = f"{obj['src']} → {obj['dst']}"
                lines = ["CONNECTION: :-", obj["topic"], "", f"Source: {obj['src']}",
                         f"Destination: {obj['dst']}"]
                if obj["kind"] == "feedback":
                    lines += ["", "This is a planned feedback path, not a claim of completed integration."]
                elif obj["kind"] in ("actuator", "state"):
                    lines += ["", "This represents simulated actuation/state, not physical hardware."]
        self.inspect_title.configure(text=title)
        self.inspect_text.configure(state="normal")
        self.inspect_text.delete("1.0", "end")
        self.inspect_text.insert("1.0", "\n".join(lines))
        self.inspect_text.configure(state="disabled")

    def toggle(self):
        self.running = not self.running
        self.play_btn.configure(text="⏸ Pause Flow" if self.running else "▶ Start Flow",
                                bg=YELLOW if self.running else SENSOR_GREEN)
        self.flow_status.configure(text="FLOW ANIMATING" if self.running else "FLOW PAUSED",
                                   fg=SENSOR_GREEN if self.running else MUTED)

    def reset(self):
        self.running = False
        self.phase = 0
        self.selected = None
        self.play_btn.configure(text="▶ Start Flow", bg=SENSOR_GREEN)
        self.flow_status.configure(text="FLOW PAUSED", fg=MUTED)
        self.draw()
        self.refresh_inspector()

    def animate(self):
        now = time.time()
        dt = min(now - self.last_time, 0.1)
        self.last_time = now
        if self.running:
            self.phase = (self.phase + dt * 0.35) % 1
            for packet in self.packets:
                link = packet["link"]
                x, y = self.point_along_path(link["pts"], self.phase)
                if packet["item"] is None:
                    packet["item"] = self.canvas.create_oval(x-4, y-4, x+4, y+4,
                        fill=link["color"], outline="#FFFFFF")
                else:
                    self.canvas.coords(packet["item"], x-4, y-4, x+4, y+4)
                    self.canvas.tag_raise(packet["item"])
        self.root.after(35, self.animate)


def main():
    root = tk.Tk()
    Viewer(root)
    root.mainloop()




# --- Additive visual layer: 3D-style natural surroundings (existing logic unchanged) ---
# This layer is drawn in a small inset in the upper-right canvas corner.
def _draw_nature_inset(self):
    # Scale the entire existing illustration up without changing its geometry definitions.
    class _ScaledCanvas:
        def __init__(proxy, canvas, logical_x, logical_y, actual_x, actual_y, scale):
            proxy.canvas = canvas
            proxy.logical_x, proxy.logical_y = logical_x, logical_y
            proxy.actual_x, proxy.actual_y, proxy.scale = actual_x, actual_y, scale
        def _xy(proxy, value, axis):
            if axis == 0:
                return proxy.actual_x + (value - proxy.logical_x) * proxy.scale
            return proxy.actual_y + (value - proxy.logical_y) * proxy.scale
        def _coords(proxy, coords):
            return [proxy._xy(v, i % 2) for i, v in enumerate(coords)]
        def __getattr__(proxy, name):
            target = getattr(proxy.canvas, name)
            if name.startswith('create_'):
                def call(*args, **kwargs):
                    args = list(args)
                    if args and isinstance(args[0], (int, float)):
                        args[0] = proxy._coords(args[0:])
                        args = args[:1]
                    if 'width' in kwargs and isinstance(kwargs['width'], (int, float)):
                        kwargs['width'] *= proxy.scale
                    if 'font' in kwargs and isinstance(kwargs['font'], tuple):
                        font = list(kwargs['font'])
                        for i in range(1, len(font)):
                            if isinstance(font[i], int):
                                font[i] = max(1, round(font[i] * proxy.scale))
                        kwargs['font'] = tuple(font)
                    return target(*args, **kwargs)
                return call
            return target

    raw = self.canvas
    cw = max(raw.winfo_width(), 950)
    x0, y0, ww, hh = cw - 238, 30, 222, 142
    scale = 1.55
    c = _ScaledCanvas(raw, x0, y0, cw - 360, y0, scale)
    x1, y1 = x0 + ww, y0 + hh

    # Inset frame and sky
    c.create_rectangle(x0, y0, x1, y1, fill="#132630",
                       outline="#54717D", width=1, tags=("nature_inset",))
    c.create_rectangle(x0+3, y0+3, x1-3, y0+hh*0.60,
                       fill="#203D4A", outline="", tags=("nature_inset",))
    # Soft clouds
    for cx, cy, r in [(x0+45, y0+25, 7), (x0+54, y0+22, 9),
                      (x0+63, y0+26, 6), (x0+158, y0+18, 5),
                      (x0+166, y0+16, 7), (x0+174, y0+19, 5)]:
        c.create_oval(cx-r, cy-r*.55, cx+r, cy+r*.55,
                      fill="#A7C5CE", outline="", tags=("nature_inset",))
    # Distant background mountain layer (behind the nearer hills)
    c.create_polygon(x0+3, y0+76, x0+29, y0+49, x0+47, y0+66,
                     x0+77, y0+42, x0+103, y0+68, x0+134, y0+47,
                     x0+160, y0+70, x0+190, y0+45, x1-3, y0+69,
                     x1-3, y0+88, x0+3, y0+88,
                     fill="#365D68", outline="", tags=("nature_inset",))
    # Layered 3D hills / mountains
    c.create_polygon(x0+3, y0+78, x0+42, y0+38, x0+70, y0+70,
                     x0+105, y0+43, x0+143, y0+80, x0+180, y0+54,
                     x1-3, y0+78, x1-3, y0+94, x0+3, y0+94,
                     fill="#477A70", outline="", tags=("nature_inset",))
    c.create_polygon(x0+3, y0+85, x0+34, y0+63, x0+67, y0+86,
                     x0+104, y0+66, x0+143, y0+91, x1-3, y0+78,
                     x1-3, y0+103, x0+3, y0+103,
                     fill="#2E6257", outline="", tags=("nature_inset",))
    # Ground plane
    c.create_polygon(x0+3, y0+88, x1-3, y0+88, x1-3, y1-3,
                     x0+3, y1-3, fill="#285541", outline="",
                     tags=("nature_inset",))
    # Perspective road: wider foreground, narrower distance
    c.create_polygon(x0+77, y0+88, x0+117, y0+88,
                     x0+166, y1-3, x0+30, y1-3,
                     fill="#45545D", outline="#75858A", width=1,
                     tags=("nature_inset",))
    # Road center markings in perspective
    c.create_polygon(x0+95, y0+94, x0+98, y0+94,
                     x0+104, y0+108, x0+98, y0+108,
                     fill="#F4D35E", outline="", tags=("nature_inset",))
    c.create_polygon(x0+91, y0+116, x0+97, y0+116,
                     x0+91, y0+130, x0+83, y0+130,
                     fill="#F4D35E", outline="", tags=("nature_inset",))
    # Small low-poly trees, drawn as layered triangles and trunks
    def tree(tx, ty, scale=1.0):
        c.create_rectangle(tx-2*scale, ty+7*scale, tx+2*scale, ty+17*scale,
                           fill="#79553A", outline="", tags=("nature_inset",))
        c.create_polygon(tx, ty-13*scale, tx-9*scale, ty+3*scale,
                         tx+9*scale, ty+3*scale, fill="#67A86F",
                         outline="#8BC58B", tags=("nature_inset",))
        c.create_polygon(tx, ty-6*scale, tx-8*scale, ty+9*scale,
                         tx+8*scale, ty+9*scale, fill="#347B50",
                         outline="", tags=("nature_inset",))
    tree(x0+20, y0+86, .75)
    tree(x0+42, y0+95, .95)
    tree(x0+190, y0+84, .8)
    tree(x0+207, y0+99, 1.0)
    # Distant red vehicle, smaller and higher on the road to create depth.
    # Both vehicles face the viewer with a visible front bumper and windshield.
    rx, ry = x0+111, y0+98
    c.create_polygon(rx-8, ry-5, rx-5, ry-11, rx+5, ry-11, rx+8, ry-5,
                     fill="#C8323E", outline="#FF9BA2", width=1,
                     tags=("nature_inset", "red_vehicle"))
    c.create_polygon(rx-5, ry-10, rx-3, ry-14, rx+3, ry-14, rx+5, ry-10,
                     fill="#A9DFF2", outline="#E3F8FF", width=1,
                     tags=("nature_inset", "red_vehicle"))
    c.create_polygon(rx-8, ry-5, rx+8, ry-5, rx+7, ry+1, rx-7, ry+1,
                     fill="#E34A52", outline="#FFB0B4", width=1,
                     tags=("nature_inset", "red_vehicle"))
    c.create_line(rx-4, ry-1, rx+4, ry-1, fill="#F4D35E", width=1,
                  tags=("nature_inset", "red_vehicle"))
    c.create_oval(rx-7, ry-1, rx-3, ry+3, fill="#101820",
                  outline="#AAB7C4", tags=("nature_inset", "red_vehicle"))
    c.create_oval(rx+3, ry-1, rx+7, ry+3, fill="#101820",
                  outline="#AAB7C4", tags=("nature_inset", "red_vehicle"))

    # Foreground blue vehicle facing directly forward (front view).
    vx, vy = x0+111, y0+119
    # Roof and windshield
    c.create_polygon(vx-13, vy-10, vx-9, vy-19, vx+9, vy-19, vx+13, vy-10,
                     fill="#2582C5", outline="#B9E5FF", width=1,
                     tags=("nature_inset", "blue_vehicle"))
    c.create_polygon(vx-9, vy-17, vx+9, vy-17, vx+11, vy-10, vx-11, vy-10,
                     fill="#9ADCF4", outline="#D7F5FF", width=1,
                     tags=("nature_inset", "blue_vehicle"))
    # Front body and bumper
    c.create_polygon(vx-13, vy-10, vx+13, vy-10, vx+17, vy+5,
                     vx+13, vy+10, vx-13, vy+10, vx-17, vy+5,
                     fill="#3B9CE5", outline="#B9E5FF", width=1,
                     tags=("nature_inset", "blue_vehicle"))
    # Headlights, grille, bumper and front wheels
    c.create_polygon(vx-13, vy-5, vx-8, vy-5, vx-9, vy-1, vx-14, vy-1,
                     fill="#F4D35E", outline="", tags=("nature_inset", "blue_vehicle"))
    c.create_polygon(vx+8, vy-5, vx+13, vy-5, vx+14, vy-1, vx+9, vy-1,
                     fill="#F4D35E", outline="", tags=("nature_inset", "blue_vehicle"))
    c.create_rectangle(vx-5, vy+1, vx+5, vy+4, fill="#173B55",
                       outline="#8AD4F5", tags=("nature_inset", "blue_vehicle"))
    c.create_line(vx-13, vy+7, vx+13, vy+7, fill="#D7F5FF", width=1,
                  tags=("nature_inset", "blue_vehicle"))
    c.create_oval(vx-17, vy+1, vx-12, vy+9, fill="#101820",
                  outline="#AAB7C4", tags=("nature_inset", "blue_vehicle"))
    c.create_oval(vx+12, vy+1, vx+17, vy+9, fill="#101820",
                  outline="#AAB7C4", tags=("nature_inset", "blue_vehicle"))
    c.create_text(x0+9, y0+7, anchor="nw", text="3D ENVIRONMENT",
                  fill="#EAF2F8", font=("Segoe UI", 7, "bold"),
                  tags=("nature_inset", "environment_label"))


# Wrap the existing draw method so its original architecture is drawn first.
# No original methods, modules, connections, or UI controls are replaced.
_viewer_original_draw = Viewer.draw
def _viewer_draw_with_nature(self):
    _viewer_original_draw(self)
    _draw_nature_inset(self)
Viewer.draw = _viewer_draw_with_nature



# Additive vehicle motion animation. Original animation and controls remain untouched.
_viewer_original_animate = Viewer.animate
def _viewer_animate_with_moving_vehicles(self):
    # Keep the original dot animation and controls; scenery vehicles move only
    # while Start Flow is active, matching the communication packets.
    _viewer_original_animate(self)
    if not hasattr(self, "nature_motion_phase"):
        self.nature_motion_phase = 0.0
        self.nature_last_offsets = {"red_vehicle": 0.0, "blue_vehicle": 0.0}
    if not self.running:
        return
    self.nature_motion_phase += 0.075
    cw = max(self.canvas.winfo_width(), 950)
    # Small lateral sways and gentle forward/back movement imply continuous road motion.
    for tag, amplitude, speed, vertical_amp in (
        ("red_vehicle", 5.0, 0.72, 1.2),
        ("blue_vehicle", 8.0, 1.0, 1.8),
    ):
        old_x = self.nature_last_offsets[tag]
        new_x = math.sin(self.nature_motion_phase * speed) * amplitude
        dx = new_x - old_x
        self.canvas.move(tag, dx, 0)
        self.nature_last_offsets[tag] = new_x
    # Subtle road/vehicle bob makes the scene feel alive without affecting the diagram.
    self.canvas.move("red_vehicle", 0, math.sin(self.nature_motion_phase * 1.4) * 0.18)
    self.canvas.move("blue_vehicle", 0, math.sin(self.nature_motion_phase * 1.8) * 0.28)
Viewer.animate = _viewer_animate_with_moving_vehicles

# Additive environment inspector: clicking the 3D inset opens detailed scene and
# sensor/action information in the existing Module Inspector panel.
_viewer_original_refresh_inspector = Viewer.refresh_inspector
def _viewer_refresh_with_environment_details(self):
    if self.selected and self.selected[0] == "environment":
        self.inspect_title.configure(text="3D Environment & Sensor Flow")
        details = [
            "SCENE OVERVIEW :-",
            "The inset illustrates a road scene with terrain, trees, distant hills, a foreground blue vehicle, and a red vehicle farther ahead. The scenery is illustrative; it is not a live camera feed or a physics-based 3D world.",
            "",
            "HOW THE SENSORS SENSE :-",
            "Camera: captures image frames of lanes, vehicles, pedestrians, and visible surroundings.",
            "Radar: measures target range and relative velocity, helping estimate how objects move toward or away from the vehicle.",
            "LiDAR: measures distance to surfaces and objects to form 3D point-cloud data.",
            "IMU: supplies inertial measurements such as acceleration and angular rate for vehicle-motion context.",
            "Encoder: supplies wheel-motion/rotation measurements used to estimate movement.",
            "",
            "WHAT HAPPENS IN THE PIPELINE :-",
            "Sensor Fusion combines available sensor streams into a shared local-world representation. Perception extracts scene/object information. Uncertainty estimates confidence or risk. The Motion Planner proposes a motion intent, and the Safety Supervisor checks it before simulated execution.",
            "",
            "ACTIONS CURRENTLY REPRESENTED :-",
            "Vehicle Execution maps the approved decision to simulated steering, throttle, and brake commands and updates the vehicle's kinematic state. The two cars in this inset are decorative animation only and are not driven by sensor detections or planner output.",
            "",
            "ACTIONS PLANNED FOR FUTURE INTEGRATION :-",
            "Closed-Loop Feedback is still planned: compare intended motion with executed vehicle state, calculate tracking error, and feed that information back to planning and safety. This viewer does not claim that feedback learning/adaptation is already integrated.",
            "",
            "ANIMATION CONTROL :-",
            "The illustrated vehicles move only while Start Flow is active and pause when the flow is paused. Their movement is visual only, not a real vehicle-control command.",
        ]
        self.inspect_text.configure(state="normal")
        self.inspect_text.delete("1.0", "end")
        self.inspect_text.insert("1.0", "\n".join(details))
        self.inspect_text.configure(state="disabled")
        return
    _viewer_original_refresh_inspector(self)
Viewer.refresh_inspector = _viewer_refresh_with_environment_details

_viewer_original_on_click = Viewer.on_click
def _viewer_on_click_with_environment_inspector(self, event):
    canvas_width = max(self.canvas.winfo_width(), 950)
    # Match the actual scaled inset bounds used by _draw_nature_inset.
    inset_left = canvas_width - 360
    inset_right = inset_left + 222 * 1.55
    inset_top = 30
    inset_bottom = inset_top + 142 * 1.55
    if inset_left <= event.x <= inset_right and inset_top <= event.y <= inset_bottom:
        self.selected = ("environment", "3D Environment")
        self.refresh_inspector()
        return
    _viewer_original_on_click(self, event)
Viewer.on_click = _viewer_on_click_with_environment_inspector

if __name__ == "__main__":
    main()