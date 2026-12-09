# demo_recorder node (runs on the LAPTOP): records every demo / test run to a video for the demo write-up.
#   in:   /camera_throttled/color/image_raw (head camera), /gripper_camera/image_raw (claw camera),
#         /pill_bottle/detections (YOLO boxes, drawn on the head view), /pill_bottle/demo_status (what the run says)
#   out:  ~/pill_tests/videos/<run>_<time>.mp4   head view (upright, with boxes) | claw view, plus the last status
#                                                lines and a clock along the bottom
#         ~/pill_tests/videos/<run>_<time>.srt   the status lines as subtitles (most video players show them)
#         ~/pill_tests/videos/<run>_<time>.txt   the status lines with times
# LIVE VIEW: open the link it prints (also saved in ~/pill_tests/live_url.txt) in any browser on the same Wi-Fi:
# the head view with YOLO boxes, the claw view and the latest lines of the run, all the time (not only recording).
# A recording starts at "RUN_START <name>" and stops at "RUN_END <outcome>" (demo_node sends these), so each run
# is its own file. -p always:=true records from the moment it starts until Ctrl+C, run or not.
# The head camera is throttled to about 2 frames a second, so the video looks choppy: film the robot with a phone
# too for the demo video, and use this one for what the robot saw and said.
#   ros2 run pill_bottle_nodes demo_recorder
#   ros2 run pill_bottle_nodes demo_recorder --ros-args -p always:=true -p fps:=10.0
import os
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from pill_bottle_interfaces.msg import Detections

from . import topics
from .common import image_to_numpy
from .geometry import rotate_image

COLORS = {"pill_bottle": (0, 200, 0), "bin": (255, 160, 0)}


def srt_time(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def draw_boxes(img, det, max_age_s=2.0):
    """YOLO boxes (raw image pixels) on the RAW head image."""
    if det is None or time.time() - det[1] > max_age_s:
        return img
    for d in det[0].detections:
        c = COLORS.get(d.name, (0, 200, 255))
        p1, p2 = (int(d.x_min), int(d.y_min)), (int(d.x_max), int(d.y_max))
        cv2.rectangle(img, p1, p2, c, 3)
        cv2.putText(img, f"{d.name} {d.confidence:.2f}", (p1[0], max(20, p1[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, c, 2)
    return img


def compose(head, claw, lines, run, elapsed, height=720, width=1280):
    """One video frame: head view on the left, claw view on the right, the status along the bottom."""
    bar = 150
    frame = np.zeros((height, width, 3), np.uint8)
    top = height - bar
    x = 0
    for img in (head, claw):
        if img is None:
            continue
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        s = top / img.shape[0]
        w = min(int(img.shape[1] * s), width - x)
        if w <= 0:
            break
        frame[:top, x:x + w] = cv2.resize(img, (int(img.shape[1] * s), top))[:, :w]
        x += w + 4
    cv2.putText(frame, f"{run}   {elapsed:6.1f} s   {time.strftime('%H:%M:%S')}", (10, top + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    for i, text in enumerate(lines[-4:]):
        cv2.putText(frame, text[:110], (10, top + 58 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 200), 1)
    return frame


class DemoRecorder(Node):
    def __init__(self):
        super().__init__("demo_recorder")
        self.declare_parameter("out_dir", os.path.expanduser("~/pill_tests/videos"))
        self.declare_parameter("fps", 5.0)
        self.declare_parameter("always", False)
        self.declare_parameter("rotate", "cw")                # head image rotation (same as bottle_detector)
        self.declare_parameter("width", 1280)
        self.declare_parameter("height", 720)
        self.declare_parameter("web_port", 8080)
        self.p = {k: self.get_parameter(k).value for k in ("out_dir", "fps", "always", "rotate", "width", "height")}
        self.web = None
        try:
            from .web_stream import WebStream
            self.web = WebStream(int(self.get_parameter("web_port").value), title="Pill bottle robot: live view")
            os.makedirs(os.path.expanduser("~/pill_tests"), exist_ok=True)
            with open(os.path.expanduser("~/pill_tests/live_url.txt"), "w") as f:
                f.write(self.web.url + "\n")
            self.get_logger().info(f"LIVE VIEW: {self.web.url}")
        except Exception as e:
            self.get_logger().warn(f"no live view: {e}")
        self.run, self.t0 = "live", time.time()
        self.lock = threading.Lock()
        self.head = self.claw = self.det = None
        self.lines = []
        self.writer = None
        qos = topics.image_qos()
        self.create_subscription(Image, topics.HEAD_COLOR, self.on_head, qos)
        self.create_subscription(Image, topics.CLAW_IMAGE, self.on_claw, qos)
        self.create_subscription(Detections, "/pill_bottle/detections", self.on_det, 10)
        self.create_subscription(String, "/pill_bottle/demo_status", self.on_status, 50)
        self.create_timer(1.0 / float(self.p["fps"]), self.tick)
        if self.p["always"]:
            self.start("session")
        self.get_logger().info(f"demo_recorder: waiting for RUN_START on /pill_bottle/demo_status; videos go to "
                               f"{self.p['out_dir']}")

    # ---- inputs ----
    def on_head(self, msg):
        try:
            img = image_to_numpy(msg)
        except Exception:
            return
        with self.lock:
            self.head = img

    def on_claw(self, msg):
        try:
            img = image_to_numpy(msg)
        except Exception:
            return
        with self.lock:
            self.claw = img

    def on_det(self, msg):
        with self.lock:
            self.det = (msg, time.time())

    def on_status(self, msg):
        text = msg.data.strip()
        if text.startswith("RUN_START"):
            self.stop()
            self.start(text[len("RUN_START"):].strip() or "run")
            return
        if text.startswith("RUN_END"):
            self.note(f"RESULT: {text[len('RUN_END'):].strip()}")
            for _ in range(int(self.p["fps"] * 2)):       # hold the result on screen for 2 s
                self.tick()
            if not self.p["always"]:
                self.stop()
            return
        self.note(text)

    # ---- recording ----
    def note(self, text):
        with self.lock:
            self.lines = (self.lines + [text])[-50:]
            if self.writer is not None:
                t = time.time() - self.t0
                self.events.append((t, text))
                self.txt.write(f"{t:7.1f}  {text}\n")
                self.txt.flush()

    def start(self, run):
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in run)[:60]
        os.makedirs(self.p["out_dir"], exist_ok=True)
        self.base = os.path.join(self.p["out_dir"], f"{safe}_{time.strftime('%Y%m%d_%H%M%S')}")
        size = (int(self.p["width"]), int(self.p["height"]))
        with self.lock:
            self.writer = cv2.VideoWriter(self.base + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), float(self.p["fps"]), size)
            self.txt = open(self.base + ".txt", "w")
            self.run, self.t0, self.events, self.lines = run, time.time(), [], []
        self.get_logger().info(f"recording {self.base}.mp4")

    def stop(self):
        with self.lock:
            if self.writer is None:
                return
            self.writer.release()
            self.writer = None
            self.txt.close()
            ev = self.events
        with open(self.base + ".srt", "w") as f:
            for i, (t, text) in enumerate(ev):
                end = ev[i + 1][0] if i + 1 < len(ev) else t + 4.0
                f.write(f"{i + 1}\n{srt_time(t)} --> {srt_time(max(end, t + 0.5))}\n{text}\n\n")
        self.get_logger().info(f"saved {self.base}.mp4 (+ .srt, .txt)")

    def tick(self):
        with self.lock:
            if self.writer is None and self.web is None:
                return
            head = None if self.head is None else rotate_image(draw_boxes(self.head.copy(), self.det),
                                                               self.p["rotate"])
            frame = compose(head, self.claw, list(self.lines), self.run if self.writer is not None else "live",
                            time.time() - self.t0, int(self.p["height"]), int(self.p["width"]))
            if self.writer is not None:
                self.writer.write(frame)
        if self.web is not None:
            self.web.update(frame)


def main():
    rclpy.init()
    node = DemoRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.try_shutdown()
