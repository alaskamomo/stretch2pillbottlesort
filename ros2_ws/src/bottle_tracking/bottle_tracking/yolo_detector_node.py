#!/usr/bin/env python3
"""
yolo_detector_node - finds the pill bottle with YOUR trained YOLOv8 model on the head (top) camera.

Runs the model on the head camera color image, takes the depth at the bottle from the
aligned depth image, and publishes the bottle's 3D position:

  /pill_bottle/detection       geometry_msgs/PointStamped  bottle center, camera frame, image timestamp
  /pill_bottle/detection_info  std_msgs/String (JSON)      confidence, pixel, depth, box
  /pill_bottle/detections_all  std_msgs/String (JSON)      EVERY pill_bottle box down to report_conf (several
                                                           bottles, low-confidence ones), each with its 3D point and
                                                           "in_bin"; plus "bins": every bin box (if the model has
                                                           a bin class) with its 3D point (the bin's near side)
  /pill_bottle/debug_image     sensor_msgs/Image           camera image with the boxes drawn (view with rqt_image_view)
                                                           green = pill bottle, yellow = low confidence, red = no depth/too far,
                                                           blue = bin ("IN BIN" on bottles inside it)

/pill_bottle/detection (the one bottle the tracker follows) is only published when a box reaches
conf_threshold. /pill_bottle/detections_all is published for every processed frame, even with no boxes.

  ros2 launch bottle_tracking bottle_tracking.launch.py model_path:=/home/hello-robot/best.pt

Settings (config/params.yaml): model_path, class_name, conf_threshold, imgsz, rotate_image,
bin_class_name (bin), bin_conf_threshold. A bottle is "in_bin" when its box center is inside the bin box (the bin
is clear, so bottles show through it) and it is at the bin's distance (in_bin_depth_min_m..max_m from the near side).
The Stretch head camera is mounted sideways. If you trained on UPRIGHT images, keep
rotate_image: cw (the image is turned upright before YOLO). If you trained on the raw
sideways images, set rotate_image: none. Check with rqt_image_view on /pill_bottle/debug_image.

Needs: pip3 install ultralytics "numpy<2"   (numpy 2 breaks ROS Humble)
"""

import json
import os
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

import message_filters
from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

from bottle_tracking.detection_publisher import deproject
from bottle_tracking.multi_find import bin_label, bottle_in_bin, box_label, box_status


def image_to_numpy(msg):
    """sensor_msgs/Image -> numpy, without cv_bridge."""
    if msg.encoding in ("rgb8", "bgr8"):
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
        arr = arr[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        return arr[:, :, ::-1].copy() if msg.encoding == "rgb8" else arr.copy()   # -> BGR
    if msg.encoding in ("16UC1", "mono16"):
        arr = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.step // 2)
        return arr[:, :msg.width]
    if msg.encoding == "32FC1":
        arr = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.step // 4)
        return arr[:, :msg.width]
    raise ValueError(f"unsupported image encoding {msg.encoding}")


def numpy_to_image(arr_bgr, header):
    msg = Image()
    msg.header = header
    msg.height, msg.width = arr_bgr.shape[:2]
    msg.encoding = "bgr8"
    msg.step = msg.width * 3
    msg.data = np.ascontiguousarray(arr_bgr).tobytes()
    return msg


def rotate(img, mode):
    if mode == "cw":
        return np.rot90(img, k=-1)
    if mode == "ccw":
        return np.rot90(img, k=1)
    return img


def box_to_raw(box, mode, raw_w, raw_h):
    """Map a box (x1, y1, x2, y2) found in the rotated image back to raw image pixels."""
    x1, y1, x2, y2 = box
    if mode == "cw":        # rotated (u', v') <- raw (u = v', v = H-1-u')
        return y1, raw_h - 1 - x2, y2, raw_h - 1 - x1
    if mode == "ccw":       # rotated (u', v') <- raw (u = W-1-v', v = u')
        return raw_w - 1 - y2, x1, raw_w - 1 - y1, x2
    return x1, y1, x2, y2


def draw_box(img, box, color=(0, 255, 0), t=3):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, x2 = max(0, x1), min(w - 1, x2)
    y1, y2 = max(0, y1), min(h - 1, y2)
    img[y1:y1 + t, x1:x2] = color
    img[max(y2 - t, 0):y2, x1:x2] = color
    img[y1:y2, x1:x1 + t] = color
    img[y1:y2, max(x2 - t, 0):x2] = color


class YoloDetector(Node):
    def __init__(self):
        super().__init__("yolo_detector")
        p = self.declare_parameter
        override = p("model_path_override", "").value     # from the launch file's model_path:=...
        self.model_path = os.path.expanduser(override or p("model_path", "").value)
        self.class_name = p("class_name", "pill_bottle").value
        self.conf_thr = p("conf_threshold", 0.5).value
        self.report_conf = p("report_conf", 0.10).value          # boxes this sure or more are still reported
        self.imgsz = int(p("imgsz", 640).value)                   # YOLO input size; 1280 sees farther (T6), slower
        self.rotate_mode = p("rotate_image", "cw").value
        self.max_rate = p("max_rate_hz", 5.0).value
        self.depth_scale = p("depth_scale", 0.001).value          # 16UC1 depth is millimeters
        self.depth_offset = p("depth_offset_m", 0.02).value       # front surface -> bottle center
        self.max_depth = p("max_detect_depth_m", 3.0).value       # ignore look-alikes farther than this
        self.bin_class = p("bin_class_name", "bin").value
        self.bin_conf_thr = p("bin_conf_threshold", self.conf_thr).value
        self.in_bin_range = (p("in_bin_depth_min_m", -0.10).value, p("in_bin_depth_max_m", 0.60).value)
        self.size_warned = False
        self.publish_debug = p("publish_debug_image", True).value
        color_topic = p("color_topic", "/camera_throttled/color/image_raw").value
        depth_topic = p("depth_topic", "/camera_throttled/aligned_depth_to_color/image_raw").value
        info_topic = p("camera_info_topic", "/camera_throttled/color/camera_info").value

        if not self.model_path:
            raise SystemExit("yolo_detector: set model_path in params.yaml or launch with model_path:=/path/to/best.pt")
        if not os.path.isfile(self.model_path):
            raise SystemExit(f"yolo_detector: model file not found: {self.model_path}")
        try:
            from ultralytics import YOLO
        except ImportError:
            raise SystemExit('yolo_detector: run  pip3 install ultralytics "numpy<2"')
        self.model = YOLO(self.model_path)
        names = self.model.names
        self.class_ids = [i for i, n in names.items() if n == self.class_name]
        if not self.class_ids:
            raise SystemExit(f"yolo_detector: class '{self.class_name}' not in model classes {names}")
        self.bin_ids = [i for i, n in names.items() if n == self.bin_class]
        if not self.bin_ids:
            self.get_logger().warn(f"model has no '{self.bin_class}' class {names}: bins won't be reported "
                                   "(use the v9 model or newer)")

        self.K = None
        self.last_run = 0.0
        self.det_pub = self.create_publisher(PointStamped, "/pill_bottle/detection", 10)
        self.info_pub = self.create_publisher(String, "/pill_bottle/detection_info", 10)
        self.all_pub = self.create_publisher(String, "/pill_bottle/detections_all", 10)
        self.dbg_pub = self.create_publisher(Image, "/pill_bottle/debug_image", 2)
        self.create_subscription(CameraInfo, info_topic, self.on_info, qos_profile_sensor_data)
        color_sub = message_filters.Subscriber(self, Image, color_topic, qos_profile=qos_profile_sensor_data)
        depth_sub = message_filters.Subscriber(self, Image, depth_topic, qos_profile=qos_profile_sensor_data)
        self.sync = message_filters.ApproximateTimeSynchronizer([color_sub, depth_sub], 5, 0.05)
        self.sync.registerCallback(self.on_images)
        self.get_logger().info(f"YOLO detector ready: model={self.model_path}, class='{self.class_name}', "
                               f"bin class={'yes' if self.bin_ids else 'NO'}, "
                               f"rotate_image={self.rotate_mode}, waiting for {color_topic} + {depth_topic}")

    def on_info(self, msg):
        self.K = list(msg.k)

    def on_images(self, color_msg, depth_msg):
        now = time.time()
        if self.K is None or now - self.last_run < 1.0 / self.max_rate:
            return
        self.last_run = now
        try:
            color = image_to_numpy(color_msg)
            depth = image_to_numpy(depth_msg)
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=10.0)
            return
        raw_h, raw_w = color.shape[:2]
        view = np.ascontiguousarray(rotate(color, self.rotate_mode))

        result = self.model(view, conf=min(self.report_conf, self.conf_thr, self.bin_conf_thr),
                            classes=self.class_ids + self.bin_ids, imgsz=self.imgsz, verbose=False)[0]
        found = sorted(((float(b.conf[0]), [float(v) for v in b.xyxy[0]], int(b.cls[0])) for b in result.boxes),
                       key=lambda c: -c[0])
        boxes = [(c, b) for c, b, k in found if k in self.class_ids and c >= min(self.report_conf, self.conf_thr)]
        bins = []
        for conf, box, k in found:
            if k not in self.bin_ids or conf < min(self.report_conf, self.bin_conf_thr):
                continue
            d, cu, cv, n_valid = self.box_depth(box, depth, raw_w, raw_h, near_side=True)
            b = {"conf": round(conf, 3), "box": [round(v) for v in box], "pixel": [round(cu), round(cv)],
                 "depth_m": None if d is None else round(d, 3), "depth_px": n_valid, "xyz": None}
            if d is not None:
                b["xyz"] = [round(v, 4) for v in deproject(cu, cv, d, self.K)]
            b["status"] = box_status(conf, d, self.bin_conf_thr, self.max_depth)
            bins.append(b)
        usable_bins = [b for b in bins if b["status"] == "ok"]

        # Every box gets a status. The tracked bottle (/pill_bottle/detection) is the most confident box
        # that reaches conf_threshold, has good depth AND is close enough (far look-alikes are skipped).
        entries = []
        for conf, box in boxes:
            d, cu, cv, n_valid = self.box_depth(box, depth, raw_w, raw_h)
            e = {"conf": round(conf, 3), "box": [round(v) for v in box], "pixel": [round(cu), round(cv)],
                 "depth_m": None if d is None else round(d, 3), "depth_px": n_valid, "xyz": None}
            if d is not None:
                e["xyz"] = [round(v, 4) for v in deproject(cu, cv, d, self.K)]
            e["status"] = box_status(conf, d, self.conf_thr, self.max_depth)
            e["in_bin"] = any(bottle_in_bin(box, b["box"], d, b["depth_m"], self.in_bin_range) for b in usable_bins)
            entries.append(e)
        chosen = next((e for e in entries if e["status"] == "ok"), None)
        if chosen is not None:
            chosen["status"] = "tracked"

        stamp = color_msg.header.stamp.sec + color_msg.header.stamp.nanosec * 1e-9
        self.all_pub.publish(String(data=json.dumps({
            "stamp": stamp, "frame": color_msg.header.frame_id, "conf_threshold": self.conf_thr,
            "boxes": entries, "bins": bins, "bin_class": bool(self.bin_ids)})))
        if chosen is not None:
            x, y, z = chosen["xyz"]
            msg = PointStamped()
            msg.header = color_msg.header
            msg.point.x, msg.point.y, msg.point.z = x, y, z
            self.det_pub.publish(msg)
            self.info_pub.publish(String(data=json.dumps({
                "confidence": chosen["conf"], "pixel": chosen["pixel"], "depth_m": chosen["depth_m"],
                "valid_depth_pixels": chosen["depth_px"], "box_rotated_image": chosen["box"],
                "other_boxes": len(entries) - 1})))
        elif entries:
            why = ", ".join(f"{e['conf']:.2f} {e['status']}" for e in entries)
            self.get_logger().warn(f"pill bottle box(es) seen but not used: {why}", throttle_duration_sec=3.0)

        if self.publish_debug and self.dbg_pub.get_subscription_count() > 0:
            for b in reversed(bins):                 # bins first, so the bottles inside are drawn on top
                text, color = bin_label(b)
                self.label(view, b["box"], text, color)
            for e in reversed(entries):              # most confident drawn last (on top)
                text, color = box_label(e)
                self.label(view, e["box"], text, color)
            self.dbg_pub.publish(numpy_to_image(view, color_msg.header))

    def box_depth(self, box, depth, raw_w, raw_h, near_side=False):
        """Depth at the bottle. Tries the middle half of the box, then the whole box, then a
        slightly bigger box (nearest surface). Handles a depth image with a different size
        than the color image by scaling pixel coordinates. Returns (depth, u, v, n_valid).
        near_side (the bin): the nearest surface in the whole box, the bin's near wall (the camera
        sees through a clear bin, so the middle of the box can be the floor behind it)."""
        u1, v1, u2, v2 = box_to_raw(box, self.rotate_mode, raw_w, raw_h)
        cu, cv = (u1 + u2) / 2, (v1 + v2) / 2
        dh, dw = depth.shape[:2]
        sx, sy = dw / raw_w, dh / raw_h            # 1.0 when depth is aligned at the same size
        if (dw, dh) != (raw_w, raw_h) and not self.size_warned:
            self.get_logger().warn(f"depth image is {dw}x{dh} but color is {raw_w}x{raw_h}; scaling coordinates")
            self.size_warned = True

        def valid_in(fx, pct=None):
            hw, hh = max(2, (u2 - u1) * fx / 2), max(2, (v2 - v1) * fx / 2)
            r = depth[int(max(0, (cv - hh) * sy)):int(min(dh, (cv + hh) * sy)),
                      int(max(0, (cu - hw) * sx)):int(min(dw, (cu + hw) * sx))].astype(np.float64)
            if depth.dtype == np.uint16:
                r = r * self.depth_scale
            return r[np.isfinite(r) & (r > 0.1) & (r < 8.0)]

        tries = ((1.0, True),) if near_side else ((0.5, False), (1.0, False), (1.5, True))
        for fx, use_near in tries:
            valid = valid_in(fx)
            if valid.size >= 10:
                # in the bigger box, the bottle is the NEAREST thing (background is farther)
                d = float(np.percentile(valid, 20)) if use_near else float(np.median(valid))
                return d + (0.0 if near_side else self.depth_offset), cu, cv, int(valid.size)
        return None, cu, cv, int(valid.size)

    @staticmethod
    def label(img, box, text, color):
        draw_box(img, box, color)
        try:
            import cv2
            x1, y1 = int(box[0]), max(18, int(box[1]) - 6)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 6, y1 + 4), (0, 0, 0), -1)   # dark: yellow stays readable
            cv2.putText(img, text, (x1 + 3, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        except ImportError:
            pass


def main():
    rclpy.init()
    node = YoloDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
