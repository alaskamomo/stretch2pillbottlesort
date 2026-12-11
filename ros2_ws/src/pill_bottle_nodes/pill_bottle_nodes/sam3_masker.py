# sam3_masker node (LAPTOP): SAM 3 masks for the YOLO boxes, ONLY when asked (it's slow: ~2 s a frame on a GPU).
#   subscribes /camera_throttled/color/image_raw (topics.HEAD_COLOR) and /pill_bottle/detections
#   service    /pill_bottle/sam3_mask (std_srvs/Trigger): mask the latest detection frame
#   publishes  /pill_bottle/masked_detections (the detection frame it masked) and
#              /pill_bottle/masks (mono8, same header/stamp as that detection frame)
#              pixel value i+1 = detection i of that frame; 0 = nothing. Bins are painted FIRST and everything else
#              on top, so the bin's pixels never include the bottles in it or in front of it (Dec 11 SAM 3 test).
# Run: ros2 run pill_bottle_nodes sam3_masker --ros-args -p model_path:=~/pill_bottle_robot/sam3.pt
# The robot side (world_robot.RosIO) asks for masks only when the bin is in view: before a drop, when counting the
# bin, and when a bottle's box overlaps the bin's. Everything else stays YOLO-only. Off: -p sam3:=off on that node.
import os
import threading
import time
from collections import OrderedDict

import cv2
import numpy as np
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_srvs.srv import Trigger

from pill_bottle_interfaces.msg import Detections

from . import topics
from .common import image_to_numpy


def stamp_key(h):
    return (h.stamp.sec, h.stamp.nanosec)


def label_image(masks, names, shape, bin_name="bin", grow_px=5):
    """masks: list of bool HxW (one per detection, same order). -> uint8 HxW, i+1 where detection i is.
    Bins first, then the rest on top (grown a few px), so a bin's pixels are the bin only."""
    out = np.zeros(shape[:2], np.uint8)
    order = [i for i, n in enumerate(names) if n == bin_name] + [i for i, n in enumerate(names) if n != bin_name]
    k = np.ones((2 * grow_px + 1, 2 * grow_px + 1), np.uint8) if grow_px > 0 else None
    for i in order:
        if i >= len(masks) or i >= 254 or masks[i] is None:
            continue
        m = masks[i]
        if names[i] != bin_name and k is not None:
            m = cv2.dilate(m.astype(np.uint8), k) > 0
        out[m] = i + 1
    return out


class Sam3Masker(Node):
    def __init__(self):
        super().__init__("sam3_masker")
        self.declare_parameter("model_path", "~/pill_bottle_robot/sam3.pt")
        self.declare_parameter("image_topic", topics.HEAD_COLOR)
        self.declare_parameter("keep_frames", 30)
        self.declare_parameter("grow_px", 5)
        self.images = OrderedDict()                 # stamp -> Image msg
        self.det = None
        self.lock = threading.Lock()
        self.model = None
        path = os.path.expanduser(self.get_parameter("model_path").value)
        if not os.path.exists(path):
            self.get_logger().error(f"SAM 3 model not found: {path} (copy sam3.pt from Drive there). "
                                    "Masks are off; the robot falls back to YOLO boxes.")
        else:
            t0 = time.time()
            from ultralytics import SAM
            self.model = SAM(path)
            self.get_logger().info(f"SAM 3 loaded in {time.time() - t0:.0f} s from {path}")
        cb = ReentrantCallbackGroup()
        self.create_subscription(Image, self.get_parameter("image_topic").value, self.on_image, topics.image_qos(),
                                 callback_group=cb)
        self.create_subscription(Detections, "/pill_bottle/detections", self.on_det, 1, callback_group=cb)
        self.pub = self.create_publisher(Image, "/pill_bottle/masks", 1)
        self.pub_det = self.create_publisher(Detections, "/pill_bottle/masked_detections", 1)   # the boxes masked
        self.create_service(Trigger, "/pill_bottle/sam3_mask", self.on_request, callback_group=cb)
        self.get_logger().info("sam3_masker ready: masks only when /pill_bottle/sam3_mask is called")

    def on_image(self, msg):
        with self.lock:
            self.images[stamp_key(msg.header)] = msg
            while len(self.images) > self.get_parameter("keep_frames").value:
                self.images.popitem(last=False)

    def on_det(self, msg):
        with self.lock:
            self.det = msg

    def on_request(self, req, res):
        if self.model is None:
            res.success, res.message = False, "SAM 3 model not loaded"
            return res
        with self.lock:
            det = self.det
            img_msg = self.images.get(stamp_key(det.header)) if det is not None else None
        if det is None or img_msg is None:
            res.success, res.message = False, "no detection frame with a matching camera image yet"
            return res
        names = [d.name for d in det.detections]
        img = image_to_numpy(img_msg)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        masks = []
        t0 = time.time()
        if det.detections:
            boxes = [[d.x_min, d.y_min, d.x_max, d.y_max] for d in det.detections]
            r = self.model(img, bboxes=boxes, verbose=False)[0]
            if r.masks is not None:
                for m in r.masks.data.cpu().numpy():
                    if m.shape != img.shape[:2]:
                        m = cv2.resize(m.astype(np.uint8), (img.shape[1], img.shape[0]),
                                       interpolation=cv2.INTER_NEAREST)
                    masks.append(m > 0.5)
        lab = label_image(masks, names, img.shape, grow_px=self.get_parameter("grow_px").value)
        out = Image()
        out.header = det.header
        out.height, out.width = lab.shape
        out.encoding, out.is_bigendian, out.step = "mono8", 0, lab.shape[1]
        out.data = lab.tobytes()
        self.pub_det.publish(det)               # first, so the robot has the matching boxes when the masks arrive
        self.pub.publish(out)
        res.success = True
        res.message = f"{len(masks)} masks for {len(names)} boxes in {time.time() - t0:.1f} s"
        self.get_logger().info(res.message)
        return res


def main():
    rclpy.init()
    node = Sam3Masker()
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
