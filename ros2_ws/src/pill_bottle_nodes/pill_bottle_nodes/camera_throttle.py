# camera_throttle node (runs ON THE ROBOT): a stand-in for Prof. Martinson's synchronized_throttle_node, which
# crashes at start on this robot (std::bad_weak_ptr). Same job, same output topics:
#   subscribes /camera/color/image_raw, /camera/aligned_depth_to_color/image_raw, /camera/color/camera_info
#              (paired by time stamp)
#   publishes  /camera_throttled/color/image_raw, /camera_throttled/aligned_depth_to_color/image_raw,
#              /camera_throttled/color/camera_info   at rate_hz matched sets a second
# The messages are passed on as they are (same stamps, frames, encodings), so depth stays aligned with color.
# scale < 1 shrinks color + depth (and camera_info) to send less over Wi-Fi, at the cost of YOLO range.
#   ros2 run pill_bottle_nodes camera_throttle --ros-args -p rate_hz:=2.0
import time

import message_filters
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from . import topics
from .common import image_to_numpy, numpy_to_image


class CameraThrottleNode(Node):
    def __init__(self):
        super().__init__("camera_throttle")
        self.rate_hz = float(self.declare_parameter("rate_hz", 2.0).value)
        self.scale = float(self.declare_parameter("scale", 1.0).value)
        slop = float(self.declare_parameter("slop_s", 0.05).value)
        self.period = 1.0 / self.rate_hz if self.rate_hz > 0 else 0.0
        self.last = 0.0
        self.sent = 0
        self.color_pub = self.create_publisher(Image, topics.HEAD_COLOR, 1)
        self.depth_pub = self.create_publisher(Image, topics.HEAD_DEPTH, 1)
        self.info_pub = self.create_publisher(CameraInfo, topics.HEAD_INFO, 1)
        subs = [message_filters.Subscriber(self, Image, topics.RAW_HEAD_COLOR, qos_profile=qos_profile_sensor_data),
                message_filters.Subscriber(self, Image, topics.RAW_HEAD_DEPTH, qos_profile=qos_profile_sensor_data),
                message_filters.Subscriber(self, CameraInfo, topics.RAW_HEAD_INFO, qos_profile=qos_profile_sensor_data)]
        self.sync = message_filters.ApproximateTimeSynchronizer(subs, 5, slop)
        self.sync.registerCallback(self.on_set)
        self.create_timer(10.0, self.report)
        self.get_logger().info(f"camera_throttle: {self.rate_hz} Hz, scale {self.scale} -> {topics.HEAD_NS}/...")

    def on_set(self, color, depth, info):
        now = time.monotonic()
        if now - self.last < self.period:          # throttle first, so skipped frames cost nothing
            return
        self.last = now
        if self.scale != 1.0:
            color, depth, info = self._shrink(color, depth, info)
        self.depth_pub.publish(depth)              # depth + info before color: the localizer pairs the newest depth
        self.info_pub.publish(info)
        self.color_pub.publish(color)
        self.sent += 1

    def _shrink(self, color, depth, info):
        import cv2
        c = image_to_numpy(color)
        d = image_to_numpy(depth)
        w, h = max(1, int(c.shape[1] * self.scale)), max(1, int(c.shape[0] * self.scale))
        c2 = numpy_to_image(cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA), color.header.stamp,
                            color.header.frame_id)
        d2 = numpy_to_image(cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST), depth.header.stamp,
                            depth.header.frame_id)
        i2 = CameraInfo()
        i2.header, i2.distortion_model, i2.d, i2.r = info.header, info.distortion_model, info.d, info.r
        k, p = list(info.k), list(info.p)
        for i in (0, 2, 4, 5):
            k[i] *= self.scale
        for i in (0, 2, 5, 6):
            p[i] *= self.scale
        i2.k, i2.p, i2.width, i2.height = k, p, w, h
        return c2, d2, i2

    def report(self):
        if self.sent == 0:
            self.get_logger().warn("no matched color+depth in 10 s: is the head camera running with aligned depth?")
        else:
            self.get_logger().info(f"sent {self.sent / 10.0:.1f} sets/s")
        self.sent = 0


def main():
    rclpy.init()
    node = CameraThrottleNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
