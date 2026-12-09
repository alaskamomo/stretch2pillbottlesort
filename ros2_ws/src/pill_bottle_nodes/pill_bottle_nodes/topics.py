# topics.py: every camera topic name in one place.
#
# The head camera driver runs on the robot. Prof. Martinson's synchronized_throttle package (synchronized_throttle_node,
# installed on the robot) republishes color + depth + camera_info, matched in time and at a lower rate, under
# /camera_throttled/. Everything that USES the head camera reads those, so the laptop never pulls the full stream.
#
# Check the real names once on the robot:   ros2 topic list | grep throttled
# If they differ, change them here, or without editing:  export PILL_HEAD_NS=/some_other_namespace
import os

HEAD_NS = os.environ.get("PILL_HEAD_NS", "/camera_throttled").rstrip("/")

HEAD_COLOR = f"{HEAD_NS}/color/image_raw"
HEAD_DEPTH = f"{HEAD_NS}/aligned_depth_to_color/image_raw"
HEAD_INFO = f"{HEAD_NS}/color/camera_info"

# claw camera (gripper_camera node on the robot; it publishes only claw_rate_hz frames a second)
CLAW_IMAGE = "/gripper_camera/image_raw"

# the full-rate driver topics, on the robot only (nothing here subscribes to them)
RAW_HEAD_COLOR = "/camera/color/image_raw"
RAW_HEAD_DEPTH = "/camera/aligned_depth_to_color/image_raw"
RAW_HEAD_INFO = "/camera/color/camera_info"


def image_qos():
    """QoS for subscribing to the camera topics. Best effort (default) connects to any publisher. If
    `ros2 topic info -v /camera_throttled/color/image_raw` shows the publisher is RELIABLE and frames get lost over
    Wi-Fi, try  export PILL_IMAGE_QOS=reliable  (reliable resends lost pieces of big images)."""
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    reliable = os.environ.get("PILL_IMAGE_QOS", "best_effort").lower() == "reliable"
    return QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                      reliability=ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT)
