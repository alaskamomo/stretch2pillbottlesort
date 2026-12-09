# synchronize_stretch for ROS 2 (backup build). Feeds rgbd_synchronizer the ALIGNED depth and names the output
# the way pill_bottle_nodes reads it.
#   ros2 launch synchronized_throttle synchronize_stretch.launch.py rate_hz:=2.0
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

REMAP = [
    ("/camera/depth/image_rect_raw", "/camera/aligned_depth_to_color/image_raw"),
    ("/camera/depth/camera_info", "/camera/aligned_depth_to_color/camera_info"),
    ("/camera_throttled/depth/image_rect_raw", "/camera_throttled/aligned_depth_to_color/image_raw"),
    ("/camera_throttled/depth/camera_info", "/camera_throttled/aligned_depth_to_color/camera_info"),
]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("rate_hz", default_value="2.0"),
        Node(package="synchronized_throttle", executable="synchronized_throttle_node", name="rgbd_synchronizer",
             output="screen", respawn=True, respawn_delay=10.0, remappings=REMAP,
             parameters=[{"rate_hz": LaunchConfiguration("rate_hz")}]),
    ])
