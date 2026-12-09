# The head D435i on its own, the way robot.launch.py starts it. Used by robot.launch.py and by check_camera.
#   ros2 launch pill_bottle_nodes head_camera.launch.py                  # light (default)
#   ros2 launch pill_bottle_nodes head_camera.launch.py head_camera:=low
# light: the RealSense driver's own launch with the gyro/accelerometer off and 15 fps. The D435i's Motion Module
#        hardware error kept knocking the camera off USB with Hello Robot's launch (Dec 2026).
# high / low: Hello Robot's d435i_high_resolution / d435i_low_resolution launch.
# Topics either way: /camera/color/image_raw, /camera/aligned_depth_to_color/image_raw, /camera/color/camera_info
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def _camera(context):
    mode = LaunchConfiguration("head_camera").perform(context)
    if mode in ("high", "low"):
        core = os.path.join(get_package_share_directory("stretch_core"), "launch")
        return [IncludeLaunchDescription(PythonLaunchDescriptionSource(
            os.path.join(core, f"d435i_{mode}_resolution.launch.py")))]
    if mode != "light":
        raise RuntimeError(f"head_camera must be light, low or high, not '{mode}'")
    rs = os.path.join(get_package_share_directory("realsense2_camera"), "launch", "rs_launch.py")
    return [IncludeLaunchDescription(PythonLaunchDescriptionSource(rs), launch_arguments={
        "camera_namespace": "",                       # topics /camera/color/... like Hello Robot's launch
        "camera_name": "camera",
        "enable_gyro": "false", "enable_accel": "false",
        "align_depth.enable": "true",
        "rgb_camera.color_profile": "1280x720x15",
        "depth_module.depth_profile": "848x480x15",
    }.items())]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("head_camera", default_value="light",
                              description="light = gyro/accel off, 15 fps (default); high / low = Hello Robot's launch"),
        OpaqueFunction(function=_camera),
    ])
