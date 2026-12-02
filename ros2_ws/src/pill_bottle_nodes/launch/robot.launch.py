# ON THE ROBOT (ssh). Hardware, the throttled camera, and the skill nodes. No YOLO / OCR here (that's the laptop).
#   hardware:  Stretch driver (odom -> base_link tf), head D435i (aligned depth), lidar (/scan), gripper_camera
#   camera:    synchronized_throttle rgbd_synchronizer -> /camera_throttled/... (Prof. Martinson's package)
#   control:   motion_node (the only node that moves the robot), grasp_planner (service)
#   skills:    look_server, grasp_server (+ navigator when base_moves:=true; base moves are paused for now)
#
#   ros2 launch pill_bottle_nodes robot.launch.py
#   ros2 launch pill_bottle_nodes robot.launch.py lidar:=false skills:=false
#   ros2 launch pill_bottle_nodes robot.launch.py mode:=navigation skills:=false    # bottle_tracking T1-T3
import os

from ament_index_python.packages import PackageNotFoundError, get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# Paused for now (Dec 2026): base driving (navigator, base moves during a grab). Turn back on with
#   ros2 launch pill_bottle_nodes robot.launch.py base_moves:=true


def _on(context, name):
    return LaunchConfiguration(name).perform(context).lower() in ("true", "1", "yes")


def _node(name, **params):
    return Node(package="pill_bottle_nodes", executable=name, name=name, output="screen", parameters=[params])


def _setup(context):
    core = os.path.join(get_package_share_directory("stretch_core"), "launch")
    arg = lambda n: LaunchConfiguration(n).perform(context)
    out = [
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(core, "stretch_driver.launch.py")),
                                 launch_arguments={"mode": arg("mode"), "broadcast_odom_tf": "True"}.items()),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(core, "d435i_high_resolution.launch.py"))),
        _node("motion_node"),
        _node("grasp_planner"),
    ]
    if _on(context, "throttle"):
        try:
            get_package_prefix("synchronized_throttle")
            out.append(Node(package="synchronized_throttle", executable="rgbd_synchronizer", output="screen"))
        except PackageNotFoundError:
            out.append(LogInfo(msg="synchronized_throttle isn't installed here: start the throttled camera yourself "
                                   "(ros2 run synchronized_throttle rgbd_synchronizer) so /camera_throttled/... exists"))
    if _on(context, "claw"):
        out.append(_node("gripper_camera", legacy_dir=arg("legacy_dir"), rate_hz=float(arg("claw_rate_hz"))))
    if _on(context, "lidar"):
        lidar = os.path.join(core, "rplidar.launch.py")
        if os.path.isfile(lidar):
            out.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(lidar)))
        else:
            out.append(LogInfo(msg=f"No {lidar}; start the lidar yourself so /scan exists (T12/T13/T15/T18 need it)."))
    if _on(context, "skills"):
        moves = _on(context, "base_moves")
        out += [_node("look_server"), _node("grasp_server", allow_base_moves=moves)]
        if moves:
            out.append(_node("navigator"))
        else:
            out.append(LogInfo(msg="Base moves paused: navigator not started, grasp_server won't drive the base "
                                   "(base_moves:=true to turn them back on)"))
    return out


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("lidar", default_value="true", description="start the RPLidar (/scan)"),
        DeclareLaunchArgument("claw", default_value="true", description="start the claw camera (gripper_camera)"),
        DeclareLaunchArgument("claw_rate_hz", default_value="3.0",
                              description="claw frames a second (the laptop's gripper_vision uses 2)"),
        DeclareLaunchArgument("throttle", default_value="true",
                              description="start rgbd_synchronizer (/camera_throttled/...)"),
        DeclareLaunchArgument("skills", default_value="true",
                              description="start look_server, grasp_server and navigator"),
        DeclareLaunchArgument("base_moves", default_value="false",
                              description="paused for now: true starts navigator and lets grasp_server drive the base"),
        DeclareLaunchArgument("mode", default_value="position",
                              description="driver mode: position, or navigation for the bottle_tracking T1-T3"),
        DeclareLaunchArgument("legacy_dir", default_value=os.path.expanduser("~/pill_bottle_robot"),
                              description="folder with gripper_cam.py (for the claw camera)"),
        OpaqueFunction(function=_setup),
    ])
