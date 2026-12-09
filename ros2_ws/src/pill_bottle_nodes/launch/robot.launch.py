# ON THE ROBOT (ssh). Hardware, the throttled camera, and the skill nodes. No YOLO / OCR here (that's the laptop).
#   hardware:  Stretch driver (odom -> base_link tf), head D435i (aligned depth), lidar (/scan), gripper_camera
#   camera:    head_camera.launch.py (light by default), then a throttle -> /camera_throttled/...:
#              Prof. Martinson's synchronized_throttle_node if `ros2 run pill_bottle_nodes check_camera` found it working,
#              otherwise ours (camera_throttle). It crashed with bad_weak_ptr on this robot on Dec 2.
#   control:   motion_node (the only node that moves the robot), grasp_planner (service)
#   skills:    look_server, grasp_server (+ navigator when base_moves:=all). skills:=false leaves them to the laptop
#              (laptop.launch.py stage:=demo starts them there, to save the robot's battery and CPU)
#   base_moves:=rotate (default, the Friday demo): the base only TURNS in place for a grab/drop, never drives.
#              none = no base moves; all = turn and drive (navigator too). Set on grasp_server AND grasp_planner.
#
#   ros2 launch pill_bottle_nodes robot.launch.py
#   ros2 launch pill_bottle_nodes robot.launch.py lidar:=false skills:=false
#   ros2 launch pill_bottle_nodes robot.launch.py mode:=navigation skills:=false    # bottle_tracking T1-T3
#   ros2 launch pill_bottle_nodes robot.launch.py lidar:=false skills:=false        # the demo (skills on the laptop)
import os

from ament_index_python.packages import PackageNotFoundError, get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# Paused for now (Dec 2026): base DRIVING (navigator, driving during a grab). Turning in place is on (demo).
# Turn driving back on with  ros2 launch pill_bottle_nodes robot.launch.py base_moves:=all


def _on(context, name):
    return LaunchConfiguration(name).perform(context).lower() in ("true", "1", "yes")


# Prof. Martinson's rgbd_synchronizer reads /camera/depth/... and writes /camera_throttled/depth/...; point it at
# the ALIGNED depth and name its output the way our nodes read it (topics.py). Same list as check_camera.
PROF_REMAP = [
    ("/camera/depth/image_rect_raw", "/camera/aligned_depth_to_color/image_raw"),
    ("/camera/depth/camera_info", "/camera/aligned_depth_to_color/camera_info"),
    ("/camera_throttled/depth/image_rect_raw", "/camera_throttled/aligned_depth_to_color/image_raw"),
    ("/camera_throttled/depth/camera_info", "/camera_throttled/aligned_depth_to_color/camera_info"),
]


def _base_moves(context):
    """base_moves launch arg -> all | rotate | none (true/false still work: true = all, false = none)."""
    v = LaunchConfiguration("base_moves").perform(context).strip().lower()
    return {"true": "all", "1": "all", "yes": "all", "all": "all", "rotate": "rotate", "turn": "rotate"}.get(v, "none")


def _node(name, **params):
    return Node(package="pill_bottle_nodes", executable=name, name=name, output="screen", parameters=[params])


THROTTLE_CHOICE = os.path.expanduser("~/.config/pill_bottle/throttle")   # written by check_camera


def _throttle_choice(value):
    """auto = what the last check_camera run found working (prof's if it worked, else ours); ours if never run."""
    if value != "auto":
        return value
    try:
        with open(THROTTLE_CHOICE) as f:
            choice = f.read().strip()
        return choice if choice in ("prof", "ours", "cpp") else "ours"
    except OSError:
        return "ours"


def _setup(context):
    core = os.path.join(get_package_share_directory("stretch_core"), "launch")
    arg = lambda n: LaunchConfiguration(n).perform(context)
    out = [
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(core, "stretch_driver.launch.py")),
                                 launch_arguments={"mode": arg("mode"), "broadcast_odom_tf": "True"}.items()),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory("pill_bottle_nodes"), "launch", "head_camera.launch.py")),
            launch_arguments={"head_camera": arg("head_camera")}.items()),
        _node("motion_node"),
        _node("grasp_planner", base_moves=_base_moves(context)),
    ]
    throttle = _throttle_choice(arg("throttle").lower())
    out.append(LogInfo(msg=f"camera throttle: {throttle}"))
    if throttle == "cpp":
        try:
            get_package_prefix("pill_bottle_cpp")
            out.append(Node(package="pill_bottle_cpp", executable="rgbd_throttle", name="rgbd_throttle",
                            output="screen", parameters=[{"rate_hz": float(arg("throttle_rate_hz"))}]))
        except PackageNotFoundError:
            out.append(LogInfo(msg="pill_bottle_cpp isn't built; using ours (camera_throttle)"))
            throttle = "ours"
    if throttle in ("ours", "true", "1", "yes"):
        out.append(_node("camera_throttle", rate_hz=float(arg("throttle_rate_hz"))))
    elif throttle == "prof":
        exe = arg("throttle_exe")
        try:
            lib = os.path.join(get_package_prefix("synchronized_throttle"), "lib", "synchronized_throttle")
        except PackageNotFoundError:
            lib = None
        if lib and os.path.exists(os.path.join(lib, exe)):
            # rate_hz only matters with the fixed version (prof_synchronized_throttle_fix); the original ignores it
            out.append(Node(package="synchronized_throttle", executable=exe, output="screen", remappings=PROF_REMAP,
                            parameters=[{"rate_hz": float(arg("throttle_rate_hz"))}]))
        else:
            found = sorted(os.listdir(lib)) if lib and os.path.isdir(lib) else []
            out.append(LogInfo(msg=f"No synchronized_throttle program '{exe}' (found: {found or 'none'}). "
                                   "Use throttle:=ours instead."))
    if _on(context, "claw"):
        out.append(_node("gripper_camera", legacy_dir=arg("legacy_dir"), rate_hz=float(arg("claw_rate_hz"))))
    if _on(context, "lidar"):
        lidar = os.path.join(core, "rplidar.launch.py")
        if os.path.isfile(lidar):
            out.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(lidar)))
        else:
            out.append(LogInfo(msg=f"No {lidar}; start the lidar yourself so /scan exists (T12/T13/T15/T18 need it)."))
    if _on(context, "skills"):
        moves = _base_moves(context)
        out += [_node("look_server"), _node("grasp_server", base_moves=moves)]
        if moves == "all":
            out.append(_node("navigator"))
        else:
            out.append(LogInfo(msg=f"base_moves:={moves}: navigator not started, grasp_server "
                                   f"{'only turns the base' if moves == 'rotate' else 'never moves the base'}"))
    else:
        out.append(LogInfo(msg="skills:=false: start look_server / grasp_server on the laptop "
                               "(laptop.launch.py stage:=demo does)"))
    return out


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("lidar", default_value="true", description="start the RPLidar (/scan)"),
        DeclareLaunchArgument("head_camera", default_value="light",
                              description="light = gyro/accel off, 15 fps (default); high / low = Hello Robot's launch"),
        DeclareLaunchArgument("claw", default_value="true", description="start the claw camera (gripper_camera)"),
        DeclareLaunchArgument("claw_rate_hz", default_value="3.0",
                              description="claw frames a second (the laptop's gripper_vision uses 2)"),
        DeclareLaunchArgument("throttle", default_value="auto",
                              description="auto = whichever check_camera last found working (prof's first, else "
                                          "ours); ours = pill_bottle_nodes camera_throttle; cpp = pill_bottle_cpp "
                                          "rgbd_throttle; prof = synchronized_throttle; false = none"),
        DeclareLaunchArgument("throttle_rate_hz", default_value="2.0",
                              description="matched color+depth sets sent per second (camera_throttle)"),
        DeclareLaunchArgument("throttle_exe", default_value="synchronized_throttle_node",
                              description="program in the synchronized_throttle package that republishes the camera"),
        DeclareLaunchArgument("skills", default_value="true",
                              description="start look_server, grasp_server and navigator"),
        DeclareLaunchArgument("base_moves", default_value="rotate",
                              description="rotate = turn in place only (demo); none; all = turn + drive (+ navigator)"),
        DeclareLaunchArgument("mode", default_value="position",
                              description="driver mode: position, or navigation for the bottle_tracking T1-T3"),
        DeclareLaunchArgument("legacy_dir", default_value=os.path.expanduser("~/pill_bottle_robot"),
                              description="folder with gripper_cam.py (for the claw camera)"),
        OpaqueFunction(function=_setup),
    ])
