# ON THE LAPTOP. The perception nodes only (YOLO, depth, claw vision, orientation, label OCR), on the throttled
# camera topics from the robot. Start robot.launch.py on the robot first.
#   ros2 launch pill_bottle_nodes laptop.launch.py stage:=distance
# Then run the tester (on the robot over ssh, or here; they only talk to nodes):
#   ros2 run pill_bottle_nodes test_distance
# stages: cameras | detector | distance | gripper_vision | planner | arm | grasp | full | label | orientation
#         | bin | range | base | motion | gripper | t2 | grip | demo
# demo / t2 / grip also start the SKILL nodes (look_server, grasp_server) here instead of on the robot, plus
# demo_recorder (video of each run) and accuracy_node. Pair them with ./run_robot.sh demo (skills:=false there).
# If the skill nodes have trouble over the network, run them on the robot instead: ./run_robot.sh grasp and
#   ros2 launch pill_bottle_nodes laptop.launch.py stage:=demo skills:=false
# orientation_model:=/path/orientation_cls.pt also starts orientation_classifier (T17) wherever the localizer runs.
# sam3:=true also starts sam3_masker (SAM 3 masks, only when the robot asks: bin in view). Needs sam3.pt.
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HEAD = ["bottle_detector", "bottle_localizer"]
STAGES = {
    "cameras": [],
    "detector": ["bottle_detector"],
    "distance": HEAD,
    "gripper_vision": ["gripper_vision"],
    "planner": HEAD,
    "arm": HEAD,
    "grasp": HEAD + ["gripper_vision"],
    "full": HEAD + ["gripper_vision"],                           # task_manager, T19b (+ demo_run, T12/T18 later)
    "label": ["bottle_detector", "label_reader"],                # T16 test_label (paused for now)
    "orientation": HEAD + ["orientation_classifier"],            # T17 test_orientation
    "bin": ["bottle_detector"],                                  # T11 test_bin_detection
    "range": [],                                                 # T3/T6 test_range runs its own YOLO: run it HERE
    "base": [], "motion": [], "gripper": [],                     # robot-only testers
    # the Friday demo (turn only): skill nodes here too (SKILLS), plus the recorder and the accuracy tracker
    "t2": HEAD + ["look_server", "demo_recorder", "accuracy_node"],                         # t2_count
    "grip": HEAD + ["gripper_vision", "look_server", "grasp_server", "demo_recorder", "accuracy_node"],
    "demo": HEAD + ["gripper_vision", "look_server", "grasp_server", "demo_recorder", "accuracy_node"],
}
SKILLS = {"look_server", "grasp_server"}
USES_LEGACY = {"bottle_detector", "gripper_vision"}


def make_nodes(context):
    arg = lambda n: LaunchConfiguration(n).perform(context)
    stage = arg("stage")
    if stage not in STAGES:
        raise RuntimeError(f"stage must be one of {list(STAGES)}, got '{stage}'")
    names = list(STAGES[stage])
    orientation_model = arg("orientation_model")
    if orientation_model and "bottle_localizer" in names and "orientation_classifier" not in names:
        names.append("orientation_classifier")
    if "orientation_classifier" in names and not orientation_model:
        raise RuntimeError("stage:=orientation needs orientation_model:=/path/to/orientation_cls.pt")
    if arg("skills").lower() in ("false", "0", "no"):
        names = [n for n in names if n not in SKILLS]
    if arg("record").lower() in ("false", "0", "no"):
        names = [n for n in names if n != "demo_recorder"]
    if arg("sam3").lower() in ("true", "1", "yes") and "bottle_detector" in names:
        names.append("sam3_masker")             # SAM 3 masks on request (look_server / grasp_server ask for them)
    nodes = []
    for name in names:
        params = {}
        if name == "grasp_server":
            params["base_moves"] = arg("base_moves")
        if name in USES_LEGACY:
            params["legacy_dir"] = os.path.expanduser(arg("legacy_dir"))
        if name in ("bottle_detector", "orientation_classifier"):
            params["rotate"] = arg("rotate")
        if name == "orientation_classifier":
            params["model_path"] = os.path.expanduser(orientation_model)
        if name == "sam3_masker":
            params["model_path"] = os.path.expanduser(arg("sam3_model"))
        nodes.append(Node(package="pill_bottle_nodes", executable=name, name=name, output="screen",
                          parameters=[params]))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("stage", default_value="full"),
        DeclareLaunchArgument("legacy_dir", default_value="~/pill_bottle_robot",
                              description="laptop copy of the robot's ~/pill_bottle_robot "
                                          "(detect_bottles.py, gripper_cam.py and the model)"),
        DeclareLaunchArgument("rotate", default_value="cw", description="head image rotation: cw | ccw | 180 | none"),
        DeclareLaunchArgument("orientation_model", default_value="",
                              description="orientation classification model (T17); empty = depth-only orientation"),
        DeclareLaunchArgument("skills", default_value="true",
                              description="demo/t2/grip: start look_server + grasp_server here (false = on the robot)"),
        DeclareLaunchArgument("base_moves", default_value="rotate",
                              description="grasp_server: rotate (turn only, demo) | none | all"),
        DeclareLaunchArgument("record", default_value="true", description="demo/t2/grip: start demo_recorder"),
        DeclareLaunchArgument("sam3", default_value="false",
                              description="true = also start sam3_masker (SAM 3 masks when the bin is in view)"),
        DeclareLaunchArgument("sam3_model", default_value="~/pill_bottle_robot/sam3.pt"),
        OpaqueFunction(function=make_nodes),
    ])
