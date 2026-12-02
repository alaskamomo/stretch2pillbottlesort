# Old name, kept so the commands in the tickets still work. Same as laptop.launch.py (run it on the LAPTOP).
#   ros2 launch pill_bottle_nodes nodes.launch.py stage:=distance
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description():
    laptop = os.path.join(get_package_share_directory("pill_bottle_nodes"), "launch", "laptop.launch.py")
    return LaunchDescription([IncludeLaunchDescription(PythonLaunchDescriptionSource(laptop))])
