# pill_bottle_cpp (opt-in)

`rgbd_throttle`: the head camera throttle in C++ (same topics as `camera_throttle` and
`synchronized_throttle_node`). It's switched OFF by the `COLCON_IGNORE` file so a build problem can't break the
rest of the workspace before the demo. To try it on the robot:

    cd ~/stretch2pillbottlesort/ros2_ws/src/pill_bottle_cpp && rm COLCON_IGNORE
    ln -s ~/stretch2pillbottlesort/ros2_ws/src/pill_bottle_cpp ~/ament_ws/src/pill_bottle_cpp   # like the others
    cd ~/ament_ws && colcon build --packages-select pill_bottle_cpp && source install/setup.bash
    ros2 run pill_bottle_nodes check_camera      # now tries synchronized_throttle -> cpp -> ours, saves the first that works

If it doesn't build, put the file back (`touch COLCON_IGNORE`); the Python `camera_throttle` keeps working.
