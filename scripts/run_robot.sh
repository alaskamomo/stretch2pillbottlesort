#!/usr/bin/env bash
# ON THE ROBOT. Starts robot.launch.py with the right settings for a kind of test.
#   ./run_robot.sh                  perception (default): head camera + throttle + motion; no claw, no lidar
#   ./run_robot.sh grasp            + claw camera + look_server / grasp_server (T1b, test_grasp, gripper tests)
#   ./run_robot.sh demo             the Friday demo + its tests (t2_count, grip tests, T1a, T1b): hardware, head
#                                   camera + throttle, claw camera, motion_node, grasp_planner (turn only). The skill
#                                   nodes run on the LAPTOP (./run_laptop.sh starts them) to save the robot's power
#   ./run_robot.sh t2               bottle_tracking T2 sweep: driver in navigation mode, no skill nodes
#   ./run_robot.sh full             everything (lidar on); base moves still paused
#   ./run_robot.sh grasp --check    first check the head camera (60 s) and pick the throttle that works
#                                   (synchronized_throttle if it runs, else ours); stop if the camera fails
#   ./run_robot.sh grasp -- head_camera:=low   anything after -- goes to robot.launch.py
# Ctrl+C stops it. Run ./run_laptop.sh on the laptop once this says the nodes are up.
source /opt/ros/humble/setup.bash
source ~/ament_ws/install/setup.bash
set -u        # after sourcing: the ROS setup scripts use unset variables

MODE="perception"; CHECK=0; EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --check) CHECK=1 ;;
    --) shift; EXTRA=("$@"); break ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) MODE="$1" ;;
  esac
  shift
done

case "$MODE" in
  perception) ARGS=(lidar:=false claw:=false skills:=false) ;;
  grasp)      ARGS=(lidar:=false) ;;
  demo)       ARGS=(lidar:=false skills:=false base_moves:=rotate) ;;
  t2)         ARGS=(mode:=navigation skills:=false lidar:=false claw:=false) ;;
  full)       ARGS=() ;;
  *) echo "Unknown mode '$MODE'. Use: perception | grasp | demo | t2 | full"; exit 1 ;;
esac

echo "Charger: SQUARE mode while the robot is on."
if [ "$CHECK" = 1 ]; then
  ros2 run pill_bottle_nodes check_camera || { echo "Camera check failed; not starting."; exit 1; }
fi
echo ">>> ros2 launch pill_bottle_nodes robot.launch.py ${ARGS[*]} ${EXTRA[*]}"
exec ros2 launch pill_bottle_nodes robot.launch.py "${ARGS[@]}" "${EXTRA[@]}"
