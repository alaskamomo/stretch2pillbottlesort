#!/usr/bin/env bash
# ON THE LAPTOP. Runs one test, a list of tests, or a whole suite, back to back. For each test it starts the
# perception nodes that test needs (laptop.launch.py stage), runs the tester, then stops those nodes.
#   ./run_laptop.sh distance                 one test
#   ./run_laptop.sh cameras detector range   these, in order
#   ./run_laptop.sh perception               suite: cameras detector distance range bin orientation
#   ./run_laptop.sh grasping                 suite: gripper_vision gripper plan grasp t1b_orient
#   ./run_laptop.sh all                      perception, then grasping
#   ./run_laptop.sh friday                   suite for the demo: t2 grip grip_orient t1a t1b demo
#   ./run_laptop.sh demo                     just the demo (records a video of the run, logs the outcome)
#   ./run_laptop.sh --list                   show every test and the robot mode it needs
# Before each test it says which ./run_robot.sh mode the robot needs, then waits: Enter = run, s = skip, q = quit.
# Ctrl+C stops the current tester only; the run carries on to the next test.
# Models: MODEL=~/pill_bottle_robot/final_pill_bottle.pt  ORIENT_MODEL=~/pill_bottle_robot/orientation_cls.pt
# Demo tests (robot mode "demo") run the skill nodes HERE to save the robot's power. If that gives trouble over the
# network, SKILLS=robot ./run_laptop.sh friday   runs them on the robot instead (then use ./run_robot.sh grasp).
# SAM 3 masks (Dec 11): SAM3=on ./run_laptop.sh t2   also starts sam3_masker; the robot asks it for masks only when
# the bin is in view (before a drop, counting the bin, a bottle's box overlapping the bin's). Needs sam3.pt.
source /opt/ros/humble/setup.bash
source ~/ament_ws/install/setup.bash
set -u        # after sourcing: the ROS setup scripts use unset variables
MODEL="${MODEL:-$HOME/pill_bottle_robot/final_pill_bottle.pt}"
ORIENT_MODEL="${ORIENT_MODEL:-$HOME/pill_bottle_robot/orientation_cls.pt}"
LOGDIR="$HOME/pill_tests/run_logs/$(date +%Y%m%d_%H%M%S)"
WAIT_S="${WAIT_S:-8}"        # seconds for the nodes (YOLO) to load before the tester starts
SKILLS="${SKILLS:-laptop}"    # laptop | robot: where look_server / grasp_server run for the demo tests
SAM3="${SAM3:-off}"           # on = also start sam3_masker (SAM 3 masks when the bin is in view). SAM3=on ./run_laptop.sh t2
SAM3_MODEL="${SAM3_MODEL:-$HOME/pill_bottle_robot/sam3.pt}"

# name | ticket | robot mode | what to start (stage, or "bt" for bottle_tracking) | tester command
TESTS=(
  "cameras|setup|perception|cameras|ros2 run pill_bottle_nodes test_cameras"
  "detector|T3|perception|detector|ros2 run pill_bottle_nodes test_detector"
  "distance|T3|perception|distance|ros2 run pill_bottle_nodes test_distance"
  "range|T3|perception|range|ros2 run pill_bottle_nodes test_range --ros-args -p model_path:=$MODEL"
  "bin|T2|perception|bin|ros2 run pill_bottle_nodes test_bin_detection"
  "orientation|T2|perception|orientation|ros2 run pill_bottle_nodes test_orientation"
  "t2|T2|demo|t2|ros2 run pill_bottle_nodes t2_count"
  "t2_track|T2|t2|bt|ros2 run bottle_tracking t2_find_tester --ros-args --params-file BT_PARAMS -p trials:=5"
  "gripper_vision|T1b|grasp|gripper_vision|ros2 run pill_bottle_nodes test_gripper_vision"
  "gripper|T1b|grasp|gripper|ros2 run pill_bottle_nodes test_gripper"
  "plan|T1a|grasp|arm|ros2 run pill_bottle_nodes t19a_orientation_plan"
  "grasp|T1b|grasp|grasp|ros2 run pill_bottle_nodes test_grasp"
  "t1b_orient|T19b|grasp|full|ros2 run pill_bottle_nodes t19b_orientation_grasp"
  "grip|GRIP|demo|grip|ros2 run pill_bottle_nodes test_grip_see"
  "grip_orient|GRIP_ORIENT|demo|grip|ros2 run pill_bottle_nodes test_grip_orientation"
  "t1a|T1a|demo|demo|ros2 run pill_bottle_nodes t1a_plan"
  "t1b|T1b|demo|demo|ros2 run pill_bottle_nodes t1b_act"
  "demo|DEMO|demo|demo|ros2 run pill_bottle_nodes demo"
)
SUITE_perception="cameras detector distance range bin orientation"
SUITE_grasping="gripper_vision gripper plan grasp t1b_orient"
SUITE_friday="t2 grip grip_orient t1a t1b demo"
SUITE_all="$SUITE_perception $SUITE_grasping"

field() { echo "$1" | cut -d'|' -f"$2"; }
lookup() { for t in "${TESTS[@]}"; do [ "$(field "$t" 1)" = "$1" ] && { echo "$t"; return 0; }; done; return 1; }

if [ $# -eq 0 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then sed -n '2,18p' "$0"; exit 0; fi
if [ "$1" = "--list" ]; then
  printf "%-15s %-6s %-11s %s\n" TEST TICKET ROBOT_MODE TESTER
  for t in "${TESTS[@]}"; do printf "%-15s %-6s %-11s %s\n" "$(field "$t" 1)" "$(field "$t" 2)" "$(field "$t" 3)" "$(field "$t" 5)"; done
  exit 0
fi

NAMES=()
for a in "$@"; do
  var="SUITE_$a"
  if [ -n "${!var:-}" ]; then NAMES+=(${!var}); elif lookup "$a" >/dev/null; then NAMES+=("$a")
  else echo "Unknown test or suite '$a' (./run_laptop.sh --list)"; exit 1; fi
done

mkdir -p "$LOGDIR"
LAUNCH_PID=""
stop_nodes() {
  if [ -n "$LAUNCH_PID" ] && kill -0 "$LAUNCH_PID" 2>/dev/null; then
    kill -TERM -- "-$LAUNCH_PID" 2>/dev/null       # ros2 launch shuts its nodes down cleanly on TERM
    for _ in $(seq 1 20); do kill -0 "$LAUNCH_PID" 2>/dev/null || break; sleep 0.5; done
    kill -KILL -- "-$LAUNCH_PID" 2>/dev/null
  fi
  LAUNCH_PID=""
}
trap 'stop_nodes; exit 130' TERM
trap 'stop_nodes' EXIT

RESULTS=(); i=0; n=${#NAMES[@]}; last_mode=""
for name in "${NAMES[@]}"; do
  i=$((i + 1)); t="$(lookup "$name")"
  ticket="$(field "$t" 2)"; mode="$(field "$t" 3)"; stage="$(field "$t" 4)"; cmd="$(field "$t" 5)"
  echo; echo "================ [$i/$n] $name ($ticket) ================"
  if [ "$mode" = "demo" ] && [ "$SKILLS" = "robot" ]; then mode="grasp"; fi
  if [ "$mode" != "$last_mode" ]; then echo "Robot must be running:  ./run_robot.sh $mode"; fi
  if [ "$name" = "orientation" ] && [ ! -f "$ORIENT_MODEL" ]; then
    echo "No orientation model at $ORIENT_MODEL (set ORIENT_MODEL=...). Skipping."; RESULTS+=("$name|skipped (no model)"); continue
  fi
  [ "$name" = "cameras" ] && echo "(In perception mode the claw camera is off, so its line will fail; that's expected.)"
  read -r -p "Enter = run, s = skip, q = quit: " ans
  case "$ans" in q|Q) RESULTS+=("$name|not run (quit)"); break ;; s|S) RESULTS+=("$name|skipped"); continue ;; esac
  last_mode="$mode"

  log="$LOGDIR/$name.nodes.log"
  # Dec 11: no upright / knocked-over guessing in the demo (every bottle gets the normal grab).
  # DEMO_ORIENTATION=on ./run_laptop.sh demo  turns it back on. Other tests keep it.
  if [ "$name" = "demo" ]; then export PILL_ORIENTATION="${DEMO_ORIENTATION:-off}"; else export PILL_ORIENTATION=on; fi
  if [ "$stage" = "bt" ]; then
    setsid ros2 launch bottle_tracking bottle_tracking.launch.py model_path:="$MODEL" >"$log" 2>&1 &
    cmd="${cmd/BT_PARAMS/$(ros2 pkg prefix bottle_tracking)/share/bottle_tracking/config/params.yaml}"
  else
    extra=()
    case "$stage" in orientation|arm) [ -f "$ORIENT_MODEL" ] && extra=(orientation_model:="$ORIENT_MODEL") ;; esac
    case "$stage" in demo|grip|t2) [ "$SKILLS" = "robot" ] && extra+=(skills:=false) ;; esac
    [ "$SAM3" = "on" ] && extra+=(sam3:=true sam3_model:="$SAM3_MODEL")
    setsid ros2 launch pill_bottle_nodes laptop.launch.py stage:="$stage" "${extra[@]}" >"$log" 2>&1 &
  fi
  LAUNCH_PID=$!
  disown "$LAUNCH_PID" 2>/dev/null
  echo "Nodes starting (log: $log); waiting ${WAIT_S} s ..."
  sleep "$WAIT_S"
  if ! kill -0 "$LAUNCH_PID" 2>/dev/null; then
    echo "The nodes stopped right away. Last lines of the log:"; tail -15 "$log"
    RESULTS+=("$name|nodes failed to start"); LAUNCH_PID=""; continue
  fi

  echo ">>> $cmd"
  trap 'echo; echo "(tester stopped)"' INT
  bash -c "$cmd"; rc=$?
  trap - INT
  stop_nodes
  if [ $rc -eq 0 ]; then RESULTS+=("$name|finished"); else RESULTS+=("$name|exit code $rc"); fi
done

echo; echo "================ Summary ================"
for r in "${RESULTS[@]}"; do printf "  %-15s %s\n" "$(field "$r" 1)" "$(field "$r" 2)"; done
echo "Node logs: $LOGDIR"
echo; python3 "$HOME/stretch2pillbottlesort/testing/results_report.py" 2>/dev/null || true
echo "Results again any time: python3 ~/stretch2pillbottlesort/testing/results_report.py"
echo "Pass/fail per trial: python3 ~/stretch2pillbottlesort/testing/summarize_results.py --session latest"
echo "Accuracy table:      ~/stretch_test_results/accuracy.md   Videos: ~/pill_tests/videos/"
