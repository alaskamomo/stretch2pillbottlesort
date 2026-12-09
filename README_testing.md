# Stretch 2 pill bottle: perception, bottle memory and component testing

```
testing/                         logging + summary + manual tester + bottle watcher (plain Python)
docs/github_tickets.txt          older tickets (T0, T1a, T1b, T2, T3a-T3d, T4)
docs/tickets/                    current tickets, short format: T3, T6-T13, T15-T19 (paste into GitHub issues)
training/                        Colab notebook for the orientation model (T17)
ros2_ws/src/bottle_tracking/     ROS 2 package
  bottle_tracking/
    yolo_detector_node.py        YOUR trained YOLOv8 model on the head camera -> /pill_bottle/detection
    bottle_memory_node.py        remembers the bottle in odom, so turning doesn't lose it
    head_tracker_node.py         keeps the head on the bottle while the base moves
    head_search_node.py          head sweep first, base turn only if needed
    approach_planner_node.py     moves the base so the arm is beside the bottle
    calibrate_arm.py             measures where the gripper really is (run once)
    fake_detector_node.py        fake bottle for testing without YOLO
    geometry.py                  base + arm planning math (unit tested)
    testers/                     T1a, T1b, T2, T3a-T3d
  config/params.yaml             all settings
  launch/bottle_tracking.launch.py
```

## One-time setup (robot and laptop)

```bash
pip3 install ultralytics "numpy<2"
find ~ -name "*.pt" 2>/dev/null
```

The second command finds your trained model (`best.pt`). Put its full path in `config/params.yaml` as `model_path`, or pass `model_path:=` to the launch file. Keep `numpy<2`, because NumPy 2 breaks ROS 2 Humble.

```bash
cd ~/ament_ws
colcon build --packages-select pill_bottle_interfaces pill_bottle_nodes bottle_tracking --symlink-install
source install/setup.bash
```

Rebuild after pulling this update, because it adds new programs.

## Every session

The camera driver stays on the robot. Prof. Martinson's `synchronized_throttle_node` republishes it, throttled, on
`/camera_throttled/...`, and YOLO runs on the **laptop**. Laptop setup: see `ros2_ws/README.md`, "One-time setup".
Charger: robot on = **square** mode, robot off = **circle**.

Robot (ssh):

```bash
ros2 launch pill_bottle_nodes robot.launch.py mode:=navigation skills:=false
```

Laptop, a terminal each, `source ~/ament_ws/install/setup.bash` in each:

```bash
ros2 launch bottle_tracking bottle_tracking.launch.py model_path:=~/pill_bottle_robot/final_pill_bottle.pt
python3 ~/stretch2pillbottlesort/testing/watch_bottle.py
```

Then, in another laptop terminal:

```bash
cd ~/stretch2pillbottlesort
P=$(ros2 pkg prefix bottle_tracking)/share/bottle_tracking/config/params.yaml
```

## Check the detector (first time)

```bash
ros2 run rqt_image_view rqt_image_view /pill_bottle/debug_image
```

Run it on the laptop (no `ssh -Y` needed now). The image should be **upright**, with a green box on the bottle (red means no depth there).

If the image is sideways, change `rotate_image` in params.yaml: `cw`, `ccw` or `none`. Use whichever matches how your training images looked. Restart the launch after changing it.

## Calibrate the arm (once, before T1)

```bash
ros2 run bottle_tracking calibrate_arm --ros-args -p write:=true
```

The arm and wrist will move, so clear the right side of the robot first. This saves the real gripper position into params.yaml. Also copy the gripper open/close values your current pick code uses into `gripper_open` and `gripper_closed`.

## Tests

| Test | Command |
|---|---|
| T1a find + plan (no motion) | `ros2 run bottle_tracking t1a_plan_tester --ros-args --params-file $P -p trials:=3` |
| T1b find + plan + drive + grab | `ros2 run bottle_tracking t1b_execute_tester --ros-args --params-file $P -p trials:=3` |
| T2 find every bottle + positions + pictures, the bin, bottles in/outside it | `ros2 run bottle_tracking t2_find_tester --ros-args --params-file $P -p trials:=5` (prints a live link; the bin needs the v9 model) |
| T3a live distance | `ros2 run bottle_tracking t3a_distance_tester --ros-args --params-file $P`, then view `/pill_bottle/live_view` |
| T3b watch while moving | `ros2 run bottle_tracking t3b_tracking_tester --ros-args --params-file $P -p trials:=3` |
| T3c remember after moving | `ros2 run bottle_tracking t3c_remember_tester --ros-args --params-file $P -p trials:=3` |
| T3d move if approved, then grip | `ros2 run bottle_tracking t3d_grip_tester --ros-args --params-file $P -p trials:=3` |
| T16 label reading | `ros2 run pill_bottle_nodes test_label` (stage:=label) |
| T17 orientation | `ros2 run pill_bottle_nodes test_orientation` (stage:=orientation). Bin trials (no grasping): bottles in the bin, type `b` + a letter per bottle (e.g. `bul`); it counts them and says each one's position |
| T6 detection range | `ros2 run pill_bottle_nodes test_range` (stage:=range, prints a live link, Enter records a spot); live view only: `live_view` |
| T11 / T12 / T13 / T18 | `test_bin_detection` / `test_bin_drop` / `test_obstacles` / `test_world` (pill_bottle_nodes) |
| T19a / T19b | `t19a_orientation_plan` (stage:=arm) / `t19b_orientation_grasp` (stage:=full) |
| T15 full run | `ros2 run pill_bottle_nodes demo_run` (stage:=full, lidar on). Ends with the bin check: drives up to the bin, counts the bottles in it; all there = backs up 0.30 m and stops, missing = finds and brings them, counts again (up to 3 times) |
| T4, T7, T9, T10 (by hand) | `python3 testing/run_manual_test.py T7` (any test ID) |
| Results | `python3 testing/summarize_results.py --session latest` (add `--markdown` for GitHub) |

Change the pause between trials with `-p pause_s:=30`.

Live camera in a browser: T2, T6 and `live_view` print a link like `http://10.0.11.20:8080` (Mac or phone on the same Wi-Fi). Aim the head from the keyboard with `python3 testing/head_keys.py` (w/s tilt, a/d pan, c center, q quit; the driver must be running). For training pictures use `python3 testing/capture_training_images.py`: it prints a live link, aims with w/a/s/d, takes a picture with space, and `f` toggles a free camera you can move by hand (uses the runstop, so the wrist and gripper go limp too).

Unit tests (no robot needed): `cd ros2_ws/src/bottle_tracking && python3 -m pytest test/ -v`
