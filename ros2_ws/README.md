# Pill bottle nodes (ROS 2 Humble, Stretch 2 + laptop)

The demo is built the ROS 2 way: **every job is its own node, and nodes only talk through topics, services and
actions.** Any node can be started, tested or restarted on its own, and on either machine.
Diagram: `docs/node_map.html`.

- **Robot**: the hardware, the throttled camera, `motion_node`, `grasp_planner`, and three **skill nodes** that
  offer actions: `look_server`, `grasp_server`, `navigator`.
- **Laptop**: **perception only** (YOLO, depth to x/y/z, claw vision, orientation, label OCR). It reads the
  throttled camera topics from Prof. Martinson's `synchronized_throttle` (`rgbd_synchronizer`, `/camera_throttled/...`).
- **Mission / testers** (`demo_run`, `task_manager`, `test_*`): action clients. They decide what to do next and ask
  the skill nodes to do it. Run them on the robot (ssh) or the laptop; they work the same.

## Packages

| Package | What it holds |
| --- | --- |
| `pill_bottle_interfaces` | Messages (`Detection(s)`, `BottleState`, `GripperView`, `SeenObject`, `Circle`, `Obstacles`), services (`PlanGrasp`, `MoveJoints`, `ReadLabelImage`), actions (`Look`, `CountBin`, `PickBottle`, `DropInBin`, `DriveTo`, `MoveBase`) |
| `pill_bottle_nodes` | The nodes, the mission, the testers, and `robot.launch.py` / `laptop.launch.py` |
| `bottle_tracking` | T1–T3 testers (detector with memory, head tracking, head search, approach planner) |

## Nodes

| Where | Node | Kind | Interface |
| --- | --- | --- | --- |
| robot | Stretch driver, D435i, lidar | hardware (Hello Robot) | `/joint_states`, tf, `/camera/...`, `/scan` |
| robot | `rgbd_synchronizer` | camera throttle (Prof. Martinson) | republishes matched color + depth + camera_info on `/camera_throttled/...` |
| robot | `gripper_camera` | hardware | `/gripper_camera/image_raw` (3 Hz) |
| robot | `motion_node` | control | service `/pill_bottle/move_joints` (only node that moves the robot) |
| robot | `grasp_planner` | control | service `/pill_bottle/plan_grasp` (never moves) |
| robot | **`look_server`** | skill | actions `/pill_bottle/look`, `/pill_bottle/count_bin` |
| robot | **`grasp_server`** | skill | actions `/pill_bottle/pick`, `/pill_bottle/drop` |
| robot | **`navigator`** | skill | actions `/pill_bottle/drive_to`, `/pill_bottle/move_base`; topic `/pill_bottle/obstacles` |
| laptop | `bottle_detector` | perception (YOLO) | `/camera_throttled/color` → `/pill_bottle/detections`, `/pill_bottle/debug_image` |
| laptop | `bottle_localizer` | perception | detections + throttled depth + tf → `/pill_bottle/state` |
| laptop | `gripper_vision` | perception | claw image → `/pill_bottle/gripper_view` |
| laptop | `orientation_classifier` | perception (T17) | → `/pill_bottle/orientation_vision` |
| laptop | **`label_reader`** | perception (Gemini/EasyOCR) | service `/pill_bottle/read_label_image` (the laptop has internet; the robot doesn't) |
| either | `demo_run`, `task_manager`, testers | clients | call the actions and services above |

Why actions for the skills: picking up a bottle or driving around an obstacle takes seconds to minutes. An action
streams what it's doing (you see each step in the client's terminal) and can be canceled (Ctrl+C in the client
cancels the goal). A service would just block.

The skill nodes keep the code that was already tested: `grasp.py`, `grasp_skill.py`, `label_steps.py`,
`world.py`, `mission.py` (the navigator runs `Mission.drive_to`), `world_robot.py`. The mission and testers no
longer import that code to move the robot; they go through `action_io.ActionIO`.

Grasp settings are now `grasp_server` parameters, so a change needs no restart:
`ros2 param set /grasp_server gripper_squeeze -0.03`.

## Paused for now (Dec 2026)

Base movement and label reading are switched off but kept: `robot.launch.py` doesn't start `navigator`,
`grasp_server` won't turn or drive the base (a bottle out of reach is reported), and `read_label` defaults to
false. Turn them back on with `robot.launch.py base_moves:=true` and `-p read_label:=true` (+ laptop stage `label`).

## Camera topics

All in `pill_bottle_nodes/topics.py`. Check the real names once on the robot: `ros2 topic list | grep throttled`.
The code expects `/camera_throttled/color/image_raw`, `/camera_throttled/aligned_depth_to_color/image_raw` and
`/camera_throttled/color/camera_info`. If yours differ, edit `topics.py` (and `bottle_tracking/config/params.yaml`),
or `export PILL_HEAD_NS=/other_namespace` if only the namespace differs.

Camera subscriptions are best effort, so they connect to any publisher. If
`ros2 topic info -v /camera_throttled/color/image_raw` shows a RELIABLE publisher and frames get lost over Wi-Fi,
`export PILL_IMAGE_QOS=reliable` on the laptop. Don't open the full-rate `/camera/...` topics from the laptop
(rqt, `ros2 topic echo`): that pulls the raw stream over Wi-Fi.

## Charging

Robot ON: charger mode lined up with the **square**. Robot OFF: the **circle**. The wrong mode caused power
problems that looked like camera failures.

## One-time setup

**Both machines**: ROS 2 Humble (the robot runs Humble; the laptop must match), the same `ROS_DOMAIN_ID`, on the same network:

```bash
echo 'export ROS_DOMAIN_ID=7' >> ~/.bashrc            # any number 0-101, the same on both
echo 'export ROS_LOCALHOST_ONLY=0' >> ~/.bashrc
```

If the laptop's `ros2 topic list` doesn't show `/camera_throttled/...` while the robot runs, multicast is blocked.
Use a discovery server: on the robot `fastdds discovery --server-id 0`, then on both machines
`export ROS_DISCOVERY_SERVER=<robot ip>:11811` and `ros2 daemon stop`.

**Robot** (packages are symlinks into the repo clone; rebuild after updating, the interfaces changed):

```bash
cd ~/ament_ws && colcon build --packages-select pill_bottle_interfaces pill_bottle_nodes bottle_tracking
source install/setup.bash
```

**Laptop** (Ubuntu 22.04 + ROS 2 Humble):

```bash
git clone https://github.com/alaskamomo/stretch2pillbottlesort ~/stretch2pillbottlesort
mkdir -p ~/ament_ws/src && cd ~/ament_ws/src && ln -s ~/stretch2pillbottlesort/ros2_ws/src/* .
scp -r hello-robot@stretch-re2-2065.local:~/pill_bottle_robot ~/      # detect_bottles.py, gripper_cam.py, models
pip3 install ultralytics google-genai easyocr "numpy<2"
cd ~/ament_ws && colcon build --packages-select pill_bottle_interfaces pill_bottle_nodes bottle_tracking
source install/setup.bash
echo 'export GEMINI_API_KEY=...' >> ~/.bashrc       # never commit the key
```

## Run a tester

```bash
# ROBOT (ssh): hardware, throttled camera, motion, planner, skill nodes
ros2 launch pill_bottle_nodes robot.launch.py              # lidar:=false / skills:=false if not needed

# LAPTOP: only the perception nodes this test needs
ros2 launch pill_bottle_nodes laptop.launch.py stage:=distance

# ROBOT (another ssh) or LAPTOP: the tester
ros2 run pill_bottle_nodes test_distance
```

`nodes.launch.py` is the old name for `laptop.launch.py` and still works. Two testers must run on the laptop
because they run YOLO themselves: `test_range` / `live_view` (T3/T6, comparing YOLO input sizes).
For the T1–T3 `bottle_tracking` testers: robot `robot.launch.py mode:=navigation skills:=false`, laptop
`ros2 launch bottle_tracking bottle_tracking.launch.py`.

Check a skill node on its own, e.g. look straight ahead:
`ros2 action send_goal /pill_bottle/look pill_bottle_interfaces/action/Look "{pan: 0.0}" --feedback`

Run them in this order. Each one assumes the ones above it pass, so the first one that fails points to the
component at fault. There is one tester per node, plus two for the grasp.

| Tester | Tests node | `stage:=` | Moves? | Pass when |
| --- | --- | --- | --- | --- |
| `test_cameras` | throttled head camera + claw camera (run it on the laptop) | `cameras` | no | Head color/depth and claw arrive at 1.5 Hz or more, depth aligned, `~/pill_tests/head_upright.jpg` upright |
| `test_detector` | `bottle_detector` | `detector` | no | Bottle found in 9 of 10 frames at confidence 0.4 or more |
| `test_distance` | `bottle_localizer` | `distance` | no | x, y, z steady within 1 cm and within 2 cm of a tape measure (up to 1 m) |
| `test_gripper_vision` | `gripper_vision` | `gripper_vision` | no | Bottle seen in 15 of 20 readings; offset follows the bottle |
| `test_planner` | `grasp_planner` | `planner` | no | Reach targets inside limits, or a sensible base turn or drive |
| `test_motion` | `motion_node` | `motion` | a little | Unsafe goal refused; every joint arrives within tolerance (lift/arm 1 cm, wrist/head 0.05 rad) |
| `test_gripper` | the claw | `gripper` | claw only | Effort on the bottle clearly above empty; still holding after 8 s with at least half the closing effort |
| `test_arm` | approach only | `arm` | arm | Claw stops 10 cm (±2 cm) from the bottle, at least 3.5 cm above the table |
| `test_base` | base moves | `base` | base | 60° turn within ±5°, 0.20 m drive within ±3 cm |
| `test_grasp` | `grasp_server` (one grab, no retries) | `grasp` | arm | Result is HELD; logged to `~/pill_tests/grasp_log.jsonl` on the robot |
| `test_task` | `look_server` + `grasp_server` (plan only) | `full` | head | Finds the bottle and prints a reach plan (dry run) |
| `test_orientation` | `orientation_classifier` + localizer (T17) | `orientation` | no | Combined orientation matches the real one in 9 of 10 |
| `test_label` | label reading (T16) | `label` (`full` for `mode:=grasped`) | wrist, lift | Drug + strength right, or UNREADABLE (never wrong) |
| `test_range` / `live_view` | detection range, YOLO 640 vs 1280 (T6) | `range` | head | Live link + "pill bottle i/N at x, y, z"; Enter records a spot; prints the max reliable distance per height |
| `test_bin_detection` | bin class in the detector (T11) | `bin` | head | Bin in 9 of 10 frames, never called a bottle |
| `test_bin_drop` | find the bin, drive there, drop (T12) | `full` + lidar | base, arm | Bottle in the bin, no collision |
| `test_obstacles` | drive around obstacles (T13) | `full` + lidar | base | Arrives, no collision; "no way" when boxed in |
| `test_world` | remember bottles, bin, obstacles (T18) | `full` + lidar | base | No duplicates, spots within 10 cm |
| `t19a_orientation_plan` / `t19b_orientation_grasp` | grip plan per orientation (T19) | `arm` / `full` | head / base, arm | Plan fits the orientation; HELD |
| `demo_run` | the full run (T15) | `full` + lidar | everything | All bottles in the bin + report |

## Fixing the gripper (this week)

The grasp lives in one node, `grasp_server` (`grasp.py`, `grasp_skill.py`). `test_grasp`, `task_manager`,
T19b and `demo_run` all call its `/pill_bottle/pick` action, so a fix found in testing carries over to the full run. After closing, it lifts 5 cm and watches the finger for 3 s. Every
attempt ends as one of four results:

| Result | Meaning | What to change first |
| --- | --- | --- |
| HELD | Grip is good | Nothing; move on to `task_manager -p stop_after:=verify` |
| SLIPPING | Grip effort sagged below half while lifted | Harder squeeze `ros2 param set /grasp_server gripper_squeeze -0.03`, deeper grasp `ros2 param set /grasp_planner grasp_depth 0.06` |
| DROPPED | Grip effort fell to the empty level while lifting | Look at the claw image: bottle near the end caps means a bigger `grasp_depth`; wrong height means check `test_distance` z |
| MISSED | Closed on nothing | Look at the claw image: off to one side means `gripcam_sign` or `test_gripper_vision`; stopped short means a bigger `grasp_depth` |

The claw grabs with the **middle of the fingers**, not the end caps: the arm reaches `grasp_depth` past
`link_grasp_center` (the point between the end caps), with the claw opened wide so it clears the bottle.

The grip is judged by the gripper motor's **effort**, not the finger position. Stretch's fingers are flexible
and bend around the bottle, so the finger position reads the same empty or holding (-0.028 rad both times on
our robot). The effort is what changes: about 0.1 empty and 6.6 on the bottle.

Workflow:

1. `test_gripper` (stage `gripper`) first. It prints the right `grip_effort_min` for your claw and shows
   whether the squeeze can hold the bottle at all, with no arm motion.
2. `test_grasp` (stage `grasp`) with the bottle upright on the table, 5 or more times. Each run saves the claw
   image from just before closing to `~/pill_tests/`.
3. Change one setting at a time on the running node, for example `ros2 param set /grasp_server gripper_squeeze -0.03`.
4. On the robot, `ros2 run pill_bottle_nodes grasp_report` shows the HELD, SLIPPING, DROPPED and MISSED counts for each setting.
5. When HELD is consistent, run `task_manager --ros-args -p stop_after:=grasp`, then `stop_after:=verify`, then
   the full run.

`motion_node` now returns as soon as the fingers stop on the bottle (`gripper_stall_s` 0.6 s), instead of
waiting out the driver's 10 s timeout. The driver keeps squeezing after that.

Full run: `stage:=full`, then `ros2 run pill_bottle_nodes task_manager`.
Add `--ros-args -p dry_run:=true` to find and plan without moving.

To see what the cameras see, on the laptop: `ros2 run rqt_image_view rqt_image_view /pill_bottle/debug_image`
(or `/pill_bottle/gripper_debug_image`).

## Label reading (T16) and orientation model (T17)

Tickets with the state machine and test plans: `docs/tickets/T16_label_reading.md`, `docs/tickets/T17_orientation_model.md`.

```bash
pip3 install google-genai easyocr "numpy<2"         # then check numpy is still 1.x
echo 'export GEMINI_API_KEY=...' >> ~/.bashrc         # never commit the key; without it EasyOCR is used
```

- `task_manager` reads the label after verifying (`-p read_label:=false` to skip). It turns the wrist, then moves the
  lift, then regrasps once, then reports UNREADABLE. It never guesses. Each view's flattened image is saved to
  `~/pill_tests/label_*.jpg`.
- Check saved pictures without the robot:
  `python3 -m pill_bottle_nodes.label_reading ~/pill_tests/label_*.jpg --compare --expected-drug X --expected-strength 200MG`
- Orientation model: train with `training/orientation_classifier_colab.ipynb`, then add
  `orientation_model:=/path/orientation_cls.pt` to any `laptop.launch.py` stage that runs the localizer.

## Full run, obstacles and range (T6, T11–T13, T15, T18, T19)

- `robot.launch.py` now also starts the lidar (`/scan`, `lidar:=false` to skip) and publishes odom -> base_link.
- The mission logic (look around, remember, drive around obstacles, fetch, drop, report) is in `mission.py` and
  `world.py` with no ROS in them; `world_robot.py` connects it to the robot. `pytest test/` runs the same code
  in a simulated room (`test_world.py`), including 100 random rooms.
- Every run/trial saves a JSON list and a map picture in `~/pill_tests/`; `demo_run` saves `report.txt` too.
- Testers that move the base ask before every move (`-p confirm:=false` to stop asking). Hand on the runstop.

## Settings worth knowing

- `bottle_detector`: `rotate` (`cw`, the same as `ROTATE` in `full_run.py`) and `conf`.
- `bottle_localizer`: `min_conf` 0.4, `bottle_radius`, and the upright/lying angle thresholds.
- `grasp_planner`: `bottle_length`, `pregrasp_gap` 0.10, `safe_clearance` 0.12, `max_drive` 0.5.
- `grasp_planner`: `grasp_depth` 0.05, how far past the end caps the claw reaches so the bottle sits in the
  middle of the fingers. Measure it on your claw: from the end caps to the middle of the finger pads.
  Change it while running with `ros2 param set /grasp_planner grasp_depth 0.06`.
- `grasp_server` (`ros2 param set /grasp_server ...`): `gripper_open` 0.10, `gripper_squeeze` -0.01, `grip_effort_min` 3.0,
  `effort_drop_frac` 0.5, `lift_test` 0.05, `gripcam_sign` 1.0, `pick_attempts` 3, `hold_seconds` 8.
- `task_manager`: `search_pans`, `max_attempts` 4, `stop_after` (find, plan, grasp, verify), `read_label`,
  `confirm` (ask before each action that moves the robot).

Change any of these with `--ros-args -p name:=value`.

## Unit tests (no robot needed)

```bash
cd ros2_ws/src/pill_bottle_nodes && python3 -m pytest test/
```

These cover the head-image rotation mapping, depth-to-3D conversion, upright/tilted/lying classification,
grasp planning, head aiming, and how a grasp is judged held, slipping, dropped or missed.
