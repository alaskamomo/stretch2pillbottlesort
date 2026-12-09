# Tickets (Dec 1 2026)

T0 (results tracking) + 9 tests: 4 component, 4 integration, 1 demo. Run them in this order.

The code is split into ROS 2 nodes (diagram: `docs/node_map.html`). The **robot** runs the hardware, the
throttled camera (`synchronized_throttle_node`, `/camera_throttled/...`), `motion_node`, `grasp_planner` and the skill
nodes `look_server`, `grasp_server`, `navigator` (actions). The **laptop** runs perception only: `bottle_detector`
(YOLO), `bottle_localizer`, `gripper_vision`, `orientation_classifier`, `label_reader`. Testers are clients and
run on either machine, except T3, which must run on the laptop. A component test checks one node or a small
group of nodes; an integration test checks several working together.

| Type | Ticket | What it checks | Nodes tested |
|---|---|---|---|
| Setup | T0 | Every trial logged; success rates and stats per test (stays open) | (logger) |
| Component | T3 | How far it sees the bottle, distance accuracy | YOLO model, `bottle_localizer` math |
| Component | T2 | Every bottle and the bin, bottles in / outside the bin | `bottle_detector`, `orientation_classifier` |
| Component | T1a | Orientation, grab choice and the whole plan (bin included), head only | `bottle_localizer`, `orientation_classifier`, grasp planning |
| Component | T16 | Reading the label at the head camera | `label_reader` (+ wrist moves) |
| Integration | T1b | Drive, grab for the orientation, check at the head camera, put back | `grasp_server`, `grasp_planner`, `motion_node`, `gripper_vision` |
| Integration | T18 | Remember bottles / bin / obstacles, go around, replan | `look_server`, `navigator`, lidar |
| Integration | T12 | Find the bin, drop the bottle in, count | `look_server`, `navigator`, `grasp_server` |
| Integration | T9 | One bottle, start to finish | all |
| Demo | T15 | Full run with 2 bottles | all |

Every robot test:
1. Charger: **square** mode while the robot is on (circle only when it's off).
2. Robot (ssh): `ros2 launch pill_bottle_nodes robot.launch.py` (`lidar:=false` if the test doesn't drive).
3. Laptop: `ros2 launch pill_bottle_nodes laptop.launch.py stage:=<stage in the ticket>`.
4. The tester, from a third terminal (robot or laptop).

First check after any setup change: `test_cameras` on the laptop (stage `cameras`): the throttled head camera
and the claw camera arrive at 1.5 Hz or more.

## Closed / merged
| Old | Now |
|---|---|
| T3a live distance, T6 detection range | T3 |
| T3b watch while moving, T3c remember after moving | T18 |
| T3d grip | T1b |
| T4 "nothing there" recovery | removed (the "bottle removed mid-drive" case is in T18) |
| T7 start positions / replanning | T18 |
| T8 claw vs head camera | closed: head camera chosen; label reading is T16 |
| T9 movement + gripper | pick part → T1b; T9 is now one bottle start to finish |
| T10 run recorder | part of T15 |
| T11 bin detection | T2 |
| T13 obstacles | T18 |
| T14 shake / empty check | dropped (stretch goal) |
| T17 orientation model | single bottle → T1a, bottles in the bin → T2 |
| T19a / T19b orientation grasp | T1a / T1b |

Results from the existing programs are still logged under their old IDs (T6, T11, T13, T19a, T19b …) until the
testers are renamed.
