# Stretch 2 pill bottle sorter

Senior project at Lawrence Technological University: a Hello Robot **Stretch 2** that finds pill bottles, picks them up and
puts them in a bin. It looks around with its head camera, works out where each bottle and the bin are, grabs each bottle
with its claw, checks that the bottle is really in the claw, and drops it in the bin. Bottles already in the bin are left
alone.

Perception is a custom **YOLO v12** detector (`pill_bottle`, `cap`, `label`, `bin`) plus depth from the head camera.
**SAM 3** masks can be added for the moments where a box isn't precise enough (around the bin). All of it runs as ROS 2
Humble nodes in Python.

## Demo video

<a href="media/demo_video.mp4"><img src="media/demo_thumbnail.jpg" alt="Stretch 2 reaching for a pill bottle" width="270"></a>

[▶ Watch the demo video](media/demo_video.mp4) (4:36, no sound, clips sped up 1.5x)

1. **Early development (CAR Lab):** gripper movement only, no full-body motion, using color-based detection.
2. **YOLO identification and ROS 2:** the robot puts a pill bottle in the bin, then finds, picks up and puts down pill
   bottles using the YOLO detector.

## How it works

1. **Look:** the head sweeps left to right. YOLO finds the bottles and the bin, and depth turns each box into a 3D position
   (upright or knocked over, in or out of the bin).
2. **Plan:** for each bottle, the base turns so the arm faces it, and the grab is planned (lift, reach, wrist).
3. **Grab:** the claw opens and tilts slightly, reaches out above the table, comes down in front of the bottle and slides
   in so the bottle is in the middle of the claw. Up to 3 tries.
4. **Check:** the claw lifts, the base turns slightly away from the table, and the head camera checks the bottle is in the
   claw.
5. **Drop:** the robot turns to the bin, lifts the bottle over the rim and lets go, then looks in the bin to count.

## Node diagram

```mermaid
flowchart LR
    cam[Head camera<br/>color + depth] --> thr[camera_throttle]
    thr --> det[bottle_detector<br/>YOLO v12]
    thr --> sam[sam3_masker<br/>SAM 3]
    thr --> look[look_server]
    thr --> grasp[grasp_server]
    det -- detections --> look
    det -- detections --> grasp
    det -- detections --> sam
    look -. ask for masks .-> sam
    grasp -. ask for masks .-> sam
    sam -- masks --> look
    sam -- masks --> grasp
    grasp -- plan request --> plan[grasp_planner]
    look -- head moves --> motion[motion_node]
    grasp -- arm, base, claw --> motion
    demo[Demo / testers<br/>T1a, T1b, T2] -- look --> look
    demo -- pick, drop --> grasp
    demo --> rec[demo_recorder<br/>video of each run]
    demo --> acc[accuracy_node<br/>results log]
```

`sam3_masker` only runs when it's asked (dashed lines): when the bin is in view and a bottle's box overlaps it, before a
drop, and when counting the bin. Every other look uses YOLO boxes only. If SAM 3 isn't running, everything falls back to
the YOLO boxes.

## Results so far

### YOLO v12 detector

Tested on pictures neither model was trained on, at the robot's 0.25 confidence cutoff:

| Model | Robot head-camera pictures (13 bottles) | Older pictures (226 bottles) |
|---|---|---|
| v11 | 5/13 found (38%), 6 extra boxes | 214/226 (95%), 18 extra |
| **v12** | **12/13 found (92%), 1 extra box** | 211/226 (93%), 19 extra |

v12 added robot-camera pictures of knocked-over bottles and bottles in the bin.

### YOLO + SAM 3

YOLO's boxes are used as prompts for SAM 3, which outlines each object exactly (T4 GPU, robot head-camera pictures):

| | YOLO v12 | SAM 3 (YOLO boxes as prompts) |
|---|---|---|
| Time per picture | 14 ms | 2,031 ms |
| Masks returned | n/a | 554 of 554 boxes |

How much of each YOLO box is really the object: **bin 55.8%, pill bottle 59.8%, cap 58.6%, label 55.3%**. So about 40%
of the depth points taken from a box come from the table, the floor or another object. That's what made a bottle standing
in front of the bin look like it was inside it. With SAM 3 masks, the bin is measured from its own pixels only.

SAM 3 on its own with text prompts ("pill bottle", "clear plastic bin") found the bin every time (0.92–0.96 confidence)
but only 7 of 11 bottles, missing bottles seen through the clear bin and adding 2 false bins. YOLO found all 11. So
**YOLO finds the objects and SAM 3 outlines them**.

### Robot tests

| Test | What it checks | Result | Target |
|---|---|---|---|
| T1a | Find the bottles and bin, plan each grab (head only) | 42/68 (61.8%) | 95% |
| T1b | The demo: find, grab, bin, check | 6/11 runs (55%) | 90% |
| T2 | Count the bottles and the bin, in or out (head only) | 22/39 (56.4%) | 90% |

Demo runs in more detail: bin found 11/11 (100%), in-bin count right 10/11 (91%), bottles spotted 17/20 (85%), original
plan worked for 10 bottles, 0 grip failures. The most common failure was losing track of a bottle (3 runs).

These success rates fall below the targets largely because of hardware problems on the robot, not the perception models.
During testing, the head camera intermittently disconnected, the gripper camera was unreliable and was removed, and the
power cable caught on the base during turns. Each of these interrupted trials or reduced their accuracy. The detector's
offline results (above) are well above the robot's end-to-end rates, which points to the hardware as the main limit.

## Future work

- **More component testing:** break the pipeline into more ROS 2 nodes, each with its own tester, so every component can
  be measured on its own and failures can be traced to a single node.
- **SAM 3:** add more training and test pictures from the robot's camera, measure SAM 3's speed on the laptop, and make
  wider use of its masks for positioning bottles and the bin, including bottles seen through the clear bin.
- **Robot hardware:** resolve the head camera connection, the gripper camera and the power cable routing, which affected
  the current results, and then repeat the tests.

## Running it

On the robot:
```bash
~/stretch2pillbottlesort/scripts/run_robot.sh demo
source ~/ament_ws/install/setup.bash && ros2 service call /home_the_robot std_srvs/srv/Trigger
```

On the laptop (YOLO, the skill nodes and the testers):
```bash
~/stretch2pillbottlesort/scripts/run_laptop.sh demo          # or t1a, t2, friday (all demo tests)
SAM3=on ~/stretch2pillbottlesort/scripts/run_laptop.sh t2    # also start SAM 3 (needs ~/pill_bottle_robot/sam3.pt)
```

Results: `python3 testing/results_report.py` (latest format) or `python3 testing/summarize_results.py --markdown` (every
trial). Node diagram of what's running: `ros2 run pill_bottle_nodes node_graph`.

## Repository layout

| Folder | What's in it |
|---|---|
| `ros2_ws/src/pill_bottle_nodes` | All the ROS 2 nodes: detection, SAM 3 masks, looking, grasp planning, grabbing, the demo and testers |
| `ros2_ws/src/pill_bottle_interfaces` | Messages, services and actions |
| `models/` | YOLO weights (`final_pill_bottle_v12.pt` is the current one) |
| `scripts/` | `run_robot.sh` and `run_laptop.sh` |
| `testing/` | Results logging and reports |
| `training/` | Colab notebooks for training YOLO and the YOLO → SAM 3 test |
