# T1a: Find the bottle and plan the whole job, bin included (component, head only)

Replaces: T1a, T19a, and the single-bottle part of T17.

## What this test does
Only the head moves. The base and the arm never move.

```mermaid
flowchart LR
    A[Head sweep:<br/>bottle + bin] --> B[Orientation:<br/>depth fit + model]
    B --> C[Pick the grab]
    C --> D[Plan: base moves,<br/>reach, grip spot]
    D --> E[Plan: lift, check<br/>at head camera]
    E --> F[Plan: drive to bin,<br/>clear rim, drop]
```

1. Head sweep finds the bottle and the bin.
2. Works out how the bottle is sitting: the depth fit and the orientation model (upright / lying), combined.
3. Picks the grab:

| Bottle | Grab | Where the claw closes |
|---|---|---|
| Upright | **Normal grab:** wrist straight, side grab | Low on the bottle (45 % of its height), bottle centered in the **middle of the claw** |
| Upright on the floor, too low for the normal grab | **Drop the claw:** wrist tilts down (~52°) | Bottle centered in the middle of the claw |
| Knocked over / lying / tilted | **Drop the claw:** drive beside it, turn so it runs along the arm, tilt down | **Middle of the bottle** (its center along its length) |
| Knocked over, up high (tilted claw can't reach) | Normal grab across it | Middle of the bottle |
| Too high or too far | "out of range", no grab | none |

"Middle of the claw" = the bottle's center sits halfway between the fingertips and the inside of the claw:
not pinched at the fingertips, not jammed against the back.

4. Prints the whole plan, step by step:
   - base turns / drives to put the arm beside the bottle
   - the grab: lift height, arm reach, wrist straight or tilted down, where the claw closes
   - lift, then hold it up to the head camera to check it
   - **bin:** where it is (or `bin not seen: search after the grab`), base moves to get beside it, lift so the
     bottle's bottom clears the rim by 8 cm, reach to the bin's center, open
5. You type the real orientation (`u` / `l` / `t`). It checks the orientation, the grab, and that every step is
   within the robot's reach.
6. Saves the camera view and a top-down drawing (bottle, bin, planned base path).

Nodes tested: `bottle_detector`, `bottle_localizer`, `orientation_classifier` (laptop) and the grasp-plan code.
Run: robot `robot.launch.py lidar:=false`; laptop
`laptop.launch.py stage:=arm orientation_model:=~/pill_bottle_robot/orientation_cls.pt`; then
`ros2 run pill_bottle_nodes t19a_orientation_plan`. Offline: `pytest test/test_orientation_grasp.py`.
Model training: `training/orientation_classifier_colab.ipynb`.

## Accepted results
- [ ] Orientation model validation accuracy ≥ 95 % in the notebook
- [ ] Orientation right in ≥ 90 % of 20 trials (upright, lying, tilted; floor, table, raised)
- [ ] Grab and grip spot match the table every time the orientation is right
- [ ] Plan includes the bin whenever the bin is in view; says "bin not seen" otherwise
- [ ] Offline tests pass

## Possible issues
- **Drop-claw numbers are estimates** (pitch -0.9 rad, wrist-to-claw 0.16 m). Check the planned grip height here
  before running T1b; adjust with `-p drop_min_z:=...`
- Lying bottle seen end-on looks like a circle to the model and the depth fit
- Bin behind the robot can't be seen without turning the base, so the plan says "search after the grab"
- Raised bottles get low confidence (retrained in v11; check)
- The orientation model file has to be on the laptop (`~/pill_bottle_robot/orientation_cls.pt`), not only the robot


## Update Dec 7: demo version (turn only)
Program: `ros2 run pill_bottle_nodes t1a_plan` (`./run_laptop.sh t1a`, robot `./run_robot.sh demo`). Logs as **T1a**.
- Enter how many bottles are out, and the bins (1, or 0 on purpose).
- Head sweep: each new bottle is printed as it's found, then the bin. Coordinates of the bin and every bottle are printed.
- Plan for each bottle, farthest from the bin first. Nothing moves but the head:
  - upright: turn X deg, then a **normal grab** (bottle in the middle of the claw)
  - knocked over: turn X deg, then **drop the claw** (claw raised a little above the bottle, wrist tilted down onto it)
  - out of the arm's reach after turning: "OUT OF RANGE: it would have moved up X m to grab it"
  - on the floor: the grab it would use, and whether it would need to back up ("would back up X m")
- SUCCESS = right number of bottles, the bin as expected, and you say the plans look right. Too few = NOT_FOUND;
  extra bottle or a bin when you said none = FALSE_POSITIVE.
