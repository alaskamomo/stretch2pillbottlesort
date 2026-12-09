# T1b: Pick up the bottle for its orientation, check it, put it back (integration)

Replaces: T1b, T3d, T9 (movement + gripper), T19b.

## What this test does
```mermaid
flowchart LR
    A[T1a plan] --> B[Drive / turn base]
    B --> C[Look again,<br/>fix the plan]
    C --> D[Grab:<br/>normal / drop the claw]
    D --> E{Held?}
    E -- yes --> F[Hold at head camera:<br/>bottle seen?] --> G[Put back]
    E -- no --> H[Detect again,<br/>retry] --> C
```

1. Makes the T1a plan (bottle part) and asks once before carrying it out. Steps 2–8 are done by `grasp_server`
   (its `/pill_bottle/pick` action); the tester prints each step as it happens. Ctrl+C cancels the grab.
2. Pulls the arm in, raises the lift above table height, turns / drives the base. The bottle's spot is saved, so
   losing sight of it while turning is fine.
3. Looks at the saved spot again up close and fixes the plan.
4. Grabs with the grab from the T1a table:
   - **normal grab:** bottle centered in the **middle of the claw**, low on the bottle
   - **knocked over:** claw closes around the **middle of the bottle**
5. Lifts and holds 5 s. Motor effort says HELD or MISSED.
6. Holds it up to the head camera (after a drop-claw grab the wrist levels first). The detector must see the
   bottle in the claw.
7. Missed: detects the bottle again and retries, up to 3 more tries (4 total), then reports and stows the arm.
8. Puts the bottle back where it was.

Conditions: upright on the table, upright on the floor, lying on the floor, grab fails once (pull the bottle away
during the grab), empty claw (the check must fail).
Nodes tested: `grasp_server`, `grasp_planner`, `motion_node` (robot), `gripper_vision`, `bottle_localizer` (laptop).
Run: robot `robot.launch.py`; laptop `laptop.launch.py stage:=full`; then
`ros2 run pill_bottle_nodes t19b_orientation_grasp`. One grab with no retries, for tuning: `test_grasp`
(stage `grasp`). Grip settings change on the running node: `ros2 param set /grasp_server gripper_squeeze -0.03`.

## Accepted results
- [ ] HELD: upright (normal grab) 4 of 5, lying (drop the claw) 3 of 5, upright on the floor 3 of 5
- [ ] Normal grab: bottle sits in the middle of the claw. Knocked over: claw is around the middle of the bottle
- [ ] Head-camera check confirms the bottle in ≤ 5 s, and fails with an empty claw
- [ ] Missed grab: retries, stops after 4 tries total, reports and stows
- [ ] No collisions; the claw never hits the floor

## Possible issues
- Run T1a first: wrong orientation means the wrong grab
- Leveling the wrist while holding can loosen the grip (watch the HELD check)
- Grip is judged by motor effort; an empty or soft bottle may read as MISSED
- Retries can drift the base farther from the bottle each time
- A lying bottle pointing straight at the robot needs a big base turn to line up
- Wi-Fi drop: the claw-camera refine and the head-camera check get no new frames; they fall back / fail the check


## Update Dec 7: demo version (turn only)
Program: `ros2 run pill_bottle_nodes t1b_act` (`./run_laptop.sh t1b`). Logs as **T1b**. It runs T1a, then for each
bottle (farthest from the bin first):
1. Pick it up: max 3 grabs, base turns only.
2. Hold it up so the head camera can check it's in the claw.
3. Drop it in the bin, then look in the bin to check it landed there.
4. If a bottle isn't where it was: look around, find where it went, replan, try again.
It ends with a head-camera count of the bin and reports every missed bottle and why.
SUCCESS = every bottle in the bin and the camera count agrees.
Gripper tests (same robot setup): `test_grip_see` (GRIP: does it see the bottle? then grab it) and
`test_grip_orientation` (GRIP_ORIENT: upright or knocked over → normal grab or drop the claw → grab). A "none"
trial with no bottle out on purpose is a SUCCESS when it says it sees none.
