# T9: One bottle, start to finish (integration)

Replaces: the old T9 (movement + gripper; the pick part is now T1b).

## What this test does
The full chain with one bottle, so a failure points at one stage before trying the full demo.
Look around → drive to the bottle → pick (T1b) → check at head camera → read the label (T16) → drive to the bin →
drop it in (T12) → count the bin → report

1. Put out 1 bottle and the bin. Run `demo_run` and type `1`.
2. It logs pass/fail and time for every stage, and saves the report, the list (JSON) and a map.

Conditions: upright on the table, lying on the floor, bottle behind an obstacle, label facing away.
Run: `robot.launch.py` (lidar on) + `nodes.launch.py stage:=full`, then `ros2 run pill_bottle_nodes demo_run`.

## Accepted results
- [ ] Bottle ends up in the bin with no collision in 4 of 5 runs
- [ ] Every stage's pass/fail and time is logged
- [ ] Report matches what happened (orientation, label text or UNREADABLE, in the bin)
- [ ] Unreadable label: the bottle is still binned and reported UNREADABLE (never a wrong label)

## Possible issues
- One flaky stage fails the whole run; the per-stage log says which
- The bottle in the claw can block the head camera's view of the bin
- Battery: charge between runs
