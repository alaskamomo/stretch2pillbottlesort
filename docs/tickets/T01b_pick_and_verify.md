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

1. Makes the T1a plan (bottle part) and asks before moving.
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
Run: `nodes.launch.py stage:=full` + `ros2 run pill_bottle_nodes t19b_orientation_grasp`.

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
