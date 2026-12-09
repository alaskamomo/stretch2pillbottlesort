# T18: Navigation: remember bottles, bin and obstacles, go around, replan (integration)

Replaces: T18, T13 (obstacles), T7 (start positions, replanning), T3b (watch while moving), T3c (remember after moving).

## What this test does
Instead of a full map, the robot keeps a list of what it has seen and where (meters from where it started):
bottles (with orientation), the bin (with rim height) and obstacles (lidar circles). Seeing the same thing again
(within 15 cm, 35 cm for the bin) updates it instead of adding a duplicate. Saved as JSON + a map picture.

```mermaid
flowchart LR
    A[Look around:<br/>12 head pans + lidar] --> B[List:<br/>bottles, bin, obstacles]
    B --> C[Nearest bottle<br/>or the bin]
    C --> D{Straight line hits<br/>an obstacle?}
    D -- no --> E[Drive]
    D -- yes --> F[Up to 3 detour points] --> E
    E --> G[Look again,<br/>correct saved spot]
    G --> H[Status: seen / picked /<br/>in_bin / blocked / missing]
```

Before every drive `navigator` checks the lidar strip in front of the base; anything new → stop, add it, replan.
Nodes tested: `look_server` (look-arounds), `navigator` (paths, lidar check, `/pill_bottle/obstacles`); the list
itself lives in the tester (`world.py`).
Conditions:
- Look around: finds every bottle and the bin, no duplicates
- Drive 1 m out and back with two 180° turns: looks back at the saved spots
- Start spots: front, side, far corner, facing away
- Obstacles: one, two, no way around
- Bottle moved mid-drive (> 10 cm), bottle removed mid-drive

Run: robot `robot.launch.py` (lidar on); laptop `laptop.launch.py stage:=full`; then `ros2 run pill_bottle_nodes test_world`
(obstacle trials: `test_obstacles`, `-p target:=bin` for the bin).
Offline: `pytest test/test_world.py` (simulated room: drifting odometry, hidden bottles, lidar, 100 random rooms).

## Accepted results
- [ ] One look-around saves every bottle + the bin, no duplicates, positions within 10 cm
- [ ] After driving 2 m and turning 180°: saved spots within 10 cm; head finds the bottle again in ≤ 3 s
- [ ] Arm lined up within 3 cm from all 4 start spots, 4 of 5 trials
- [ ] Reaches a bottle behind 1 obstacle using a detour, 4 of 5, zero collisions
- [ ] No way around → marks the bottle "blocked", nothing moves
- [ ] Moved mid-drive → replans; removed → marks it missing and searches (doesn't drive to the old spot)
- [ ] Offline tests pass

## Possible issues
- Wheel slip makes saved spots drift; corrected on each approach
- Lidar only sees at its own height (low / overhanging things are missed)
- A bottle on a table can look like an obstacle to the lidar
- A bottle moved while the camera isn't looking isn't noticed until it looks back
- Narrow gaps: the robot's footprint plus the arm sticking out
- No `/scan` or `navigator` not running: it refuses to drive ("no /pill_bottle/obstacles")
