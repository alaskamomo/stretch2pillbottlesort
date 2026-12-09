# T12: Find the bin, drive to it and drop the bottle in (integration)

## What this test does
You put a bottle in the claw. It asks before each action that moves the robot (`-p confirm:=false` to stop
asking). Nodes tested: `look_server` (find + count), `navigator` (drive around obstacles), `grasp_server` (drop).
1. Looks around for the bin (head sweep; drives to lookout spots if it isn't in view).
2. Drives beside it, around obstacles, and turns so the arm faces it.
3. Lifts so the bottle's bottom is 8 cm over the rim, reaches to the bin's center, opens, pulls back.
4. Looks into the bin and counts the bottles in it.
5. Remembers the bin, so the next bottle skips the search.

Conditions: bin in view, bin behind the robot, remembered (second bottle). Saves a map of each trial.
Run: robot `robot.launch.py` (lidar on); laptop `laptop.launch.py stage:=full`; then
`ros2 run pill_bottle_nodes test_bin_drop`.

## Accepted results
- [ ] Bottle ends up in the bin in 4 of 5 trials, no collision
- [ ] Count after the drop is right in 4 of 5 trials
- [ ] Second bottle goes to the remembered bin spot without a full search

## Possible issues
- The held bottle may block the camera's view of the bin
- Bin rim height vs. lift range: the bottle must clear the rim
- Bottle bounces out if dropped from too high
- The bin may be marked as an obstacle; it must be allowed as the target
