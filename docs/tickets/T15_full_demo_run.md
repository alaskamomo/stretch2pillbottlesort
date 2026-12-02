# T15: Full demo run (demo test)

Includes the run recorder (old T10).

## What this test does
Run: robot `robot.launch.py` (lidar on); laptop `export GEMINI_API_KEY=...` then `laptop.launch.py stage:=full`;
then `ros2 run pill_bottle_nodes demo_run` with **2 bottles**:
1. You type how many bottles are out (2).
2. Looks around (head + lidar) and remembers the bottles, the bin and obstacles (T18); finds the bin first.
3. Nearest bottle: drives beside it around obstacles, grabs it for its orientation (T1b, up to 4 tries), checks
   it at the head camera, reads the label (T16).
4. Drives to the bin and drops it in (T12); looks around again; repeats.
5. Fewer found than you said: drives to lookout spots and looks again.
6. Bin check: drives up to the bin and counts. All there: backs up 0.30 m and stops. Missing: finds and brings
   them, counts again (up to 3 times). Never picks up a bottle already in the bin.
7. Prints and saves the report (bottles found / in the bin / missed, each label, orientation, obstacles,
   blocked / out of range), the list (JSON), a map and the run video in `~/pill_tests/run_<time>/`.

Conditions: 2 bottles on open floor, 2 bottles with an obstacle, mixed orientations (one upright, one lying).
Depends on: T1a, T1b, T2, T3, T9, T12, T16, T18

## Accepted results
- [ ] Both bottles in the bin, then stops on its own, in 3 of 5 runs
- [ ] Report matches what really happened (count, labels, orientation, misses)
- [ ] Video and map saved for every run; outside footage lines up with the start beep within 0.2 s

## Possible issues
- Any single stage failing stops the loop, so pass T9 first
- Already-binned bottles seen again and picked back up
- Battery runs low over a long run
- Recording slows the robot computer; lower the video fps if it does
- Wi-Fi drop: the laptop's perception stops getting frames, so looks and checks fail; stay close to the router
- Ctrl+C in `demo_run` cancels the current action; the arm stops where it is
