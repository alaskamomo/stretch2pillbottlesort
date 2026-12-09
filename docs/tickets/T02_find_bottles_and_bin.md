# T2: Find every bottle and the bin, count what's in the bin (component)

Replaces: T2, T11, and the bin part of T17.

## What this test does
Head only; the base never moves.
1. Put out 1–2 bottles (floor, table, raised) and the bin. In some trials put bottles in the bin.
2. Head sweep. Prints a live camera link (`http://<ip of the machine running the tester>:8080`).
3. Lists every bottle: x, y, z, distance, confidence. Low-confidence sightings are listed separately with the
   reason. Saves a picture of every view with the boxes drawn.
4. Bin: position and distance, and each bottle marked IN THE BIN or outside:
   `Pill bottles in the bin: 2 | outside the bin: 1`
5. Bottles in the bin: how each one is sitting (orientation model only; depth through the clear bin isn't
   reliable). Type `b` + one letter per bottle (`bul` = one upright + one lying, `b0` = empty):
   `truth: 2 in the bin (1 upright, 1 lying) | robot: 2 in the bin (1 upright, 1 lying) -> SUCCESS`
6. Bin range: bin at 0.5 / 1 / 1.5 / 2 m (and no bin), 10 frames each.

Nodes tested: `bottle_detector`, `orientation_classifier` (laptop).
Run:
- T2 sweep: robot `robot.launch.py mode:=navigation skills:=false`; laptop
  `ros2 launch bottle_tracking bottle_tracking.launch.py`; then
  `ros2 run bottle_tracking t2_find_tester --ros-args --params-file $P -p trials:=5`
- Bin range: robot `robot.launch.py`; laptop `laptop.launch.py stage:=bin`; then `ros2 run pill_bottle_nodes test_bin_detection`
- Bin orientation: laptop `laptop.launch.py stage:=orientation orientation_model:=~/pill_bottle_robot/orientation_cls.pt`;
  then `ros2 run pill_bottle_nodes test_orientation` (`b` trials)
Needs the v11 detector (classes: pill_bottle, cap, label, bin).

## Results so far (Nov 23, Colab val set, v11)
Bin found 72/72, never where there is none. In/out counts both right 66/72 (92 %); the misses were bottle
detections (touching bottles merged, a far bottle), not bin errors.

## Accepted results
- [x] Val pictures: bin found every time, never where there is none; in/out right in ≥ 90 %
- [ ] Finds exactly the bottles that are out (no extras) in 4 of 5 trials, at every height
- [ ] Bin found in 9 of 10 frames at 0.5–2 m, nothing when there's no bin, never boxed as a bottle
- [ ] In/out counts right in 4 of 5 trials
- [ ] Bottles in the bin: count and orientation right in 8 of 10 (both upright, both lying, one of each,
      touching, empty)
- [ ] Orientation model accuracy on bin crops ≥ 90 % in the notebook

## Possible issues
- Head camera dropping out was a charger-mode power problem: use **square** mode while the robot is on
- Throttled camera sends fewer frames a second, so a sweep takes a little longer per pan
- Touching bottles merge into one box, so the count is one short (more training pictures, v12)
- Bin farther than ~2 m: bottles inside are too small to detect
- `bin_radius_m` must match the bin (half its width)
- Other boxes or containers in the room may look like the bin


## Update Dec 7: new T2 program
`ros2 run pill_bottle_nodes t2_count` (`./run_laptop.sh t2`; the old bottle_tracking one is `t2_track`). Logs as **T2**.
Before each trial, enter how many bottles are out and how many bins (1 unless you took it away on purpose). It
sweeps the head pan by pan, notes each bottle as it finds it, keeps going all the way round (to catch extra or false
bottles), then the bin, and prints all the coordinates. SUCCESS = count matches and the bin is as expected. No bin out
on purpose and none reported is a SUCCESS. Too few = NOT_FOUND; extra = FALSE_POSITIVE.
