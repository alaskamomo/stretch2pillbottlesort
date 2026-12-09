# Friday demo checklist (turn-only, 2–3 bottles + 1 bin)

## Once, after pulling this version
Robot (ssh), and laptop (same commands):
```bash
cd ~/stretch2pillbottlesort && git pull
cd ~/ament_ws && colcon build && source install/setup.bash
```
Robot only, optional: install the fixed prof throttle (`ros2_ws/prof_synchronized_throttle_fix/README.md`).
Laptop: the YOLO model must be at `~/pill_bottle_robot/final_pill_bottle.pt` (copy `models/best_v11.pt` there if it isn't).

## Every time
1. Charger in **square** mode while the robot is on. Area clear, hand near the runstop.
2. Robot: `~/stretch2pillbottlesort/scripts/run_robot.sh demo --check` (camera check, then the robot nodes).
3. Laptop: `ros2 topic hz /camera_throttled/color/image_raw` shows about 2/s. If it shows nothing, check that
   ROS_DOMAIN_ID matches on both machines.
4. Laptop: `~/stretch2pillbottlesort/scripts/run_laptop.sh friday` for the tests, or `... demo` for just the demo.
5. Film it with a phone too. The robot's own video goes to `~/pill_tests/videos/`.
6. After the run: `~/stretch_test_results/accuracy.md` (accuracy), `~/pill_tests/DEMO_<time>/report.txt` (report),
   `ros2 run pill_bottle_nodes node_graph` (diagram).

## If something breaks
- Skill nodes act up over Wi-Fi: robot `run_robot.sh grasp`; laptop `SKILLS=robot ./run_laptop.sh demo`.
- Camera drops off USB: power-cycle, then `run_robot.sh demo --check` again.
- A bottle is out of reach: the robot says "would have moved up X m". Put the bottles within about 0.5 m of the
  robot's side.
