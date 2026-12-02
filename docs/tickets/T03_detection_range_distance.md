# T3: Detection range and distance (component)

Replaces: T3 (T3a live distance) and T6. T3b/T3c moved to T18, T3d moved to T1b.

## What this test does
Finds how far away the head camera + YOLO can see the bottle, why it misses past that, and how accurate the
distance is.
1. Prints a live camera link (`http://<laptop ip>:8080`, or `localhost:8080` on the laptop), then every second:
   `pill bottle 1/2 detected at x=1.20 y=-0.31 z=0.02 m | 1.24 m away | conf 0.83`
   (base frame: x forward, y left, z up). Low-confidence boxes are listed too, with the reason.
2. Move the bottle anywhere (floor, table, raised). Aim the head with `python3 testing/head_keys.py`.
3. **Enter** records the spot: 10 frames at YOLO 640 and 10 at 1280 → seen %, confidence, box size, depth pixels,
   fps, the reason for every miss (not detected / low confidence / no depth / too far), and a picture.
   Height comes from the depth camera (floor < 0.3 m < table < 0.9 m < raised).
4. Distance check: at 0.5, 1 and 1.5 m, compare the printed distance with a tape measure.
5. **q + Enter** prints the max reliable distance per height and YOLO size, and the settings to change.

Tests the YOLO model and the depth-to-distance math. **Runs on the laptop** (it runs YOLO at two sizes itself).
Run: robot `robot.launch.py lidar:=false skills:=false`; on the laptop
`ros2 run pill_bottle_nodes test_range --ros-args -p model_path:=~/pill_bottle_robot/final_pill_bottle.pt`.
Live view only: `ros2 run pill_bottle_nodes live_view` (laptop). Aim the head from the robot:
`python3 testing/head_keys.py`.

## Accepted results
- [ ] Live lines and link work; every bottle in view is listed (low-confidence ones marked)
- [ ] Prints the max reliable distance per height and YOLO size (seen in ≥ 80 % of frames)
- [ ] Reliable to at least 2.5 m on the floor, and seen at floor, table and raised heights
- [ ] Distance steady within 1 cm, and within 2 cm of the tape (3 cm past 1.2 m)
- [ ] `imgsz`, `conf_threshold`, `max_bottle_distance_m` in params.yaml set from its suggestions

## Possible issues
- YOLO shrinks the image to 640 first: an 8 × 4 cm bottle is 19 × 9 px at 2 m, 12 × 6 px at 3 m
- 1280 runs about 3–4× slower than 640; check the printed fps (now the laptop's speed)
- The throttled camera caps frames per second, so a spot takes longer to record 10 frames
- Wi-Fi: dropped frames show up as a lower seen %, not a detection problem; check `test_cameras` first
- Raised / cluttered scenes scored low (0.12 on Nov 17); v11 added those pictures
- `min_bottle_height_m` / `max_bottle_height_m` may filter out a raised bottle
- Shiny orange plastic gives few depth points far away, so the distance jumps or is missing
