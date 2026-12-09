# throttle_backup

A backup build of the `synchronized_throttle` package (`rgbd_synchronizer`), only for when the robot's installed
one doesn't run. Same node, same `/camera_throttled/...` topics.

Differences from the stock version:
- Image publishers are made with `image_transport::create_publisher(this, ...)` (no `shared_from_this()` in the
  constructor).
- Color and depth are paired with ApproximateTime (`slop_s`, default 0.05 s) instead of exact-time matching.
- The rate is set by `rate_hz` (default 2) instead of a `usleep()` in the callback.
- C++17, and a ROS 2 launch file (`launch/synchronize_stretch.launch.py`) that feeds it the aligned depth.

`COLCON_IGNORE` keeps it out of the normal build, so it never clashes with the installed package.

## Using it (robot)

```bash
cp -r ~/ament_ws/src/synchronized_throttle ~/synchronized_throttle_installed   # keep the installed copy
B=~/stretch2pillbottlesort/ros2_ws/throttle_backup
cp $B/src/rgbd_synchronizer.cpp ~/ament_ws/src/synchronized_throttle/src/
cp $B/CMakeLists.txt ~/ament_ws/src/synchronized_throttle/
cp $B/launch/synchronize_stretch.launch.py ~/ament_ws/src/synchronized_throttle/launch/
cd ~/ament_ws && colcon build --packages-select synchronized_throttle && source install/setup.bash
ros2 run pill_bottle_nodes check_camera
```

To go back: `cp -r ~/synchronized_throttle_installed/. ~/ament_ws/src/synchronized_throttle/` and rebuild.
