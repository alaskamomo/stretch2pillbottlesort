#!/usr/bin/env python3
"""Same as `ros2 run pill_bottle_nodes check_camera` (kept so the old command still works).
Checks the head camera, then tries Prof. Martinson's throttle and falls back to ours. Run on the robot."""
import sys

try:
    from pill_bottle_nodes.check_camera import main
except ImportError:
    sys.exit("Source the workspace first: source ~/ament_ws/install/setup.bash")

sys.exit(main())
