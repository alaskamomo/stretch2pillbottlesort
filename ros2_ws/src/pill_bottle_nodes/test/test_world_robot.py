from pill_bottle_nodes.geometry import held_height
# Robot-side code (world_robot.RosIO and the testers) checked without a robot: python3 -m pytest test/
# If ROS isn't installed (laptop / CI), tiny stand-ins for the ROS modules are loaded so the files can be imported;
# on the robot the real ones are used. The camera, depth, lidar, tf and moves are faked with known geometry.
import importlib.util
import math
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest


def _stub_ros():
    if importlib.util.find_spec("rclpy") is not None:
        return

    class _Any:
        def __init__(self, *a, **k):
            pass

        def __getattr__(self, name):
            return _Any()

        def __call__(self, *a, **k):
            return _Any()

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__getattr__ = lambda n: type(n, (_Any,), {})
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m
        return m

    for name in ("rclpy", "rclpy.node", "rclpy.executors", "rclpy.qos", "rclpy.time", "rclpy.duration",
                 "rclpy.action", "rclpy.callback_groups", "sensor_msgs", "sensor_msgs.msg", "std_msgs",
                 "std_msgs.msg", "tf2_ros", "pill_bottle_interfaces", "pill_bottle_interfaces.msg",
                 "pill_bottle_interfaces.srv", "pill_bottle_interfaces.action", "control_msgs", "control_msgs.action", "trajectory_msgs",
                 "trajectory_msgs.msg", "geometry_msgs", "geometry_msgs.msg", "builtin_interfaces",
                 "builtin_interfaces.msg", "std_srvs", "std_srvs.srv"):
        mod(name)
    sys.modules["rclpy"].init = lambda *a, **k: None
    sys.modules["rclpy"].try_shutdown = lambda *a, **k: None
    sys.modules["rclpy.qos"].qos_profile_sensor_data = object()


_stub_ros()

from pill_bottle_nodes import world_robot as wr                         # noqa: E402
from pill_bottle_nodes.geometry import PLANNER_SETTINGS as P, quat_to_matrix   # noqa: E402
from pill_bottle_nodes.world import WorldMemory                          # noqa: E402

K = [600.0, 0, 640.0, 0, 600.0, 360.0, 0, 0, 1]
W, H = 1280, 720


def cam_matrix(height=1.2, pitch_deg=30.0):
    """base_link <- camera optical frame: camera at (0, 0, height) looking forward (+x), tilted down."""
    p = math.radians(pitch_deg)
    # optical: z forward, x right, y down. Columns = optical axes expressed in base.
    z = np.array([math.cos(p), 0, -math.sin(p)])
    x = np.array([0, -1.0, 0])
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, (0, 0, height)
    return T


def render(points_base, T_base_cam):
    """Depth image (m) and the pixel box of points (base_link) seen by the camera."""
    T_cam = np.linalg.inv(T_base_cam)
    pc = points_base @ T_cam[:3, :3].T + T_cam[:3, 3]
    pc = pc[pc[:, 2] > 0.1]
    u = np.round(K[0] * pc[:, 0] / pc[:, 2] + K[2]).astype(int)
    v = np.round(K[4] * pc[:, 1] / pc[:, 2] + K[5]).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    depth = np.full((H, W), np.inf)
    for uu, vv, zz in zip(u[ok], v[ok], pc[ok, 2]):
        depth[vv, uu] = min(depth[vv, uu], zz)
    depth[~np.isfinite(depth)] = 0
    return depth.astype(np.float32), (u[ok].min(), v[ok].min(), u[ok].max(), v[ok].max())


def cylinder(center, axis=(0, 0, 1), length=0.08, radius=0.02, n=40000, seed=0):
    rng = np.random.default_rng(seed)
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    a = np.cross(axis, [0, 0, 1.0]) if abs(axis[2]) < 0.9 else np.cross(axis, [1.0, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(axis, a)
    t, th = rng.uniform(-length / 2, length / 2, n), rng.uniform(0, 2 * math.pi, n)
    return np.asarray(center) + np.outer(t, axis) + radius * (np.outer(np.cos(th), a) + np.outer(np.sin(th), b))


class FakeClient:
    def __init__(self, T_base_cam, odom_pose=(0.0, 0.0, 0.0)):
        self.T_base_cam = T_base_cam
        self.odom_pose = odom_pose
        self.joints = {"wrist_extension": 0.0, "joint_lift": 0.6}
        self.msgs = {}

    def matrix(self, target, source, stamp=None):
        x, y, yaw = self.odom_pose
        T_odom_base = quat_to_matrix(x, y, 0.0, 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
        if (target, source) == ("base_link", "camera"):
            return self.T_base_cam
        if (target, source) == ("odom", "base_link"):
            return T_odom_base
        if (target, source) == ("odom", "laser"):
            return T_odom_base
        if (target, source) == ("base_link", "laser"):
            return np.eye(4)
        raise KeyError((target, source))

    def position(self, frame):
        return {"link_head_tilt": (0.0, 0.0, 1.2), "link_wrist_yaw": (0.0, -0.25, 0.55),
                "link_grasp_center": (0.0, -0.30, 0.55)}[frame]

    def wait_for(self, key, timeout_s=5.0, newer_than=None):
        return self.msgs.get(key)

    def latest(self, key):
        return self.msgs.get(key)


class FakeTM:
    def __init__(self, c):
        self.c = c
        self.p = dict(P, gripper_open=0.10, max_base_moves=10, read_label=False)
        self.moves = []

    def say(self, text):
        pass

    def move(self, label, **joints):
        self.moves.append((label, joints))

    def stow_for_base(self):
        self.moves.append(("stow", {}))


def depth_msg(depth_m):
    mm = (depth_m * 1000).astype(np.uint16)
    return SimpleNamespace(encoding="16UC1", height=H, width=W, step=W * 2, data=mm.tobytes())


def det(name, box, conf=0.8):
    return SimpleNamespace(name=name, confidence=conf, x_min=float(box[0]), y_min=float(box[1]),
                           x_max=float(box[2]), y_max=float(box[3]))


def frame_msg(dets):
    return SimpleNamespace(detections=dets, image_width=W, image_height=H,
                           header=SimpleNamespace(frame_id="camera", stamp=None))


def make_io(odom_pose=(0.0, 0.0, 0.0)):
    c = FakeClient(cam_matrix(), odom_pose)
    tm = FakeTM(c)
    return wr.RosIO(tm, {"look_settle_s": 0.0}), c, tm


@pytest.mark.parametrize("orientation,axis", [("upright", (0, 0, 1)), ("lying", (0, 1, 0))])
def test_locate_finds_the_bottle_and_its_orientation(orientation, axis):
    io, c, _ = make_io(odom_pose=(1.0, 2.0, math.pi / 2))
    true = (1.4, -0.1, 0.04 if orientation == "upright" else 0.02)
    depth, box = render(cylinder(true, axis), c.T_base_cam)
    found = io.locate(frame_msg([det("pill_bottle", box)]), depth_msg(depth), SimpleNamespace(k=K))
    assert len(found) == 1
    kind, xyz_base, xyz_odom, extra = found[0]
    assert kind == "bottle" and extra["orientation"] == orientation
    assert math.hypot(xyz_base[0] - true[0], xyz_base[1] - true[1]) < 0.03
    # robot at (1, 2) facing +y: base (1.4, -0.1) is odom (1.1, 3.4)
    assert xyz_odom[0] == pytest.approx(1.1, abs=0.03) and xyz_odom[1] == pytest.approx(3.4, abs=0.03)


def test_locate_ignores_low_confidence_and_far_and_robot_parts():
    io, c, _ = make_io()
    depth, box = render(cylinder((1.4, 0.0, 0.04)), c.T_base_cam)
    assert io.locate(frame_msg([det("pill_bottle", box, conf=0.2)]), depth_msg(depth), SimpleNamespace(k=K)) == []
    depth2, box2 = render(cylinder((0.15, 0.0, 0.5)), cam_matrix(height=1.2, pitch_deg=75))
    io.c.T_base_cam = cam_matrix(height=1.2, pitch_deg=75)
    assert io.locate(frame_msg([det("pill_bottle", box2)]), depth_msg(depth2), SimpleNamespace(k=K)) == []


def test_locate_bin_center_and_rim():
    io, c, _ = make_io()
    rng = np.random.default_rng(1)
    # a 30 cm wide, 25 cm tall bin 1.5 m ahead: the camera sees its near wall and some of the inside
    n = 30000
    wall = np.column_stack([np.full(n, 1.35), rng.uniform(-0.15, 0.15, n), rng.uniform(0, 0.25, n)])
    back = np.column_stack([np.full(n, 1.65), rng.uniform(-0.15, 0.15, n), rng.uniform(0.15, 0.25, n)])
    depth, box = render(np.vstack([wall, back]), c.T_base_cam)
    found = io.locate(frame_msg([det("bin", box)]), depth_msg(depth), SimpleNamespace(k=K), kinds=("bin",))
    assert len(found) == 1
    kind, xyz, odom, extra = found[0]
    assert kind == "bin" and 1.35 < xyz[0] < 1.65 and abs(xyz[1]) < 0.05 and extra["rim_z"] == pytest.approx(0.25, abs=0.03)


def test_scan_circles_and_robot_points():
    io, c, _ = make_io(odom_pose=(0.5, 0.0, 0.0))
    n = 720
    ranges = []
    for i in range(n):                      # one 20 cm post 1.2 m straight ahead
        a = -math.pi + i * 2 * math.pi / n
        dx, dy = math.cos(a), math.sin(a)
        fx, fy = -1.2, 0.0
        b = fx * dx + fy * dy
        disc = b * b - (fx * fx + fy * fy - 0.04)
        ranges.append(-b - math.sqrt(disc) if disc >= 0 and -b - math.sqrt(disc) > 0 else float("inf"))
    c.msgs["scan"] = SimpleNamespace(ranges=ranges, angle_min=-math.pi, angle_increment=2 * math.pi / n,
                                     header=SimpleNamespace(frame_id="laser", stamp=None))
    circles = io.scan_circles()
    assert len(circles) == 1 and circles[0][0] == pytest.approx(1.7, abs=0.06) and abs(circles[0][1]) < 0.03
    from pill_bottle_nodes.world import corridor_blocked
    assert corridor_blocked(io.scan_robot(), 0.5) is None                    # 0.5 m drive + 0.3 m stop < 1.0 m
    assert corridor_blocked(io.scan_robot(), 0.8) == pytest.approx(1.0, abs=0.03)


def test_no_lidar_refuses_to_drive():
    io, c, _ = make_io()
    with pytest.raises(RuntimeError, match="lidar"):
        io.scan_robot()


def sees_bin(io, bin_item, times=None):
    """The head camera sees the bin at its true spot (the first `times` looks only, if given)."""
    n = [0]

    def f(bin_odom, scan=False):
        n[0] += 1
        if times is not None and n[0] > times:
            return None, None, None
        rel = wr.to_robot(io.pose(), bin_item["xyz"][:2])
        return (rel[0], rel[1], bin_item["rim_z"]), bin_item["rim_z"], bin_item["xyz"]
    io.find_bin_here = f
    return n


def test_drop_over_the_bin_uses_the_drop_plan():
    io, c, tm = make_io()
    bin_item = {"id": "bin", "xyz": (0.0, -0.62, 0.0), "rim_z": 0.30}
    sees_bin(io, bin_item)
    assert io.drop(bin_item)
    labels = [m[0] for m in tm.moves]
    assert labels.index("lift over the bin rim") < labels.index("reach over the bin") < labels.index("let go")
    lift = dict(tm.moves[labels.index("lower toward the rim")][1])["joint_lift"]
    # grasp center sits at 0.55 with lift 0.6: bottle bottom = rim + 8 cm
    assert 0.55 + (lift - 0.6) - held_height(P) == pytest.approx(0.38, abs=1e-6)


def test_drop_drives_and_turns_when_the_bin_is_ahead():
    io, c, tm = make_io()
    c.msgs["detections"] = None
    steps = []

    def rotate(rad):
        x, y, yaw = c.odom_pose
        steps.append(("turn", round(math.degrees(rad))))
        c.odom_pose = (x, y, yaw + rad)

    def translate(m):
        x, y, yaw = c.odom_pose
        steps.append(("drive", round(m, 2)))
        c.odom_pose = (x + m * math.cos(yaw), y + m * math.sin(yaw), yaw)
    io.rotate, io.translate = rotate, translate
    b = {"id": "bin", "xyz": (1.5, 0.0, 0.0), "rim_z": 0.3}
    sees_bin(io, b)
    assert io.drop(b)
    assert steps[0][0] == "drive" and ("turn", 90) in steps          # drive up to it, then turn the arm toward it
    assert [m[0] for m in tm.moves][-4] == "let go"


def test_testers_import():
    import pill_bottle_nodes.testers_world as tw
    for fn in ("test_range", "live_view", "test_bin_detection", "test_bin_drop", "test_obstacles", "test_world",
               "t19a_orientation_plan", "t19b_orientation_grasp", "demo_run"):
        assert callable(getattr(tw, fn))


def test_world_memory_works_with_rosio_observations():
    io, c, _ = make_io()
    depth, box = render(cylinder((1.4, -0.1, 0.04)), c.T_base_cam)
    c.msgs.update(detections=frame_msg([det("pill_bottle", box)]), depth=depth_msg(depth),
                  camera_info=SimpleNamespace(k=K))
    io.head = lambda pan, tilt: None
    mem = WorldMemory(expected=1)
    for pan in (0.0, 0.3):
        for kind, xyz, extra in io.look(pan):
            mem.observe(kind, xyz, **extra)
    b = mem.of_type("bottle")
    assert len(b) == 1 and b[0]["n_seen"] == 2 and b[0]["orientation"] == "upright"


def test_reacquire_picks_the_bottle_at_the_saved_spot_not_the_most_confident(monkeypatch):
    io, c, _ = make_io()
    monkeypatch.setattr(wr, "make_state", lambda xyz, extra: SimpleNamespace(xyz=xyz, **extra))
    io.head = lambda pan, tilt: None
    target, other = (1.4, -0.3, 0.04), (1.5, 0.35, 0.04)
    pts = np.vstack([cylinder(target), cylinder(other, seed=1)])
    depth, _ = render(pts, c.T_base_cam)
    _, box_t = render(cylinder(target), c.T_base_cam)
    _, box_o = render(cylinder(other, seed=1), c.T_base_cam)
    c.msgs.update(detections=frame_msg([det("pill_bottle", box_o, 0.95), det("pill_bottle", box_t, 0.6)]),
                  depth=depth_msg(depth), camera_info=SimpleNamespace(k=K))
    st = io.reacquire((1.42, -0.28, 0.04))
    assert st is not None and st.xyz[1] == pytest.approx(-0.3, abs=0.03) and st.orientation == "upright"
    assert st.num_points > 30 and "axis_yaw" in st.__dict__
    assert io.reacquire((0.5, 1.5, 0.0)) is None                        # nothing there


def test_t6_runs_without_questions(monkeypatch, tmp_path, capsys):
    """T6 with a fake camera and keyboard: live lines, Enter records two spots (distance measured), q finishes."""
    import queue
    import pill_bottle_nodes.testers_world as tw
    from pill_bottle_nodes.range_test import RANGE_SETTINGS
    spots = [[(1.2, -0.3, 0.02, 0.83)], [(2.6, 0.4, 0.75, 0.21)]]   # spot 2: far + raised + low confidence
    calls = {"640": 0}

    class FakeView:
        def __init__(self, tm):
            self.last_view = np.zeros((64, 36, 3), np.uint8)

        def link(self):
            return "http://10.0.11.20:8080"

        def analyze(self, size):
            if size == 640:                                           # only recording uses 640
                calls["640"] += 1
            spot = spots[min(max(0, calls["640"] - 1) // RANGE_SETTINGS["frames"], len(spots) - 1)]
            boxes = [dict(conf=c, xyz=(x, y, z), dist=math.hypot(x, y), depth_px=40, w=10, h=20)
                     for x, y, z, c in spot if not (size == 640 and x > 2)]   # 640 misses the far bottle
            return {"size": size, "boxes": boxes, "ms": 100.0}

    keys = queue.Queue()
    for c in ("", "", "q"):
        keys.put((math.inf, c))
    p = dict(RANGE_SETTINGS, live_size=1280, print_s=0.0, stream_port=0, repo_testing_dir="")
    tm = SimpleNamespace(p=p, c=SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(tw, "make_tm", lambda name, extra: tm)
    monkeypatch.setattr(tw, "RangeView", FakeView)
    monkeypatch.setattr(tw, "_keyboard", lambda: keys)
    monkeypatch.setattr(tw, "_results_logger", lambda *a: None)
    monkeypatch.setattr(tw, "OUT", str(tmp_path))
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("T6 asked a question"))
    tw.test_range()
    out = capsys.readouterr().out
    assert "Live camera: http://10.0.11.20:8080" in out
    assert "pill bottle 1/1 detected at x=1.20 y=-0.30 z=0.02 m" in out
    assert "Spot 1: 1.24 m, height floor" in out
    assert "Spot 2: 2.63 m, height table" in out and "misses: {'low conf': 10}" in out
    assert "Max reliable distance [floor]: 640 -> 1.24 m   1280 -> 1.24 m" in out
    assert "Max reliable distance [table]: 640 -> none m   1280 -> none m" in out
    assert len(list(tmp_path.glob("T6_spot*.jpg"))) == 2 and len(list(tmp_path.glob("T6_range_*.json"))) == 1


def test_t6_q_typed_while_recording_still_stops(monkeypatch, tmp_path):
    import queue
    import time as _t
    import pill_bottle_nodes.testers_world as tw
    from pill_bottle_nodes.range_test import RANGE_SETTINGS
    keys = queue.Queue()
    keys.put((math.inf, ""))
    keys.put((_t.time(), ""))        # extra Enter during recording: ignored
    keys.put((_t.time(), "q"))       # q during recording: still stops

    class FakeView:
        last_view = None

        def __init__(self, tm):
            pass

        def link(self):
            return ""

        def analyze(self, size):
            return {"size": size, "boxes": [], "ms": 50.0}

    p = dict(RANGE_SETTINGS, live_size=1280, print_s=0.0, stream_port=0, repo_testing_dir="", frames=2)
    tm = SimpleNamespace(p=p, c=SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(tw, "make_tm", lambda name, extra: tm)
    monkeypatch.setattr(tw, "RangeView", FakeView)
    monkeypatch.setattr(tw, "_keyboard", lambda: keys)
    monkeypatch.setattr(tw, "_results_logger", lambda *a: None)
    monkeypatch.setattr(tw, "OUT", str(tmp_path))
    tw.test_range()                  # returns (would hang forever if q were lost)
    assert len(list(tmp_path.glob("T6_range_*.json"))) == 1


def test_skill_nodes_and_clients_import():
    import pill_bottle_nodes.action_io as aio
    import pill_bottle_nodes.grasp_server as gs
    import pill_bottle_nodes.label_reader as lr_node
    import pill_bottle_nodes.look_server as ls
    import pill_bottle_nodes.navigator as nav
    import pill_bottle_nodes.task_manager as tmod
    assert callable(gs.main) and callable(ls.main) and callable(nav.main) and callable(lr_node.main)
    assert hasattr(aio.ActionIO, "drive_to") and hasattr(tmod, "TaskRunner")


def test_navigator_memory_keeps_known_objects_out_of_lidar_obstacles():
    from pill_bottle_nodes.navigator import NavMemory
    mem = NavMemory([(1.0, 0.0, 0.05, "bottle_1"), (2.0, 1.0, 0.15, "bin"), (0.5, 0.5, 0.2, "obstacle_1")], {})
    mem.add_obstacles([(1.0, 0.02, 0.06), (2.05, 1.0, 0.2), (0.0, 2.0, 0.1)])   # bottle, bin, a new box
    found = mem.found()
    assert len(found) == 1 and abs(found[0][1] - 2.0) < 1e-6
    assert len(mem.obstacles()) == 4                                            # 3 known + the new one


def test_navigator_lidar_check_before_drives():
    from pill_bottle_nodes.navigator import move_checked

    class IO:
        def __init__(self, pts):
            self.pts, self.done = pts, []

        def scan_robot(self):
            return self.pts

        def translate(self, m):
            self.done.append(m)

        def rotate(self, r):
            self.done.append(r)

    io = IO([(0.5, 0.0)])                     # something 0.5 m ahead
    ok, why, hit = move_checked(io, "translate", 0.4, {})
    assert not ok and hit == 0.5 and io.done == []
    ok, _, _ = move_checked(io, "translate", -0.3, {})   # backing up: clear behind
    assert ok and io.done == [-0.3]


class MovingTM(FakeTM):
    """Turning / driving actually moves the fake robot, so the drop replans from the new spot."""
    def move(self, label, **joints):
        super().move(label, **joints)
        x, y, yaw = self.c.odom_pose
        if "rotate_mobile_base" in joints:
            yaw += joints["rotate_mobile_base"]
        if "translate_mobile_base" in joints:
            d = joints["translate_mobile_base"]
            x, y = x + d * math.cos(yaw), y + d * math.sin(yaw)
        self.c.odom_pose = (x, y, yaw)


def test_turn_only_drop_drives_up_to_a_bin_just_out_of_reach_and_replans():
    c = FakeClient(cam_matrix())
    tm = MovingTM(c)
    io = wr.RosIO(tm, {"look_settle_s": 0.0, "base_moves": "rotate"})
    c.msgs["detections"] = None
    bin_item = {"id": "bin", "xyz": (0.0, -0.95, 0.0), "rim_z": 0.30}     # ~0.15 m beyond the arm
    sees_bin(io, bin_item, times=1)              # seen once; out of view while inching up close: last spot is OK
    assert io.drop(bin_item)
    labels = [m[0] for m in tm.moves]
    drives = [m for m in tm.moves if "translate_mobile_base" in m[1]]
    # Dec 11: just out of reach -> it INCHES up in small steps (bin kept in view), then drops
    assert len(drives) >= 1 and all(0.0 < d[1]["translate_mobile_base"] <= 0.09 for d in drives)
    assert labels.index(drives[-1][0]) < labels.index("reach over the bin") < labels.index("let go")


def test_turn_only_drop_gives_up_when_the_bin_is_far():
    c = FakeClient(cam_matrix())
    tm = MovingTM(c)
    io = wr.RosIO(tm, {"look_settle_s": 0.0, "base_moves": "rotate"})
    c.msgs["detections"] = None
    b = {"id": "bin", "xyz": (0.0, -3.8, 0.0), "rim_z": 0.30}
    sees_bin(io, b)
    assert not io.drop(b)                                                       # past the 2.5 m it may drive
    assert not any("translate_mobile_base" in m[1] for m in tm.moves)


def test_turn_only_drop_drives_up_to_a_far_bin_and_stops_short_of_it():
    c = FakeClient(cam_matrix())
    tm = MovingTM(c)
    io = wr.RosIO(tm, {"look_settle_s": 0.0, "base_moves": "rotate"})
    c.msgs["detections"] = None
    b = {"id": "bin", "xyz": (0.0, -1.8, 0.0), "rim_z": 0.30}
    sees_bin(io, b)
    io.drop(b)
    drives = [m[1]["translate_mobile_base"] for m in tm.moves if "translate_mobile_base" in m[1]]
    assert drives and sum(drives) <= 1.8 - 0.45 + 1e-6        # drove toward it, never closer than the stand-off


def test_every_look_clears_the_arm_out_of_the_camera_view():
    io, c, tm = make_io()
    c.joints.update(wrist_extension=0.3, joint_lift=1.0)        # held up at the camera
    io.head(0.0, -0.4)
    labels = [m[0] for m in tm.moves]
    assert labels[:3] == ["arm in (out of the camera's view)", "lift down (out of the camera's view)", "look"]
    assert tm.moves[1][1]["joint_lift"] == pytest.approx(0.85)    # down, but never under a table


def test_arm_at_table_height_is_left_there_never_lowered_under_the_table():
    io, c, tm = make_io()
    c.joints.update(wrist_extension=0.0, joint_lift=0.80)
    c.finger = lambda: (-0.03, -8.0)                       # even holding a bottle
    io.head(0.0, -0.4)
    assert [m[0] for m in tm.moves] == ["look"]


def test_floor_look_to_the_side_turns_the_base_not_the_head():
    io, c, tm = make_io()
    c.joints.update(wrist_extension=0.0, joint_lift=0.85)
    io.head_or_turn(-1.57, -0.85)
    turns = [m[1]["rotate_mobile_base"] for m in tm.moves if "rotate_mobile_base" in m[1]]
    look = [m[1] for m in tm.moves if m[0] == "look"][-1]
    assert turns == [pytest.approx(-1.57)] and look["joint_head_pan"] == 0.0 and look["joint_head_tilt"] == -0.85


def test_table_look_to_the_side_just_turns_the_head():
    io, c, tm = make_io()
    c.joints.update(wrist_extension=0.0, joint_lift=0.85)
    io.head_or_turn(-1.57, -0.4)
    assert not any("rotate_mobile_base" in m[1] for m in tm.moves)


def test_arm_already_down_and_in_no_extra_moves():
    io, c, tm = make_io()
    c.joints.update(wrist_extension=0.0, joint_lift=0.85)
    io.head(0.0, -0.4)
    assert [m[0] for m in tm.moves] == ["look"]


def test_bottle_too_close_backs_up_and_replans():
    c = FakeClient(cam_matrix())
    tm = MovingTM(c)
    io = wr.RosIO(tm, {"look_settle_s": 0.0, "base_moves": "rotate"})
    st = SimpleNamespace(orientation="upright", position=SimpleNamespace(x=0.05, y=-0.2, z=0.04))
    plans = iter([SimpleNamespace(success=False, next_step="drive_base", base_translate=-0.10, message="too close"),
                  SimpleNamespace(success=True, next_step="reach", base_translate=0.0, message="reach")])
    c.plan = lambda s: next(plans)
    io.reacquire = lambda target, **k: st
    io.to_odom = lambda s: (0.05, -0.2, 0.04)
    plan, st2, why = io.reach_plan(st)
    assert plan is not None and plan.next_step == "reach"
    drives = [m[1]["translate_mobile_base"] for m in tm.moves if "translate_mobile_base" in m[1]]
    assert drives == [pytest.approx(-0.13)]                  # backed up 10 cm + 3 cm margin


def test_bottle_just_out_of_reach_drives_up_and_replans():
    c = FakeClient(cam_matrix())
    tm = MovingTM(c)
    io = wr.RosIO(tm, {"look_settle_s": 0.0, "base_moves": "rotate"})
    st = SimpleNamespace(orientation="upright", position=SimpleNamespace(x=0.9, y=0.1, z=0.75))
    plans = iter([SimpleNamespace(success=False, next_step="drive_base", base_translate=0.12, message="out of reach"),
                  SimpleNamespace(success=True, next_step="reach", base_translate=0.0, message="reach")])
    c.plan = lambda s: next(plans)
    io.reacquire = lambda target, **k: st
    io.to_odom = lambda s: (0.9, 0.1, 0.75)
    plan, _, _ = io.reach_plan(st)
    assert plan is not None
    drives = [m[1]["translate_mobile_base"] for m in tm.moves if "translate_mobile_base" in m[1]]
    assert drives == [pytest.approx(0.15)]


def test_reacquire_never_takes_another_known_bottle():
    io = wr.RosIO(FakeTM(FakeClient(cam_matrix())), {"look_settle_s": 0.0})
    io.avoid = [(0.25, -0.6)]
    assert io.is_other_bottle((0.24, -0.6), (0.0, -0.6))        # that's the other bottle
    assert not io.is_other_bottle((0.05, -0.6), (0.0, -0.6))    # this one, a bit off
    io.avoid = []
    assert not io.is_other_bottle((0.24, -0.6), (0.0, -0.6))


def test_avoid_list_rides_in_the_item_id():
    import json
    item_id, _, avoid = ("bottle_1|" + json.dumps([[0.25, -0.6]])).partition("|")
    assert item_id == "bottle_1" and [tuple(a) for a in json.loads(avoid)] == [(0.25, -0.6)]


def test_weak_detection_of_a_knocked_over_bottle_is_kept_but_junk_is_not():
    # Dec 9: knocked-over bottles score lower and were ignored
    io, c, _ = make_io()
    depth, box = render(cylinder((1.2, 0.0, 0.02), (0, 1, 0)), c.T_base_cam)
    found = io.locate(frame_msg([det("pill_bottle", box, conf=0.30)]), depth_msg(depth), SimpleNamespace(k=K))
    assert len(found) == 1 and found[0][3]["orientation"] == "lying"
    rng = np.random.default_rng(2)          # something 30 cm long called a bottle at 0.30: dropped
    junk = np.column_stack([rng.uniform(1.0, 1.3, 20000), rng.uniform(-0.15, 0.15, 20000), rng.uniform(0, 0.03, 20000)])
    depth2, box2 = render(junk, c.T_base_cam)
    assert io.locate(frame_msg([det("pill_bottle", box2, conf=0.30)]), depth_msg(depth2), SimpleNamespace(k=K)) == []


@pytest.mark.parametrize("orientation,axis,z", [("upright", (0, 0, 1), 0.74), ("lying", (0, 1, 0), 0.72)])
def test_orientation_on_a_table_with_depth_only_on_cap_and_label(orientation, axis, z):
    """Whole pipeline: a 0.70 m table, the amber bottle's depth only from its cap/label part (upper 60 %)."""
    io, c, _ = make_io()
    pts = cylinder((1.0, 0.0, z), axis)
    if orientation == "upright":
        pts = pts[pts[:, 2] > 0.70 + 0.03]                   # see-through amber body near the bottom: no depth
    rng = np.random.default_rng(3)
    table = np.column_stack([rng.uniform(0.6, 1.4, 60000), rng.uniform(-0.4, 0.4, 60000), np.full(60000, 0.70)])
    depth_b, box = render(pts, c.T_base_cam)
    depth_t, _ = render(np.vstack([pts, table]), c.T_base_cam)
    found = io.locate(frame_msg([det("pill_bottle", box)]), depth_msg(depth_t), SimpleNamespace(k=K))
    assert len(found) == 1 and found[0][3]["orientation"] == orientation, found[0][3]


def test_too_close_backs_up_even_when_the_planner_calls_it_a_success():
    # Dec 9: "it doesn't even back up anymore" -- a drive_base step with success=True was refused in turn-only mode
    c = FakeClient(cam_matrix())
    tm = MovingTM(c)
    io = wr.RosIO(tm, {"look_settle_s": 0.0, "base_moves": "rotate"})
    st = SimpleNamespace(orientation="lying", position=SimpleNamespace(x=0.05, y=-0.2, z=0.02))
    plans = iter([SimpleNamespace(success=True, next_step="drive_base", base_translate=-0.12, message="too close"),
                  SimpleNamespace(success=True, next_step="reach", base_translate=0.0, message="reach")])
    c.plan = lambda s: next(plans)
    io.reacquire = lambda target, **k: st
    io.to_odom = lambda s: (0.05, -0.2, 0.02)
    plan, _, _ = io.reach_plan(st)
    assert plan is not None
    drives = [m[1]["translate_mobile_base"] for m in tm.moves if "translate_mobile_base" in m[1]]
    assert drives and drives[0] < 0


def test_floor_look_lifts_the_arm_out_of_the_picture_first():
    # Dec 9: a floor bottle was "not there" because the low arm covered it
    c = FakeClient(cam_matrix())
    tm = FakeTM(c)
    io = wr.RosIO(tm, {"look_settle_s": 0.0})
    c.joints.update(joint_lift=0.35, wrist_extension=0.2)
    io.head(0.0, -0.85)
    lifts = [m[1]["joint_lift"] for m in tm.moves if "joint_lift" in m[1]]
    arm = [i for i, m in enumerate(tm.moves) if "wrist_extension" in m[1]]
    up = [i for i, m in enumerate(tm.moves) if "joint_lift" in m[1]]
    assert lifts == [io.s["look_lift"]] and arm[0] < up[0]          # arm in first, then up
    tm.moves.clear()
    c.joints.update(joint_lift=0.35, wrist_extension=0.0)
    io.head(0.0, -0.40)                                                 # a table look: the lift stays where it is
    assert not any("joint_lift" in m[1] for m in tm.moves)


def test_two_boxes_on_one_bottle_are_one_bottle():
    # Dec 9 picture 170928: the detector drew two boxes on the same bottle -> counted as two
    io, c, _ = make_io()
    depth, box = render(cylinder((1.2, 0.0, 0.04)), c.T_base_cam)
    inner = (box[0] + 3, box[1] + 3, box[2] - 3, box[3] - 3)
    found = io.locate(frame_msg([det("pill_bottle", box, 0.9), det("pill_bottle", inner, 0.6)]), depth_msg(depth),
                      SimpleNamespace(k=K))
    assert len(found) == 1 and found[0][3]["confidence"] == 0.9
    a = wr.dedupe_bottles([("bottle", (1.0, 0.0, 0.7), None, {"confidence": 0.5}),
                           ("bottle", (1.12, 0.0, 0.7), None, {"confidence": 0.8})])
    assert len(a) == 2                                                  # 12 cm apart: two bottles side by side


def test_arm_stuck_on_the_table_lifts_then_pulls_in():
    # Dec 9 log line 50: look_server's "arm in" failed (claw resting on the table) and the run died
    c = FakeClient(cam_matrix())
    tm = FakeTM(c)
    io = wr.RosIO(tm, {"look_settle_s": 0.0})
    c.joints.update(joint_lift=0.68, wrist_extension=0.46)
    calls = {"n": 0}
    real = tm.move

    def move(label, **j):
        if "wrist_extension" in j and calls["n"] == 0:
            calls["n"] += 1
            raise RuntimeError("driver error 100: wrist_extension contact detected.")
        real(label, **j)
    tm.move = move
    io.clear_view()
    assert tm.moves[0][1] == {"joint_lift": pytest.approx(0.73)} and tm.moves[1][1] == {"wrist_extension": 0.0}


# ---------- SAM 3 masks (Dec 11) ----------
def _bin_with_bottle_in_front():
    """A 30 cm bin 1.35-1.65 m ahead and a bottle standing just IN FRONT of it (1.25 m), overlapping its box."""
    io, c, _ = make_io()
    rng = np.random.default_rng(1)
    n = 30000
    wall = np.column_stack([np.full(n, 1.35), rng.uniform(-0.15, 0.15, n), rng.uniform(0, 0.25, n)])
    back = np.column_stack([np.full(n, 1.65), rng.uniform(-0.15, 0.15, n), rng.uniform(0.15, 0.25, n)])
    d_bin, box_bin = render(np.vstack([wall, back]), c.T_base_cam)
    d_bot, box_bot = render(cylinder((1.25, 0.0, 0.12)), c.T_base_cam)      # on a little stand, in front of the wall
    depth = np.where((d_bot > 0) & ((d_bin == 0) | (d_bot < d_bin)), d_bot, d_bin).astype(np.float32)
    lab = np.zeros(depth.shape, np.uint8)
    lab[(d_bin > 0)] = 1                                                      # detection 0 = the bin
    lab[(d_bot > 0)] = 2                                                      # detection 1 = the bottle, painted on top
    msg = frame_msg([det("bin", box_bin), det("pill_bottle", box_bot)])
    msg.header.stamp = SimpleNamespace(sec=1, nanosec=2)
    return io, msg, depth, lab


def test_sam3_masks_keep_the_bin_front_wall_off_a_bottle_in_front_of_it():
    io, msg, depth, lab = _bin_with_bottle_in_front()
    boxes = {k: x for k, _b, _o, x in io.locate(msg, depth_msg(depth), SimpleNamespace(k=K))}
    io._labels = ((1, 2), lab)                                               # the masks for this frame
    masked = io.locate(msg, depth_msg(depth), SimpleNamespace(k=K))
    m = {k: (xyz, x) for k, xyz, _o, x in masked}
    assert m["bottle"][1]["in_bin"] is False                                 # in FRONT of the bin, not in it
    assert m["bin"][0][0] > 1.40                                             # bin center from the bin's own wall
    assert "bin" in boxes


def test_masks_from_another_frame_are_never_used():
    io, msg, depth, lab = _bin_with_bottle_in_front()
    io._labels = ((9, 9), np.ones_like(lab))                                 # stale masks (another frame)
    assert io.locate(msg, depth_msg(depth), SimpleNamespace(k=K))            # falls back to the boxes, no crash


def test_masks_are_asked_for_only_when_a_bottle_overlaps_the_bin():
    io, msg, depth, lab = _bin_with_bottle_in_front()
    assert io._want_masks(msg, None)                                         # bottle box overlaps the bin box
    alone = frame_msg([det("pill_bottle", (10, 10, 30, 40))])
    assert not io._want_masks(alone, None) and not io._want_masks(alone, True)   # no bin: never
    assert not io._want_masks(msg, False)
    io.s["sam3"] = "off"
    assert not io._want_masks(msg, True)


def test_sam3_not_running_falls_back_to_boxes_and_stops_asking():
    io, msg, depth, lab = _bin_with_bottle_in_front()
    calls = []
    io.c._ensure = lambda k, w=0.0: None
    io.c.sam3_mask = lambda t=30.0: (calls.append(1), (False, "sam3_masker isn't running"))[1]
    io.c.msgs["detections"] = msg
    det_back, _d, _i = io.frame(settle=False, masks=True)
    assert det_back is msg and calls == [1]
    io.frame(settle=False, masks=True)
    assert calls == [1]                                                      # doesn't ask again for a minute


def test_label_image_bins_never_include_the_bottles():
    from pill_bottle_nodes.sam3_masker import label_image
    binm = np.zeros((40, 40), bool); binm[5:35, 5:35] = True
    bot = np.zeros((40, 40), bool); bot[20:30, 15:20] = True                 # a bottle inside / in front of it
    lab = label_image([bot, binm], ["pill_bottle", "bin"], (40, 40), grow_px=1)
    assert (lab[20:30, 15:20] == 1).all()                                    # bottle (detection 0) wins its pixels
    assert not ((lab == 2) & bot).any()                                      # the bin's pixels have no bottle in them


def test_drop_far_bin_stops_short_then_inches_closer():
    c = FakeClient(cam_matrix())
    tm = MovingTM(c)
    io = wr.RosIO(tm, {"look_settle_s": 0.0, "base_moves": "rotate"})
    c.msgs["detections"] = None
    b = {"id": "bin", "xyz": (0.0, -1.5, 0.0), "rim_z": 0.30}
    sees_bin(io, b)
    assert io.drop(b)                                                           # ~0.7 m beyond the arm
    drives = [m[1]["translate_mobile_base"] for m in tm.moves if "translate_mobile_base" in m[1]]
    assert drives[0] > 0.3 and all(d <= 0.09 for d in drives[1:]) and len(drives) >= 2   # big step short, then inch


def test_drop_never_moves_or_drops_without_seeing_the_bin():
    """Dec 11: it drove to a bottle, the remembered bin spot drifted, and it reached out over the floor."""
    c = FakeClient(cam_matrix())
    tm = MovingTM(c)
    io = wr.RosIO(tm, {"look_settle_s": 0.0, "base_moves": "rotate"})
    c.msgs["detections"] = None                                   # the bin is never in the picture
    looks = []
    io.look_at_base = lambda xyz: looks.append(xyz)
    assert not io.drop({"id": "bin", "xyz": (0.0, -1.5, 0.0), "rim_z": 0.30})
    assert not any("translate_mobile_base" in m[1] or "rotate_mobile_base" in m[1] for m in tm.moves)
    assert "let go" not in [m[0] for m in tm.moves]
    assert len(looks) >= 5                                        # it scanned around with the head first


def test_drop_seen_far_then_lost_after_a_big_drive_does_not_drop():
    c = FakeClient(cam_matrix())
    tm = MovingTM(c)
    io = wr.RosIO(tm, {"look_settle_s": 0.0, "base_moves": "rotate"})
    c.msgs["detections"] = None
    b = {"id": "bin", "xyz": (0.0, -1.5, 0.0), "rim_z": 0.30}
    sees_bin(io, b, times=1)                                      # seen before driving, never after
    assert not io.drop(b)
    assert "let go" not in [m[0] for m in tm.moves]


def test_orientation_off_by_env(monkeypatch):
    import importlib
    monkeypatch.setenv("PILL_ORIENTATION", "off")
    m = importlib.reload(wr)
    assert m.ROBOT_WORLD_SETTINGS["use_orientation"] is False
    monkeypatch.setenv("PILL_ORIENTATION", "on")
    m = importlib.reload(wr)
    assert m.ROBOT_WORLD_SETTINGS["use_orientation"] is True
