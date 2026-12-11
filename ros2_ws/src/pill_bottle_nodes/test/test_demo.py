# The Friday demo logic (demo.py), the turn-only planner, the accuracy tracker and the node graph, with fakes.
# No ROS needed.
import math

import pytest

from pill_bottle_nodes import accuracy_node, node_graph
from pill_bottle_nodes.demo import Demo, summarize_plan
from pill_bottle_nodes.geometry import PLANNER_SETTINGS, plan_turn_only
from pill_bottle_nodes.orientation_grasp import plan_sequence

G0 = (-0.02, -0.25, 0.40)        # grasp center with the arm in, wrist straight (base_link)
TURN = dict(PLANNER_SETTINGS, base_moves="rotate")


def seq(bottle, orientation="upright", surface=0.0, axis=0.0, p=TURN):
    return plan_sequence(bottle, orientation, surface, axis, 0.0, 0.4, G0, p)


# ---------------- turn-only planner ----------------

def test_turn_only_turns_then_reaches_without_driving():
    s = seq((0.5, 0.25, 0.05))                      # ahead and to the left: needs a turn
    assert s["ok"]
    assert all(st["next_step"] in ("rotate_base", "reach") for st in s["steps"])
    assert s["steps"][0]["next_step"] == "rotate_base"
    assert abs(s["bottle"][0] - G0[0]) < 0.03 and s["bottle"][1] < 0    # on the arm line, arm side
    f = s["final"]
    assert PLANNER_SETTINGS["arm_min_grasp"] <= f["arm_grasp"] - f["grasp_depth"] and f["arm_grasp"] <= PLANNER_SETTINGS["arm_max"]


def test_turn_only_out_of_reach_says_how_far_it_would_move_up():
    s = seq((3.6, 0.0, 0.05))                 # past the 2.5 m it may drive up
    assert not s["ok"]
    f = s["final"]
    assert f["next_step"] == "drive_base" and f["base_translate"] > 0.5
    out = summarize_plan(s, {"orientation": "upright", "surface_z": 0.0})
    assert "would have moved up" in out["text"] and out["move_up_m"] > 0.5


def test_turn_only_too_close_says_back_up():
    out = summarize_plan(seq((0.05, -0.1, 0.05)), {"orientation": "upright", "surface_z": 0.0})
    assert out["back_up_m"] > 0 and "back up" in out["text"]


def test_upright_normal_grab_knocked_over_drop_claw():
    up = summarize_plan(seq((0.0, -0.55, 0.75), surface=0.72), {"orientation": "upright", "surface_z": 0.72})
    assert up["ok"] and up["grab"] == "normal" and "middle of the claw" in up["text"]
    # lying with its axis along the arm line after the turn (bottle straight out to the side: axis along base y)
    down = summarize_plan(seq((0.0, -0.55, 0.02), "lying", 0.0, math.pi / 2),
                          {"orientation": "lying", "surface_z": 0.0})
    assert down["ok"] and down["grab"] == "cap" and "cap" in down["text"]   # floor: by the cap (Dec 10)
    assert down["floor"] and "No backing up" in down["text"]


def test_turn_only_lying_across_the_arm_reports_it():
    p = plan_turn_only((0.0, -0.55, 0.02), "lying", 0.0, 0.0, 0.0, 0.4, G0, TURN)   # axis across the arm
    assert not p["success"] and "beside it" in p["message"]


def test_none_mode_never_turns():
    p = plan_turn_only((0.5, 0.25, 0.05), "upright", 0.0, 0.0, 0.0, 0.4, G0, dict(PLANNER_SETTINGS, base_moves="none"))
    assert not p["success"] and p["next_step"] == "rotate_base"


def test_default_planner_still_drives():
    s = seq((1.6, 0.0, 0.05), p=PLANNER_SETTINGS)
    assert any(st["next_step"] == "drive_base" for st in s["steps"])


# ---------------- the demo ----------------

class FakeIO:
    """A room: bottles and a bin at fixed odom spots; look(pan) sees what's within 25 deg of the pan."""

    def __init__(self, bottles, bin_xyz=(0.0, -1.0, 0.3), pick=None, moved=None):
        self.bottles = {f"b{i}": list(b) for i, b in enumerate(bottles)}
        self.bin = bin_xyz
        self.in_bin = 0
        self.picked = []
        self.pick_result = pick or {}
        self.moved = moved or {}          # bottle key -> new spot after the first pick attempt
        self.looks = 0

    def pose(self):
        return (0.0, 0.0, 0.0)

    def _visible(self, xyz, pan):
        a = math.atan2(xyz[1], xyz[0])
        return abs(math.atan2(math.sin(a - pan), math.cos(a - pan))) < math.radians(25)

    def look(self, pan, tilt=0.0):
        self.looks += 1
        out = [("bottle", tuple(v), {"orientation": "upright", "surface_z": 0.0}) for v in self.bottles.values()
               if self._visible(v, pan)]
        if self.bin and self._visible(self.bin, pan):
            out.append(("bin", self.bin, {"rim_z": 0.3}))
        return out

    def _key(self, xyz):
        return min(self.bottles, key=lambda k: math.hypot(self.bottles[k][0] - xyz[0], self.bottles[k][1] - xyz[1]))

    def pick(self, item, attempts=0):
        k = self._key(item["xyz"])
        if k in self.moved:
            self.bottles[k] = list(self.moved.pop(k))
            return {"status": "missing", "why": "not at the saved spot"}
        if math.hypot(self.bottles[k][0] - item["xyz"][0], self.bottles[k][1] - item["xyz"][1]) > 0.3:
            return {"status": "missing"}
        r = dict({"status": "picked", "verified": True, "attempts_used": 1}, **self.pick_result.get(k, {}))
        if r["status"] == "picked":
            self.picked.append(k)
            del self.bottles[k]
        return r

    def drop(self, b):
        self.in_bin += 1
        return True

    def count_in_bin(self, b):
        return self.in_bin

    def plan_for(self, item):
        rel = item["xyz"]
        return seq((rel[0], rel[1], rel[2]))


def test_survey_finds_each_bottle_then_the_bin_and_orders_far_first():
    io = FakeIO([(0.8, 0.0, 0.05), (0.4, -0.6, 0.05), (-0.5, -0.5, 0.05)], bin_xyz=(0.0, -1.0, 0.3))
    lines = []
    d = Demo(io, 3, 1, say=lines.append)
    c = d.survey()
    assert c["bottles_seen"] == 3 and c["bin_seen"] == 1 and c["bottles_ok"] and c["bin_ok"]
    text = "\n".join(lines)
    # Dec 9 order: the bin first, then the bottles
    assert text.index("Bin at") < text.index("Bottle 1 of 3") < text.index("Bottle 2 of 3") < text.index("Bottle 3 of 3")
    far = [d.mem.get(i)["xyz"] for i in d.order]
    dist = [math.hypot(x - 0.0, y + 1.0) for x, y, _ in far]
    assert dist == sorted(dist, reverse=True)
    assert any("Bin:" in ln for ln in d.coordinates())


def test_full_demo_bins_everything_and_succeeds():
    io = FakeIO([(0.8, 0.0, 0.05), (0.4, -0.6, 0.05)])
    d = Demo(io, 2, 1, say=lambda t: None)
    assert d.run() == "SUCCESS"
    assert io.in_bin == 2 and d.mem.bin_camera_count == 2
    assert all(b.get("verified_in_claw") and b.get("seen_in_bin") for b in d.bottles(("in_bin",)))


def test_missing_bottle_is_reported():
    io = FakeIO([(0.8, 0.0, 0.05)])
    d = Demo(io, 2, 1, say=lambda t: None)
    assert d.run() == "MISS"
    assert any("never seen" in ln for ln in d.report())


def test_failed_grab_is_reported_and_others_continue():
    io = FakeIO([(0.8, 0.0, 0.05), (0.4, -0.6, 0.05)], pick={"b0": {"status": "missed", "why": "3 grabs missed"}})
    d = Demo(io, 2, 1, say=lambda t: None)
    assert d.run() == "MISS"
    assert io.in_bin == 1
    assert any("MISSED" in ln and "3 grabs missed" in ln for ln in d.report())


def test_moved_bottle_is_found_again_and_picked():
    io = FakeIO([(0.8, 0.0, 0.05)], moved={"b0": (0.5, -0.45, 0.05)})
    lines = []
    d = Demo(io, 1, 1, say=lines.append)
    assert d.run() == "SUCCESS"
    assert any("replanning" in ln for ln in lines)
    assert len(d.bottles()) == 1


def test_no_bin_on_purpose_is_a_success_for_t2():
    io = FakeIO([(0.8, 0.0, 0.05)], bin_xyz=None)
    lines = []
    d = Demo(io, 1, 0, say=lines.append)
    c = d.survey()
    assert c["bin_ok"] and c["bottles_ok"]
    assert any("that's right" in ln for ln in lines)


def test_no_bin_means_nothing_is_picked():
    io = FakeIO([(0.8, 0.0, 0.05)], bin_xyz=None)
    d = Demo(io, 1, 1, say=lambda t: None)
    d.survey()
    d.act()
    assert io.picked == []


def test_extra_bottle_is_noted_and_left():
    io = FakeIO([(0.8, 0.0, 0.05), (0.4, -0.6, 0.05)])
    d = Demo(io, 1, 1, {"full_sweep": True}, say=lambda t: None)     # T2 sweeps all the way round
    c = d.survey()
    assert c["extra_bottles"] == 1 and not c["bottles_ok"]


# ---------------- accuracy + graph ----------------

def test_accuracy_counts_success_only(tmp_path):
    d = str(tmp_path)
    accuracy_node.append("T2", "SUCCESS", "0b_0bin", results_dir=d)       # nothing out on purpose -> SUCCESS
    accuracy_node.append("T2", "NOT_FOUND", "3b_1bin", results_dir=d)
    accuracy_node.append("DEMO", "SUCCESS", "3_table", {"in_bin": 3}, results_dir=d)
    data = accuracy_node.load(d)
    s = accuracy_node.summary(data)
    assert s["T2"]["n"] == 2 and s["T2"]["successes"] == 1 and s["T2"]["rate"] == 0.5
    text = accuracy_node.table(s, data)
    assert "Demo runs" in text and "3_table" in text
    with pytest.raises(ValueError):
        accuracy_node.append("T2", "GREAT", results_dir=d)


def test_node_graph_edges_and_outputs():
    g = {"/camera_throttle": {"pub": [("/camera_throttled/color/image_raw", "")], "sub": [], "srv": [],
                              "act_srv": [], "act_cli": []},
         "/bottle_detector": {"pub": [("/pill_bottle/detections", "")], "sub": [("/camera_throttled/color/image_raw", "")],
                              "srv": [], "act_srv": [], "act_cli": []},
         "/look_server": {"pub": [], "sub": [("/pill_bottle/detections", "")], "srv": [],
                          "act_srv": [("/pill_bottle/look", "")], "act_cli": []},
         "/demo": {"pub": [], "sub": [], "srv": [], "act_srv": [], "act_cli": [("/pill_bottle/look", "")]}}
    e = node_graph.edges(g)
    assert ("/camera_throttle", "/bottle_detector", "/camera_throttled/color/image_raw", "topic") in e
    assert ("/demo", "/look_server", "/pill_bottle/look", "action") in e
    assert "cluster_robot" in node_graph.to_dot(g)
    assert "flowchart LR" in node_graph.to_html(g)
    assert node_graph.where("/camera_throttle") == "robot"


def test_recorder_frame():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    try:
        from pill_bottle_nodes.demo_recorder import compose, srt_time
    except ImportError:
        pytest.skip("no rclpy here")
    f = compose(np.zeros((640, 360, 3), np.uint8), np.zeros((480, 640, 3), np.uint8), ["a", "b"], "DEMO", 3.2)
    assert f.shape == (720, 1280, 3)
    assert srt_time(61.5) == "00:01:01,500"


def test_bottle_already_in_the_bin_counts_and_is_left_there():
    # the table in the Dec 9 run: 2 bottles out, 1 inside the bin, "3 bottles" entered
    io = FakeIO([(-0.30, -0.79, 0.76), (-0.54, -0.73, 0.77), (0.11, -0.75, 0.80)], bin_xyz=(0.11, -0.78, 0.87))
    io.in_bin = 1                     # the head camera counts the one already inside
    lines = []
    d = Demo(io, 3, 1, say=lines.append)
    c = d.survey()
    assert c["bottles_seen"] == 3 and c["bottles_already_in_bin"] == 1 and c["bottles_out"] == 2
    assert c["bottles_ok"] and c["bin_ok"]
    assert any("Pill bottle #1 spotted in bin at" in ln for ln in lines)
    d.act()
    d.final_check()
    assert io.in_bin == 3 and d.outcome() == "SUCCESS"


def test_bottle_beside_the_bin_is_not_in_it_when_the_camera_says_so():
    # Dec 9 T1a: a bottle 0.19 m from the bin's center was dropped as "in the bin"
    class IO(FakeIO):
        def look(self, pan, tilt=0.0):
            return [(k, x, dict(e, in_bin=False) if k == "bottle" else e) for k, x, e in super().look(pan)]
    io = IO([(0.03, -0.65, 0.75), (-0.33, -0.70, 0.76), (-0.47, -0.63, 0.76)], bin_xyz=(-0.25, -0.87, 0.87))
    d = Demo(io, 3, 1, say=lambda t: None)
    c = d.survey()
    assert c["bottles_out"] == 3 and c["bottles_already_in_bin"] == 0


def test_plan_steps_are_printed_one_per_line():
    io = FakeIO([(0.0, -0.55, 0.75)], bin_xyz=(0.6, -0.6, 0.3))
    lines = []
    d = Demo(io, 1, 1, say=lines.append)
    d.survey()
    d.plan_all()
    assert any(ln.strip().startswith("1. It's upright") for ln in lines)
    assert any("Normal grab" in ln or "Drop the claw" in ln for ln in lines)


def test_bin_seen_after_the_bottle_only_moves_it_in_without_a_camera_answer():
    from pill_bottle_nodes.world_robot import bottle_in_bin_box
    assert bottle_in_bin_box((110, 110, 140, 170), (100, 100, 300, 200), 1.0, 0.9)        # inside, behind the wall
    assert not bottle_in_bin_box((110, 110, 140, 170), (100, 100, 300, 200), 0.7, 0.9)    # in front of the bin
    assert not bottle_in_bin_box((60, 110, 110, 170), (100, 100, 300, 200), 1.0, 0.9)     # beside it


def test_hunt_picks_up_each_group_as_it_finds_it():
    io = FakeIO([(0.8, 0.0, 0.05), (0.75, -0.15, 0.05), (-0.5, -0.5, 0.05)])
    lines = []
    d = Demo(io, 3, 1, say=lines.append)
    d.hunt()
    d.final_check()
    text = "\n".join(lines)
    # the two near pan 0 are picked before the third one is even seen
    assert text.index("Checking the area") < text.index("[1]") < text.index("Bottle 3 of 3")
    assert io.in_bin == 3 and d.outcome() == "SUCCESS"


def test_look_picture_is_labelled_and_blur_is_measured():
    np = pytest.importorskip("numpy")
    cv2 = pytest.importorskip("cv2")
    try:
        from pill_bottle_nodes.look_server import label_picture, sharpness
    except ImportError:
        pytest.skip("no ROS here")
    img = (np.random.default_rng(0).random((480, 640, 3)) * 255).astype(np.uint8)
    found = [("bottle", (0, 0, 0), (-0.3, -0.62, 0.76), {"orientation": "upright", "in_bin": False}),
             ("bin", (0, 0, 0), (0.11, -0.78, 0.87), {})]
    out = label_picture(img, None, found)
    assert out.shape[0] > 640 and out.shape[1] == 480          # rotated upright + a text bar
    assert sharpness(img) > sharpness(cv2.GaussianBlur(img, (15, 15), 5))


def test_floor_pass_finds_a_bottle_the_table_sweep_cant_see():
    class IO(FakeIO):
        def look(self, pan, tilt=0.0):
            out = super().look(pan)
            # the floor bottle (z < 0.1) only shows up with the camera tilted down
            return [o for o in out if o[0] != "bottle" or o[1][2] > 0.1 or tilt < -0.5]
    io = IO([(0.0, -0.6, 0.76), (0.5, -0.4, 0.02)], bin_xyz=(-0.4, -0.8, 0.3))
    lines = []
    d = Demo(io, 2, 1, say=lines.append)
    d.hunt()
    d.final_check()
    assert any("Checking the floor" in ln for ln in lines)
    assert io.in_bin == 2 and d.outcome() == "SUCCESS"


def test_two_bottles_side_by_side_are_two_bottles():
    # 8 cm apart, both in the same picture: the 15 cm "same bottle" radius must not merge them
    io = FakeIO([(0.0, -0.60, 0.76), (0.08, -0.60, 0.76)], bin_xyz=(-0.4, -0.8, 0.3))
    d = Demo(io, 2, 1, say=lambda t: None)
    c = d.survey()
    assert c["bottles_out"] == 2


def test_bin_out_of_range_stops_before_grabbing():
    class IO(FakeIO):
        def bin_reach(self, b):
            return False, 2.9, ""           # past the 2.5 m it may drive up
    io = IO([(0.0, -0.6, 0.76)], bin_xyz=(1.2, -0.2, 0.3))
    lines = []
    d = Demo(io, 1, 1, say=lines.append)
    d.hunt()
    assert io.picked == [] and any("bin is OUT OF RANGE" in ln for ln in lines)
    assert any("bin is out of range" in ln for ln in d.report())


def test_stops_if_it_cant_drop_the_bottle_it_holds():
    class IO(FakeIO):
        def drop(self, b):
            return False
    io = IO([(0.0, -0.6, 0.76), (0.3, -0.5, 0.76)])
    lines = []
    d = Demo(io, 2, 1, say=lines.append)
    d.hunt()
    assert len(io.picked) == 1 and any("STOPPING" in ln for ln in lines)


class BinIO(FakeIO):
    """Robot that can drive up and aim at a spot; bottles near the bin center are IN it."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.drove = []

    def look(self, pan, tilt=0.0):
        out = []
        for kind, x, e in super().look(pan):
            if kind == "bottle":
                e = dict(e, in_bin=bool(self.bin) and math.hypot(x[0] - self.bin[0], x[1] - self.bin[1]) < 0.12)
            out.append((kind, x, e))
        return out

    def look_near(self, xyz, r):
        return [o for o in self.look(math.atan2(xyz[1], xyz[0])) if math.hypot(o[1][0] - xyz[0], o[1][1] - xyz[1]) <= r]

    def drive_toward(self, xyz, keep, max_m):
        self.drove.append(xyz)
        return 0.2

    def back_up(self, d):
        self.backed = getattr(self, "backed", []) + [round(d, 2)]

    def go_to(self, xy, max_m=0.6):
        self.went = getattr(self, "went", []) + [xy]
        return 0.3


def test_t1b_drives_up_to_the_bin_and_lists_whats_in_it_before_picking():
    io = BinIO([(0.0, -0.6, 0.76), (0.62, -0.42, 0.80)], bin_xyz=(0.6, -0.4, 0.85))
    io.in_bin = 1
    lines = []
    d = Demo(io, 2, 1, say=lines.append)
    d.hunt()
    d.final_check()
    text = "\n".join(lines)
    assert io.drove and "Drove up 0.20 m to the bin" in text
    assert "Pill bottle #1 spotted in bin at: (+0.62, -0.42, +0.80) m" in text
    assert text.index("spotted in bin") < text.index("[1]")              # checked the bin before picking anything
    assert io.picked == ["b0"] and d.outcome() == "SUCCESS"


def test_lost_bottle_is_found_on_the_floor():
    class IO(BinIO):
        def look(self, pan, tilt=0.0):
            # a bottle on the floor only shows up with the camera tilted down
            return [o for o in super().look(pan, tilt) if o[0] != "bottle" or o[1][2] > 0.1 or tilt < -0.5]

        def look_near(self, xyz, r):      # like look_server.near_target: aim at it (tilting down), then a bit either side
            for dp in (0.0, 0.3, -0.3):
                seen = [o for o in self.look(math.atan2(xyz[1], xyz[0]) + dp, -0.8 if xyz[2] < 0.3 else 0.0)
                        if math.hypot(o[1][0] - xyz[0], o[1][1] - xyz[1]) <= r]
                if seen:
                    return seen
            return []
    io = IO([(0.0, -0.6, 0.76)], bin_xyz=(0.6, -0.4, 0.85), moved={"b0": (0.3, -0.5, 0.02)})   # knocked onto the floor
    lines = []
    d = Demo(io, 1, 1, say=lines.append)
    d.hunt()
    assert any("found it at (+0.30, -0.50, +0.02)" in ln for ln in lines)
    assert io.in_bin == 1


def test_reset_pose_puts_everything_back():
    from pill_bottle_nodes.demo_node import reset_pose

    class TM:
        p = {"wrist_stow": 3.0, "look_lift": 0.25, "gripper_open": 0.10}
        moves = []

        def move(self, label, **j):
            self.moves.append(j)
    tm = TM()
    reset_pose(tm)
    got = {k: v for m in tm.moves for k, v in m.items()}
    assert got == {"wrist_extension": 0.0, "joint_wrist_yaw": 3.0, "joint_wrist_pitch": 0.0, "joint_lift": 0.25,
                   "gripper_aperture": 0.10, "joint_head_pan": 0.0, "joint_head_tilt": 0.0}
    assert list(tm.moves[0]) == ["wrist_extension"]            # arm in first, then everything else


def test_t1b_backs_up_first_and_after_looking_into_the_bin():
    io = BinIO([(0.0, -0.6, 0.76)], bin_xyz=(0.6, -0.4, 0.85))
    lines = []
    d = Demo(io, 1, 1, say=lines.append)
    d.hunt()
    text = "\n".join(lines)
    assert io.backed == [0.2, 0.2]                      # at the start (floor check), and after the close look in the bin
    assert text.index("Backed up 0.20 m first") < text.index("Drove up 0.20 m to the bin") < text.index("Backed up 0.20 m again")


def test_bottle_behind_the_bin_is_approached_from_another_angle():
    io = BinIO([(0.85, -0.15, 0.76)], bin_xyz=(0.55, -0.10, 0.85))   # bin right between the robot and the bottle
    lines = []
    d = Demo(io, 1, 1, say=lines.append)
    d.survey()
    assert d.bin_in_the_way((0.0, 0.0), (0.85, -0.15))
    it = d.mem.get(d.order[0])
    assert d.avoid_bin(it)
    spot = io.went[0]
    assert not d.bin_in_the_way(spot, it["xyz"])                         # the new angle is clear of the bin
    assert math.hypot(spot[0] - 0.55, spot[1] + 0.10) > 0.45            # and it doesn't park on top of the bin
    assert any("moving round to come in from" in ln for ln in lines)


def test_bottle_beside_the_bin_but_clear_path_doesnt_move():
    io = BinIO([(0.0, -0.6, 0.76)], bin_xyz=(0.6, -0.4, 0.85))
    d = Demo(io, 1, 1, say=lambda t: None)
    d.survey()
    assert d.avoid_bin(d.mem.get(d.order[0])) and not getattr(io, "went", [])


def test_bottle_in_the_bin_counts_even_when_the_camera_misses_the_bin_box():
    # Dec 9 T1b: one bottle sat in the bin, the camera's bin box was cut off up close -> "0 in the bin"
    class IO(FakeIO):
        def look(self, pan, tilt=0.0):
            return [(k, x, dict(e, in_bin=False) if k == "bottle" else e) for k, x, e in super().look(pan)]
    io = IO([(-0.30, -0.79, 0.76), (-0.54, -0.73, 0.77), (0.13, -0.80, 0.80)], bin_xyz=(0.11, -0.78, 0.87))
    lines = []
    d = Demo(io, 3, 1, say=lines.append)
    c = d.survey()
    assert c["bottles_already_in_bin"] == 1 and c["bottles_out"] == 2
    assert any("Pill bottle #1 spotted in bin at" in ln for ln in lines)


def test_lost_bottle_is_searched_for_only_where_it_was():
    # Dec 9: a bottle on the floor was "lost" and the robot looked all over the room
    class IO(BinIO):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.near_calls, self.looks = [], 0

        def look(self, pan, tilt=0.0):
            self.looks += 1
            return super().look(pan, tilt)

        def look_near(self, xyz, r):
            self.near_calls.append((tuple(round(v, 2) for v in xyz), r))
            return [("bottle", (xyz[0] + 0.25, xyz[1], 0.04), {"orientation": "lying", "in_bin": False})]

    io = IO([(0.6, -0.3, 0.04)], bin_xyz=(0.1, -0.9, 0.87))
    lines = []
    d = Demo(io, 1, 1, say=lines.append)
    d._take("bottle", (0.6, -0.3, 0.04), {"orientation": "lying"})
    it = d.bottles()[0]
    looks_before = io.looks
    assert d.relocate(it)
    assert io.looks == looks_before                       # no room-wide sweep
    assert io.near_calls[0][0] == (0.6, -0.3, 0.04)       # straight at its last spot
    assert abs(it["xyz"][0] - 0.85) < 0.01


def test_lost_floor_bottle_too_close_backs_up_first():
    class IO(BinIO):
        def look_near(self, xyz, r):
            return []
    io = IO([(0.3, -0.1, 0.04)], bin_xyz=(0.1, -0.9, 0.87))
    d = Demo(io, 1, 1, say=lambda t: None)
    d._take("bottle", (0.3, -0.1, 0.04), {"orientation": "lying"})
    assert not d.relocate(d.bottles()[0])
    assert getattr(io, "backed", [])


def test_bottle_knocked_off_the_table_is_looked_for_on_the_floor_under_it():
    class IO(BinIO):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.near_calls = []

        def look_near(self, xyz, r):
            self.near_calls.append(round(xyz[2], 2))
            return [] if xyz[2] > 0.3 else [("bottle", (xyz[0] + 0.1, xyz[1], 0.03), {"orientation": "lying"})]
    io = IO([(0.7, -0.4, 0.76)], bin_xyz=(0.1, -0.9, 0.87))
    d = Demo(io, 1, 1, say=lambda t: None)
    d._take("bottle", (0.7, -0.4, 0.76), {"orientation": "upright"})
    assert d.relocate(d.bottles()[0])
    assert io.near_calls == [0.76, 0.03]



def test_bin_farther_off_is_driven_to_not_called_out_of_range():
    # Dec 9: started 20 cm farther back -> "out of reach". Where it starts shouldn't matter.
    class IO(FakeIO):
        def bin_reach(self, b):
            return False, 0.75, ""
    io = IO([(0.0, -0.6, 0.76)], bin_xyz=(1.2, -0.2, 0.3))
    lines = []
    d = Demo(io, 1, 1, say=lines.append)
    d.hunt()
    assert io.picked == ["b0"] and not any("OUT OF RANGE" in ln for ln in lines)


def test_pick_is_told_where_the_other_bottles_are():
    # Dec 9: it went for the knocked-over bottle and grabbed the upright one next to it
    class IO(BinIO):
        def pick(self, item, attempts=0):
            self.avoid_seen = getattr(self, "avoid_seen", []) + [(item["id"], list(item.get("avoid", [])))]
            return super().pick(item, attempts)
    io = IO([(0.0, -0.6, 0.76), (0.25, -0.6, 0.76)], bin_xyz=(0.6, -0.4, 0.85))
    d = Demo(io, 2, 1, say=lambda t: None)
    d.hunt()
    first_id, first_avoid = io.avoid_seen[0]
    assert len(first_avoid) == 1                       # the other bottle, still out
    assert io.avoid_seen[1][1] == []                   # the first one is in the bin now: nothing to avoid



def test_t2_order_bin_then_inside_then_out_and_no_floor_once_all_found():
    # Dec 9 T2: two bottles side by side in the bin were called a false positive; the floor was checked anyway
    class IO(FakeIO):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.tilts = []

        def look(self, pan, tilt=0.0):
            self.tilts.append(tilt)
            return [(k, x, dict(e, in_bin=False) if k == "bottle" else e) for k, x, e in super().look(pan)]
    io = IO([(0.10, -0.80, 0.80), (0.14, -0.77, 0.80), (0.5, -0.6, 0.76)], bin_xyz=(0.11, -0.78, 0.87))
    io.in_bin = 2                    # the head camera counts both, even where their spots merge
    lines = []
    d = Demo(io, 3, 1, say=lines.append)
    c = d.survey()
    assert c["bottles_already_in_bin"] == 2 and c["bottles_out"] == 1 and c["extra_bottles"] == 0 and c["bottles_ok"]
    text = "\n".join(lines)
    assert text.index("Bin at") < text.index("Checked the bin") < text.index("Bottle 3 of 3")
    assert "Checking the floor" not in text and all(t == 0.0 for t in io.tilts)
    assert not getattr(io, "backed", None) and not getattr(io, "drove", None)   # T2: the base never moves


def test_no_floor_when_you_say_no():
    io = BinIO([(0.0, -0.6, 0.76)], bin_xyz=(0.6, -0.4, 0.85))
    lines = []
    d = Demo(io, 3, 1, {"check_floor": False}, say=lines.append)
    d.hunt()
    text = "\n".join(lines)
    assert "Backed up 0.20 m first" not in text and "Checking the floor" not in text
    assert "Not checking the floor (you said no)." in text


def test_knocked_over_left_alone_when_you_say_no():
    io = BinIO([(0.0, -0.6, 0.76)], bin_xyz=(0.6, -0.4, 0.85))
    lines = []
    d = Demo(io, 1, 1, {"knocked_over": False}, say=lines.append)
    d._take("bin", (0.6, -0.4, 0.85), {"rim_z": 0.85})
    it = d._take("bottle", (0.0, -0.6, 0.76), {"orientation": "lying", "surface_z": 0.70})
    d.fetch(it, 1)
    assert any("is knocked over: leaving it" in ln for ln in lines) and io.picked == []
    assert d.mem.get(it["id"])["status"] == "not_picked"


def test_a_failed_move_skips_that_bottle_and_carries_on():
    class IO(BinIO):
        def pick(self, item, attempts=0):
            if not getattr(self, "boom", False):
                self.boom = True
                raise RuntimeError("Move failed: driver error 100: wrist_extension contact detected.")
            return super().pick(item, attempts)
    io = IO([(0.0, -0.6, 0.76), (0.3, -0.6, 0.76)], bin_xyz=(0.6, -0.4, 0.85))
    lines = []
    d = Demo(io, 2, 1, say=lines.append)
    d.hunt()
    assert any("Skipping this one and carrying on" in ln for ln in lines) and len(io.picked) == 1


def test_results_numbers_and_report(tmp_path, monkeypatch):
    """The Dec 9 results format: a demo run's numbers, then the report adds them up."""
    import importlib
    import os
    import sys
    from pill_bottle_nodes.demo_node import results_metrics
    io = BinIO([(0.0, -0.6, 0.76), (0.3, -0.6, 0.76)], bin_xyz=(0.6, -0.4, 0.85))
    d = Demo(io, 2, 1, say=lambda t: None)
    d.hunt()
    d.final_check()
    m = results_metrics(d, 2, 1, 0, 0, d.counts())
    assert m["expected_bottles"] == 2 and m["seen_bottles"] == 2 and m["first_plan_ok"] + m["replan_ok"] == 2
    assert m["true_upright"] == 2 and m["called_upright"] == 2 and m["true_knocked"] == 0

    monkeypatch.setenv("STRETCH_TEST_RESULTS", str(tmp_path))
    testing = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "testing")
    sys.path.insert(0, os.path.abspath(testing))
    import test_logger
    importlib.reload(test_logger)
    test_logger.TestLogger("DEMO", "Demo").log("SUCCESS", "2b_bin_0in", m)
    bad = dict(m, seen_bottles=1, called_knocked=0, true_knocked=1, true_upright=1, called_upright=1, hits=1,
               first_plan_ok=0, replan_ok=1)
    test_logger.TestLogger("DEMO", "Demo").log("MISS", "2b_bin_0in", bad)
    import results_report
    importlib.reload(results_report)
    text = results_report.report("DEMO", results_report.load("DEMO"))
    assert "Passes: 1  Fails: 1" in text and "Success Rate of 2 Runs: 1/2 (50%)" in text
    assert "Pill Bottle Spotting Accuracy: 3/4 (75%)" in text
    assert "Knocked Over: 0/1 (0%)" in text and "Up Right: 3/3 (100%)" in text
    assert "NOT counted as a fail): 1" in text and "# of Original Plan Working: 2" in text and "# of Replans Success: 1" in text


def _bin_bottle_room():
    # Dec 10: a bottle already sitting in the bin was counted as one of the bottles to get, so the robot thought it
    # was done (and once merged it with a bottle next to the bin). 2 bottles out, 1 extra already in the bin.
    io = FakeIO([(0.8, 0.0, 0.05), (0.0, -1.0, 0.3), (-0.87, -0.5, 0.05)], bin_xyz=(0.0, -1.0, 0.3))
    io.in_bin = 1
    return io


def test_demo_bottle_already_in_the_bin_never_stops_the_search():
    io = _bin_bottle_room()
    lines = []
    d = Demo(io, 2, 1, {"user_inside": 0}, say=lines.append)
    d.hunt()
    d.final_check()
    assert sorted(io.picked) == ["b0", "b2"]                 # both bottles OUTSIDE the bin, not the one in it
    assert len(d.bottles(("in_bin",))) == 2 and d.outcome() == "SUCCESS"


def test_demo_success_even_if_the_bin_count_is_low():
    io = FakeIO([(0.8, 0.0, 0.05), (0.4, -0.6, 0.05)])
    d = Demo(io, 2, 1, {"user_inside": 0}, say=lambda t: None)
    d.hunt()
    io.in_bin = 1                                            # two stacked in the bin look like one
    d.final_check()
    assert d.outcome() == "SUCCESS"


def test_demo_never_looks_down_into_the_bin():
    # Dec 11: looking down into the bin was unreliable; the demo uses your answer and counts its own drops
    io = FakeIO([(0.8, 0.0, 0.05), (0.4, -0.6, 0.05)])
    calls = []
    real = io.count_in_bin
    io.count_in_bin = lambda b: (calls.append(1), real(b))[1]
    d = Demo(io, 2, 1, {"user_inside": 0}, say=lambda t: None)
    d.hunt()
    d.final_check()
    assert calls == [] and len(d.bottles(("in_bin",))) == 2 and d.outcome() == "SUCCESS"


def test_demo_orientation_off_means_upright_and_no_word(monkeypatch):
    """Dec 11: upright bottles were called knocked over in the demo; PILL_ORIENTATION=off removes it."""
    import importlib
    import pill_bottle_nodes.demo as dm
    monkeypatch.setattr(dm, "SHOW_ORIENTATION", False)
    it = {"orientation": "lying"}
    assert dm.orient_text(it, ", ") == ""
    monkeypatch.setattr(dm, "SHOW_ORIENTATION", True)
    assert dm.orient_text(it, ", ") == ", knocked over"
