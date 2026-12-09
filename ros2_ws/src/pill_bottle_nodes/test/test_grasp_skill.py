# grasp_skill.pick (what grasp_server runs for a PickBottle goal) and the mission's hand-off to the navigator,
# with fakes. No ROS needed.
import math
from types import SimpleNamespace

from pill_bottle_nodes import grasp_skill
from pill_bottle_nodes.grasp import GRASP_SETTINGS
from pill_bottle_nodes.mission import Mission
from pill_bottle_nodes.world import WorldMemory


def plan(next_step="reach"):
    return SimpleNamespace(success=True, next_step=next_step, message="ok", lift=0.3, lift_clear=0.5, arm_grasp=0.3,
                           arm_pregrasp=0.2, base_translate=0.0, base_rotate=0.0, wrist_yaw=0.0, wrist_pitch=0.0,
                           grasp_depth=0.03, grab="normal")


def state():
    return SimpleNamespace(orientation="upright", position=SimpleNamespace(x=0.6, y=-0.3, z=0.05))


class FakeClient:
    def __init__(self, efforts):
        self.efforts = list(efforts)          # one grip effort per grab
        self.e = 0.0

    def wait_for(self, key, *a, **k):
        return None                           # no claw camera view: refine keeps the head plan

    def snapshot(self, *a, **k):
        return False

    def finger(self):
        return -0.03, self.e

    def plan(self, st):
        return plan()


class FakeTM:
    def __init__(self, efforts, label_status="read"):
        self.c = FakeClient(efforts)
        self.p = dict(GRASP_SETTINGS, hold_test_s=0.0, lift_max=1.05)
        self.moves, self.logs, self.label_status = [], [], label_status

    def say(self, t):
        pass

    def move(self, label, **joints):
        self.moves.append(label)
        if label == "close the claw":
            self.c.e = -self.c.efforts.pop(0)

    def save_log(self, log):
        self.logs.append(log)

    def verify(self):
        return True

    def read_label(self, current, orientation, log):
        return {"status": self.label_status, "fields": {"drug_name": "X"}, "views": 1, "sources": ["gemini"]}

    def stow_for_base(self):
        self.moves.append("stow")


class FakeIO:
    def __init__(self, reach=True, find=True):
        self.s = {"pick_attempts": 3, "verify_pick": True}
        self.reach, self.find = reach, find

    def reacquire(self, xyz):
        return state() if self.find else None

    def reach_plan(self, st):
        return (plan(), st, "") if self.reach else (None, st, "too far")

    def to_odom(self, st):
        return (1.0, 2.0, 0.05)


def test_pick_holds_verifies_reads_label():
    tm = FakeTM([6.6])
    r = grasp_skill.pick(FakeIO(), tm, {"id": "bottle_1", "xyz": (1, 2, 0)})
    assert r["status"] == "picked" and r["outcome"] == "held" and r["verified"] and r["xyz"] == (1.0, 2.0, 0.05)
    assert r["label"]["status"] == "read" and len(tm.logs) == 1


def test_pick_retries_after_a_miss():
    tm = FakeTM([0.1, 6.6])                   # first grab closes on nothing
    r = grasp_skill.pick(FakeIO(), tm, {"id": "b", "xyz": (1, 2, 0)}, read_label=False)
    assert r["status"] == "picked" and r["attempts_used"] == 2 and "open the claw" in tm.moves


def test_pick_gives_up_and_reports():
    assert grasp_skill.pick(FakeIO(), FakeTM([0.1] * 3), {"id": "b", "xyz": (0, 0, 0)})["status"] == "missed"
    assert grasp_skill.pick(FakeIO(find=False), FakeTM([]), {"id": "b", "xyz": (0, 0, 0)})["status"] == "missing"
    r = grasp_skill.pick(FakeIO(reach=False), FakeTM([]), {"id": "b", "xyz": (0, 0, 0)})
    assert r["status"] == "out_of_range" and r["why"] == "too far"


def test_stop_after_plan_moves_nothing_and_grasp_puts_it_back():
    tm = FakeTM([])
    assert grasp_skill.pick(FakeIO(), tm, {"id": "b", "state": state()}, stop_after="plan")["status"] == "planned"
    assert tm.moves == []
    tm = FakeTM([6.6])
    r = grasp_skill.pick(FakeIO(), tm, {"id": "b", "state": state()}, stop_after="grasp", place_back=True)
    assert r["status"] == "picked" and not r["verified"] and "lower onto the surface" in tm.moves


def test_regrasp_failure_is_dropped():
    r = grasp_skill.pick(FakeIO(), FakeTM([6.6], label_status="regrasp_failed"), {"id": "b", "xyz": (0, 0, 0)})
    assert r["status"] == "dropped"


class NavIO:
    """An io with drive_to / move_base, like action_io.ActionIO: the mission must hand driving to it."""

    def __init__(self):
        self.calls = []

    def pose(self):
        return (0.0, 0.0, 0.0)

    def drive_to(self, xy, stand, what, stand_off, obstacles):
        self.calls.append(("drive_to", tuple(xy), what, len(obstacles)))
        return True, "", {"detours": 1, "drives": 3}, [(2.0, 2.0, 0.2)]

    def move_base(self, kind, amount):
        self.calls.append((kind, amount))
        return amount > -0.1, "something 0.10 m behind" if amount <= -0.1 else ""

    def scan_circles(self):
        return []


def test_mission_hands_driving_to_the_navigator():
    io, mem = NavIO(), WorldMemory()
    mem.observe("bottle", (1.0, 0.0, 0.0))
    m = Mission(io, mem, say=lambda t: None)
    ok, why = m.drive_to((1.0, 0.0), what="bottle_1")
    assert ok and io.calls[0] == ("drive_to", (1.0, 0.0), "bottle_1", 1)
    assert m.stats["detours"] == 1 and m.stats["drives"] == 3 and len(mem.of_type("obstacle")) == 1
    assert m._execute([("rotate", math.pi), ("translate", 0.5)]) and m.stats["drives"] == 4
    m.back_up()                                # navigator refuses: something behind
    assert io.calls[-1] == ("translate", -m.s["bin_backup_m"])


def test_knocked_over_between_grabs_is_said_and_replanned():
    tm = FakeTM([0.5, 8.0])                                   # first grab misses, second holds
    said = []
    tm.say = said.append
    io = FakeIO()
    states = iter([state(), SimpleNamespace(orientation="lying", position=SimpleNamespace(x=0.6, y=-0.3, z=0.02))])
    io.reacquire = lambda xyz: next(states)
    r = grasp_skill.pick(io, tm, {"id": "b1", "xyz": (1.0, 2.0, 0.05)}, read_label=False, attempts=3)
    assert r["status"] == "picked" and r["orientation"] == "lying"
    assert any("knocked over now" in t and "replanning" in t for t in said)


def test_claw_hits_the_table_backs_off_lifts_first_and_tries_higher():
    # Dec 9 log: "wrist_extension contact detected" while reaching in -> the whole run stopped
    tm = FakeTM([9.0])
    tm.c.joints = {"joint_lift": 0.684}
    lifts, hit = [], {"n": 0}
    real_move = tm.move

    def move(label, **j):
        if "joint_lift" in j:
            lifts.append((label, j["joint_lift"]))
        if label.startswith("reach in") and hit["n"] == 0:
            hit["n"] += 1
            raise RuntimeError("Move {'wrist_extension': 0.46} failed: driver error 100: wrist_extension contact detected.")
        real_move(label, **j)
    tm.move = move
    r = grasp_skill.pick(FakeIO(), tm, {"id": "b", "xyz": (1.0, 2.0, 0.05)}, read_label=False)
    assert r["status"] == "picked" and r["attempts_used"] == 2
    labels = tm.moves
    i_up = next(i for i, m in enumerate(labels) if m.startswith("lift the claw up off"))
    i_in = next(i for i, m in enumerate(labels) if m == "pull the arm back in")
    assert i_up < i_in                                            # lift off the table BEFORE pulling the arm in
    grab_lifts = [v for lab, v in lifts if lab == "lower to grasp height"]
    assert grab_lifts[1] == grab_lifts[0] + 0.02                  # second try 2 cm higher


def test_cancel_still_stops_the_grab():
    tm = FakeTM([9.0])
    real_move = tm.move

    def move(label, **j):
        if label.startswith("reach in"):
            raise RuntimeError("canceled (stopped at your request)")
        real_move(label, **j)
    tm.move = move
    import pytest
    with pytest.raises(RuntimeError):
        grasp_skill.pick(FakeIO(), tm, {"id": "b", "xyz": (1.0, 2.0, 0.05)}, read_label=False)
