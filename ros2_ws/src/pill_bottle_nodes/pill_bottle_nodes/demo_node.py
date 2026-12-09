# demo_node.py: the Friday demo and its tests. All of them are ACTION CLIENTS (they run on the LAPTOP): the robot
# work is done by look_server (Look, CountBin) and grasp_server (PickBottle, DropInBin), and only the base TURNS
# (base_moves:=rotate). Every line they print also goes out on /pill_bottle/demo_status (std_msgs/String), which
# demo_recorder puts on the video, and every run is logged for accuracy_node (~/stretch_test_results/<ID>.csv).
#
#   ros2 run pill_bottle_nodes demo            the whole demo: count -> look -> plan -> pick/drop each -> check
#   ros2 run pill_bottle_nodes t1a_plan        T1a: find the bottles + bin and say the plan for each (nothing moves
#                                              but the head)
#   ros2 run pill_bottle_nodes t1b_act         T1b: T1a, then carry the plan out (replans if a bottle moved)
#   ros2 run pill_bottle_nodes t2_count        T2: sequential look-around; bottles seen vs how many you said, and
#                                              the bin (1 unless you say 0; none there on purpose = SUCCESS)
#   ros2 run pill_bottle_nodes test_grip_see   gripper test: does it see the bottle? then grab it (and put it back)
#   ros2 run pill_bottle_nodes test_grip_orientation
#                                              does it see it, upright or knocked over, which grab -> grab it
# Options: -p confirm:=true (ask before each move), -p pick_tries:=3, -p repo_testing_dir:=~/stretch2pillbottlesort/testing
import json
import os
import time

from .demo import DEMO_SETTINGS, GRAB_TEXT, Demo, orientation_word, summarize_plan

OUT = os.path.expanduser("~/pill_tests")
EXTRA = dict(DEMO_SETTINGS, trials=5, repo_testing_dir="~/stretch2pillbottlesort/testing", read_label=False,
             base_moves="rotate", require_lidar=False)


class Status:
    """Prints a line and publishes it on /pill_bottle/demo_status (for demo_recorder's video)."""

    def __init__(self, tm):
        from std_msgs.msg import String
        self.String = String
        self.pub = tm.c.create_publisher(String, "/pill_bottle/demo_status", 10)
        tm.say = self.say            # everything ActionIO / TaskManager says goes out too

    def say(self, text):
        print(text, flush=True)
        m = self.String()
        m.data = str(text)
        self.pub.publish(m)

    def start(self, name):
        self.say(f"RUN_START {name}")
        time.sleep(0.5)

    def end(self, outcome):
        self.say(f"RUN_END {outcome}")


def _setup(name):
    from .action_io import ActionIO
    from .testers_world import make_tm
    from .world import WORLD_SETTINGS
    from .world_robot import ROBOT_WORLD_SETTINGS
    # max_base_turns 1: the gripper tests' search (tm.find) doesn't spin the base round when nothing is out
    tm = make_tm(name, {**ROBOT_WORLD_SETTINGS, **WORLD_SETTINGS, **EXTRA}, {"max_base_turns": 1, "read_label": False})
    st = Status(tm)
    io = ActionIO(tm, tm.p)
    return tm, st, io


def _counts_from_user(default_bottles=3):
    from .testers_world import ask_line
    n = int(ask_line("How many pill bottles are out?", str(default_bottles)))
    bins = int(ask_line("How many bins are out? (1, or 0 to check it says there's none)", "1"))
    return n, bins


def _save(folder, demo, extra=None):
    os.makedirs(folder, exist_ok=True)
    demo.mem.save(os.path.join(folder, "world.json"))
    with open(os.path.join(folder, "report.txt"), "w") as f:
        f.write("\n".join(demo.report()) + "\n\nLog:\n" + "\n".join(f"{t} {x}" for t, x in demo.events))
    if extra:
        with open(os.path.join(folder, "plans.json"), "w") as f:
            json.dump(extra, f, indent=1, default=str)


def _log(tm, test_id, name, outcome, cond, metrics, notes=""):
    from .testers import _results_logger
    logger = _results_logger(tm.p["repo_testing_dir"], test_id, name)
    print(f"-> {test_id}: {outcome} {metrics}")
    if logger:
        logger.log(outcome, cond, metrics, notes=notes)


def _go(name, fn):
    tm, st, io = _setup(name)
    from .testers_world import _run
    _run(lambda: fn(tm, st, io), tm)


# =====================================================================================================
# the demo, T1a, T1b
# =====================================================================================================

def _demo(tm, st, io, test_id, act):
    from .testers_world import ask_line, stamp, yes
    if not tm.c.wait_joints():
        print("No /joint_states. Start the robot first (./run_robot.sh demo).")
        return
    n, bins = _counts_from_user()
    cond = ask_line("Condition (e.g. 3_table_upright, 2_floor_mixed, 3_one_out_of_reach)", f"{n}_bottles")
    if act and not tm.p["confirm"] and not yes("The arm and the base (turning only) will move on their own. Area "
                                               "clear, hand on the runstop. Start?", False):
        return
    st.start(f"{test_id}_{cond}")
    t0 = time.time()
    demo = Demo(io, n, bins, tm.p, st.say)
    folder = os.path.join(OUT, f"{test_id}_{stamp()}")
    outcome = "ERROR"
    try:
        tm.stow_for_base()
        demo.survey()
        plans = demo.plan_all()
        if act:
            demo.act()
            demo.final_check()
        for line in demo.report():
            st.say(line)
        c = demo.counts()
        if act:
            outcome = demo.outcome()
        elif c["bottles_seen"] < n or (bins and not c["bin_seen"]):
            outcome = "NOT_FOUND"
        elif c["extra_bottles"] or (bins == 0 and c["bin_seen"]):
            outcome = "FALSE_POSITIVE"
        else:                          # counts right (a bin left out on purpose and not seen counts as right)
            outcome = "SUCCESS"
            if plans and not yes("Do the orientations and plans look right?", True):
                outcome = "MISS"
    finally:
        _save(folder, demo, {k: v for k, v in demo.plans.items()})
        st.end(outcome)
    c = demo.counts()
    m = {"bottles_expected": n, "bottles_seen": c["bottles_seen"], "extra_bottles": c["extra_bottles"],
         "bins_expected": bins, "bin_seen": c["bin_seen"], "planned_ok": sum(1 for p in demo.plans.values() if p["ok"]),
         "out_of_range": sum(1 for p in demo.plans.values() if p["move_up_m"] > 0),
         "total_time_s": round(time.time() - t0)}
    if act:
        m.update(in_bin=len(demo.bottles(("in_bin",))), bin_camera_count=demo.mem.bin_camera_count,
                 verified_in_claw=sum(1 for b in demo.bottles() if b.get("verified_in_claw")),
                 seen_in_bin=sum(1 for b in demo.bottles() if b.get("seen_in_bin")))
        if yes("Did the robot hit anything / knock a bottle over?"):
            outcome = "COLLISION"
    names = {"DEMO": "Friday demo (turn only)", "T1a": "Find bottles + bin and plan each grab",
             "T1b": "Carry out the plan (pick, check, bin, check)"}
    _log(tm, test_id, names[test_id], outcome, cond, m, notes=f"report: {folder}")
    print(f"Saved the report in {folder}")


def demo():
    """The Friday demo: ask the counts, look, plan, pick each (farthest from the bin first), bin it, check."""
    _go("demo", lambda tm, st, io: _demo(tm, st, io, "DEMO", True))


def t1a_plan():
    """T1a: how many bottles, where the bin is, and the plan for each bottle (nothing moves but the head)."""
    _go("t1a_plan", lambda tm, st, io: _demo(tm, st, io, "T1a", False))


def t1b_act():
    """T1b: T1a, then carry out the plan, replanning if a bottle moved."""
    _go("t1b_act", lambda tm, st, io: _demo(tm, st, io, "T1b", True))


# =====================================================================================================
# T2: count the bottles and the bin with the head camera
# =====================================================================================================

def _t2(tm, st, io):
    from .testers_world import ask_line, stamp
    if not tm.c.wait_joints():
        print("No /joint_states. Start the robot first.")
        return
    tm.stow_for_base()
    for trial in range(1, int(tm.p["trials"]) + 1):
        print(f"\n--- T2 trial {trial} (q to stop) ---")
        a = ask_line("How many pill bottles are out? (0 is fine)", "3")
        if a.startswith("q"):
            break
        n = int(a)
        bins = int(ask_line("How many bins? (1 unless you took it away on purpose)", "1"))
        cond = ask_line("Condition", f"{n}b_{bins}bin")
        st.start(f"T2_{cond}")
        demo = Demo(io, n, bins, {**tm.p, "full_sweep": True}, st.say)
        t0 = time.time()
        c = demo.survey()
        for line in demo.coordinates():
            st.say(line)
        if c["bottles_seen"] < n:
            outcome = "NOT_FOUND"
        elif c["extra_bottles"] or (bins == 0 and c["bin_seen"]):
            outcome = "FALSE_POSITIVE"
        elif not c["bin_ok"]:
            outcome = "NOT_FOUND"
        else:
            outcome = "SUCCESS"            # includes "no bin, and you said there's none" (absent on purpose)
        st.say(f"T2: saw {c['bottles_seen']} of {n} bottle(s)" + (f" (+{c['extra_bottles']} extra)" if c["extra_bottles"] else "")
               + f", bin {'seen' if c['bin_seen'] else 'not seen'} (expected {bins}) -> {outcome}")
        st.end(outcome)
        _save(os.path.join(OUT, f"T2_{stamp()}"), demo)
        _log(tm, "T2", "Count the bottles and the bin (head camera, look-around)", outcome, cond,
             dict(c, time_s=round(time.time() - t0, 1)))


def t2_count():
    _go("t2_count", _t2)


# =====================================================================================================
# gripper tests: see it -> (orientation, grab type) -> grab it, put it back
# =====================================================================================================

def _grip(tm, st, io, orient):
    from pill_bottle_interfaces.action import PickBottle

    from .actions import point
    from .geometry import PLANNER_SETTINGS, grasp_center_at_yaw0
    from .orientation_grasp import plan_sequence
    from .testers_world import ask_line, yes
    tid = "GRIP_ORIENT" if orient else "GRIP"
    conds = ["upright", "knocked_over", "none"] if orient else ["bottle", "none"]
    if not tm.c.wait_joints():
        print("No /joint_states. Start the robot first.")
        return
    tm.stow_for_base()
    for trial in range(1, int(tm.p["trials"]) * len(conds) + 1):
        cond = ask_line(f"\nTrial {trial}: what's out? ({' / '.join(conds)}; none = no bottle on purpose; q = quit)",
                        conds[(trial - 1) % len(conds)])
        if cond.startswith("q"):
            break
        input("  Place it (within the arm's reach), then press Enter...")
        st.start(f"{tid}_{cond}")
        s = tm.find()
        m = {"seen": s is not None}
        if s is None:
            st.say("I do NOT see a pill bottle.")
            outcome = "SUCCESS" if cond == "none" else "NOT_FOUND"
            st.end(outcome)
            _log(tm, tid, "Gripper test" + (": orientation + grab type" if orient else ": see it, grab it"),
                 outcome, cond, m)
            continue
        st.say(f"I see a pill bottle at {s.position.x:+.2f}, {s.position.y:+.2f}, {s.position.z:+.2f} m (robot frame).")
        if cond == "none":
            st.say("  ...but you said there's none out: false bottle.")
            st.end("FALSE_POSITIVE")
            _log(tm, tid, "Gripper test", "FALSE_POSITIVE", cond, m)
            continue
        word = orientation_word(s.orientation)
        g0 = grasp_center_at_yaw0(tm.c.position("link_wrist_yaw"), tm.c.position("link_grasp_center"))
        p = {**PLANNER_SETTINGS, **{k: tm.p[k] for k in PLANNER_SETTINGS if k in tm.p}, "base_moves": tm.p["base_moves"]}
        seq = plan_sequence((s.position.x, s.position.y, s.position.z), s.orientation, s.surface_z, s.axis_yaw,
                            tm.c.joints["wrist_extension"], tm.c.joints["joint_lift"], g0, p)
        plan = summarize_plan(seq, {"orientation": s.orientation, "surface_z": s.surface_z}, tm.p)
        m.update(orientation=word, grab=plan["grab"], plan_ok=plan["ok"])
        if orient:
            st.say(f"It's {word} (tilt {s.axis_tilt_deg:.0f} deg). Grab: "
                   + (GRAB_TEXT.get(plan["grab"], "?") if plan["grab"] else "none"))
            truth = "upright" if cond == "upright" else "knocked over"
            if word != truth:
                st.say(f"  WRONG orientation: it's really {truth}. Not grabbing.")
                st.end("MISS")
                _log(tm, tid, "Gripper test: orientation + grab type", "MISS", cond, m, notes="orientation wrong")
                continue
        st.say("Plan: " + plan["text"])
        if not plan["ok"]:
            st.end("NO_PLAN")
            _log(tm, tid, "Gripper test", "NO_PLAN", cond, m, notes=plan["text"])
            continue
        if tm.p["confirm"] and not yes("  Grab it (the base turns, the arm moves)?", True):
            st.end("SKIPPED")
            continue
        g = PickBottle.Goal()
        g.use_target, g.target, g.item_id = True, point(io.to_odom(s)), f"{tid.lower()}_{trial}"
        g.stop_after, g.place_back, g.read_label = "grasp", True, False
        g.attempts, g.hold_test_s = int(tm.p["pick_tries"]), 3.0
        r = tm.c.action("pick", g, 900.0, feedback=lambda t: st.say("   " + t))
        m.update(attempts=r.attempts_used, outcome=r.outcome, still_holding=r.still_holding,
                 grip_effort=round(r.grip_effort, 2))
        if r.status == "missing":
            outcome = "NOT_FOUND"
        elif r.status in ("out_of_range", "error"):
            outcome = "NO_PLAN"
        elif r.status != "picked":
            outcome = "MISS"
        else:
            outcome = "SUCCESS" if r.still_holding else "DROP"
        st.say(f"Grab: {r.status} ({r.outcome or r.why}) after {r.attempts_used} grab(s) -> {outcome}")
        if outcome == "SUCCESS" and yes("  Did it touch anything / knock it over first?"):
            outcome = "COLLISION"
        st.end(outcome)
        _log(tm, tid, "Gripper test" + (": orientation + grab type" if orient else ": see it, grab it"),
             outcome, cond, m, notes=r.why)
        tm.stow_for_base()


def test_grip_see():
    _go("test_grip_see", lambda tm, st, io: _grip(tm, st, io, False))


def test_grip_orientation():
    _go("test_grip_orientation", lambda tm, st, io: _grip(tm, st, io, True))
