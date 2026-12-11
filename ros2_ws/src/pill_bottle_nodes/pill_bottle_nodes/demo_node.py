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

from .demo import DEMO_SETTINGS, GRAB_TEXT, Demo, orientation_word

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
        url = os.path.expanduser("~/pill_tests/live_url.txt")
        if os.path.exists(url):
            print(f"LIVE VIEW (open in a browser): {open(url).read().strip()}", flush=True)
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
    """(bottles in total, bins, bottles already inside the bin)"""
    return _three_questions(default_bottles)


def _three_questions(default_bottles=3):
    """How many pill bottles / is there a bin out / how many are in the bin -> (n, bins, inside). Empty input for
    the first one = q (stop)."""
    from .testers_world import ask_line
    a = ask_line("How many pill bottles? (q = stop)", str(default_bottles)).strip().lower()
    if a.startswith("q"):
        return None
    n = int(a)
    bins = 1 if ask_line("Is there a bin out? (y/n)", "y").strip().lower().startswith("y") else 0
    inside = int(ask_line("How many pill bottles are in the bin?", "0")) if bins else 0
    return n, bins, inside


def _label(n, bins, inside):
    return f"{n}b_{'bin' if bins else 'nobin'}_{inside}in"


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


def reset_pose(tm, st=None):
    """Before every run (and every trial): arm in, wrist stowed, lift down out of the head camera's view, claw
    open, head back to its default (straight ahead, level)."""
    if st:
        st.say("Resetting: arm in and down out of the camera's view, wrist stowed, head to its default.")
    tm.move("reset: arm in", wrist_extension=0.0)
    tm.move("reset: stow the wrist", joint_wrist_yaw=tm.p["wrist_stow"], joint_wrist_pitch=0.0)
    from .world_robot import ROBOT_WORLD_SETTINGS
    # table height (0.85 m): out of the head camera's view and never down under the table (was 0.25 m)
    tm.move("reset: lift to table height", joint_lift=float(tm.p.get("look_lift", ROBOT_WORLD_SETTINGS["look_lift"])))
    tm.move("reset: open the claw", gripper_aperture=float(tm.p.get("gripper_open", 0.10)))
    tm.move("reset: head to default", joint_head_pan=0.0, joint_head_tilt=0.0)


def _go(name, fn):
    tm, st, io = _setup(name)
    from .testers_world import _run
    _run(lambda: fn(tm, st, io), tm)


# =====================================================================================================
# the demo, T1a, T1b
# =====================================================================================================

def results_metrics(demo, n, bins, inside, knocked, c):
    """The numbers testing/results_report.py adds up (Dec 9 results format)."""
    out = [b for b in demo.bottles() if b.get("status") not in ("extra", "already_in_bin")]
    called_k = sum(1 for b in out if orientation_word(b.get("orientation")) == "knocked over")
    return {"report_v": 1, "expected_bottles": n, "seen_bottles": c["bottles_seen"], "expected_bins": bins,
            "bin_seen_n": c["bin_seen"], "in_bin_expected_n": inside, "in_bin_seen_n": c["bottles_already_in_bin"],
            "extra_bottles_n": c["extra_bottles"], "false_bin": int(bins == 0 and bool(c["bin_seen"])),
            "true_upright": max(0, n - inside - knocked), "true_knocked": knocked,
            "called_upright": len(out) - called_k, "called_knocked": called_k,
            "hits": getattr(demo, "hits", 0),
            "lost": sum(1 for b in demo.bottles() if b.get("status") == "missing"),
            "grip_fail": sum(1 for b in demo.bottles() if b.get("status") in ("missed", "dropped", "held")),
            "first_plan_ok": sum(1 for b in demo.bottles() if b.get("status") == "in_bin" and not b.get("replanned")),
            "replan_ok": sum(1 for b in demo.bottles() if b.get("status") == "in_bin" and b.get("replanned"))}


def _demo(tm, st, io, test_id, act):
    from .testers_world import stamp, yes
    if not tm.c.wait_joints():
        print("No /joint_states. Start the robot first (./run_robot.sh demo).")
        return
    got = _counts_from_user()
    if got is None:
        return
    n, bins, inside = got
    cond = _label(n, bins, inside)
    from .testers_world import ask_line
    knocked = int(ask_line("How many of the bottles OUT of the bin are knocked over? (for the results)", "0") or 0)
    opts = {}
    if act:                              # T1b / demo
        opts["user_inside"] = inside     # bottles already in the bin: never counted toward the ones to go get
        opts["check_floor"] = yes("Check the floor?", True)
        opts["knocked_over"] = yes("Look for knocked-over bottles?", True)
    if act and not tm.p["confirm"] and not yes("The arm and the base (turning only) will move on their own. Area "
                                               "clear, hand on the runstop. Start?", False):
        return
    st.start(f"{test_id}_{cond}")
    t0 = time.time()
    demo = Demo(io, n, bins, {**tm.p, **opts}, st.say)
    folder = os.path.join(OUT, f"{test_id}_{stamp()}")
    outcome = "ERROR"
    try:
        reset_pose(tm, st)
        if act:                          # demo / T1b: each bottle (and its neighbours) is dealt with as it's found
            demo.hunt()
            if demo.mem.bin() is not None:
                demo.final_check()
            plans = demo.plans
        else:                            # T1a: find everything, then the plan for each (nothing moves)
            demo.survey()
            plans = demo.plan_all()
        for line in (demo.report() if act else demo.coordinates()):
            st.say(line)
        c = demo.counts()
        if act:
            outcome = demo.outcome()
        elif c["bottles_seen"] < n or (bins and not c["bin_seen"]):
            outcome = "NOT_FOUND"
        elif c["bottles_already_in_bin"] != inside:
            outcome = "MISS"
            st.say(f"In the bin: saw {c['bottles_already_in_bin']}, you said {inside}")
        elif c["extra_bottles"] or (bins == 0 and c["bin_seen"]):
            outcome = "FALSE_POSITIVE"
        else:                          # counts right (a bin left out on purpose and not seen counts as right)
            outcome = "SUCCESS"
            if plans and not yes("Do the orientations and plans look right?", True):
                outcome = "MISS"
    finally:
        _save(folder, demo, {k: v for k, v in demo.plans.items()})
        st.end(outcome)
        try:
            reset_pose(tm, st)                      # leave it ready for the next run
        except Exception as e:
            print(f"(couldn't reset at the end: {e})")
    c = demo.counts()
    m = {"bottles_expected": n, "bottles_seen": c["bottles_seen"], "extra_bottles": c["extra_bottles"],
         "in_bin_expected": inside, "in_bin_seen": c["bottles_already_in_bin"],
         "bins_expected": bins, "bin_seen": c["bin_seen"], "planned_ok": sum(1 for p in demo.plans.values() if p["ok"]),
         "out_of_range": sum(1 for p in demo.plans.values() if p["move_up_m"] > 0),
         "total_time_s": round(time.time() - t0)}
    m.update(results_metrics(demo, n, bins, inside, knocked, c))
    if act:
        m.update(in_bin=len(demo.bottles(("in_bin",))), bin_camera_count=demo.mem.bin_camera_count,
                 verified_in_claw=sum(1 for b in demo.bottles() if b.get("verified_in_claw")),
                 seen_in_bin=sum(1 for b in demo.bottles() if b.get("seen_in_bin")))
        hits = ask_line(f"How many times did it hit the table? (it counted {demo.hits})", str(demo.hits)).strip()
        m["hits"] = int(hits) if hits.isdigit() else demo.hits
    names = {"DEMO": "Demo (T1b): find, grab, bin, check", "T1a": "Find bottles + bin and plan each grab",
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
    _go("t1b_act", lambda tm, st, io: _demo(tm, st, io, "DEMO", True))   # T1b is the demo now (Dec 9)


# =====================================================================================================
# T2: count the bottles and the bin with the head camera
# =====================================================================================================

def _t2(tm, st, io):
    from .testers_world import stamp
    if not tm.c.wait_joints():
        print("No /joint_states. Start the robot first.")
        return
    reset_pose(tm, st)
    for trial in range(1, int(tm.p["trials"]) + 1):
        print(f"\n--- T2 trial {trial} (q to stop) ---")
        got = _three_questions()
        if got is None:
            break
        n, bins, inside = got
        from .testers_world import ask_line
        knocked = int(ask_line("How many of the bottles OUT of the bin are knocked over? (for the results)", "0") or 0)
        cond = _label(n, bins, inside)
        if trial > 1:
            reset_pose(tm, st)
        st.start(f"T2_{cond}")
        demo = Demo(io, n, bins, tm.p, st.say)     # head only: the base never moves in T2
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
        elif c["bottles_already_in_bin"] != inside:
            outcome = "MISS"
        else:
            outcome = "SUCCESS"            # includes "no bin, and you said there's none" (absent on purpose)
        st.say(f"T2: saw {c['bottles_seen']} of {n} bottle(s): {c['bottles_out']} out, {c['bottles_already_in_bin']} in the "
               f"bin (you said {inside})" + (f" (+{c['extra_bottles']} extra)" if c["extra_bottles"] else "")
               + f", bin {'seen' if c['bin_seen'] else 'not seen'} (expected {bins}) -> {outcome}")
        st.end(outcome)
        _save(os.path.join(OUT, f"T2_{stamp()}"), demo)
        _log(tm, "T2", "Count the bottles and the bin (head camera, look-around)", outcome, cond,
             dict(c, in_bin_expected=inside, time_s=round(time.time() - t0, 1),
                  **results_metrics(demo, n, bins, inside, knocked, c)))


def t2_count():
    _go("t2_count", _t2)


# =====================================================================================================
# gripper tests: see it -> (orientation, grab type) -> grab it, put it back
# =====================================================================================================

def _grip(tm, st, io, orient):
    """One bottle, start to finish, head camera only: does it see it (and, for the orientation test, upright or
    knocked over and which grab), the plan, grab (max 3 tries), check it's in the claw with the head camera,
    find the bin, drop it in, check the bin. A "none" trial (no bottle on purpose) passes when it sees none."""
    from .testers_world import ask_line, stamp, yes
    tid = "GRIP_ORIENT" if orient else "GRIP"
    name = "Gripper test" + (": orientation + grab type" if orient else ": see it, grab it, bin it")
    conds = ["upright", "knocked_over", "none"] if orient else ["bottle", "none"]
    if not tm.c.wait_joints():
        print("No /joint_states. Start the robot first.")
        return
    reset_pose(tm, st)
    for trial in range(1, int(tm.p["trials"]) * len(conds) + 1):
        cond = ask_line(f"\nTrial {trial}: what's out? ({' / '.join(conds)}; none = no bottle on purpose; q = quit)",
                        conds[(trial - 1) % len(conds)])
        if cond.startswith("q"):
            break
        input("  Put ONE bottle out (within the arm's reach) and the bin, then press Enter...")
        st.start(f"{tid}_{cond}")
        want = 0 if cond == "none" else 1
        demo = Demo(io, want, 1, tm.p, st.say)
        c = demo.survey()
        m = {"seen": c["bottles_out"], "bin_seen": c["bin_seen"]}
        if want == 0:
            outcome = "SUCCESS" if c["bottles_out"] == 0 else "FALSE_POSITIVE"
            st.say("I do NOT see a pill bottle." if c["bottles_out"] == 0 else "I see a bottle, but you said none.")
            st.end(outcome)
            _log(tm, tid, name, outcome, cond, m)
            continue
        if c["bottles_out"] == 0:
            st.say("I do NOT see a pill bottle.")
            st.end("NOT_FOUND")
            _log(tm, tid, name, "NOT_FOUND", cond, m)
            continue
        it = demo.mem.get(demo.order[0])
        word = orientation_word(it.get("orientation"))
        st.say(f"I see a pill bottle at {it['xyz'][0]:+.2f}, {it['xyz'][1]:+.2f}, {it['xyz'][2]:+.2f} m: {word}.")
        demo.plan_all()
        plan = demo.plans[it["id"]]
        m.update(orientation=word, grab=plan["grab"], plan_ok=plan["ok"])
        if orient:
            truth = "upright" if cond == "upright" else "knocked over"
            st.say(f"Grab type: {GRAB_TEXT.get(plan['grab'], 'none')}")
            if word != truth:
                st.say(f"  WRONG orientation: it's really {truth}. Not grabbing.")
                st.end("MISS")
                _log(tm, tid, name, "MISS", cond, m, notes="orientation wrong")
                continue
        if not plan["ok"]:
            st.end("NO_PLAN")
            _log(tm, tid, name, "NO_PLAN", cond, m, notes=plan["text"])
            continue
        if c["bin_seen"] == 0:
            st.say("No bin seen, so it will grab the bottle and put it back.")
        if tm.p["confirm"] and not yes("  Grab it (the base turns, the arm moves)?", True):
            st.end("SKIPPED")
            continue
        demo.act() if c["bin_seen"] else None
        if c["bin_seen"]:
            demo.final_check()
            b = demo.mem.get(it["id"])
            m.update(status=b.get("status"), verified_in_claw=bool(b.get("verified_in_claw")),
                     seen_in_bin=bool(b.get("seen_in_bin")), tries=b.get("tries", 0))
            outcome = ("SUCCESS" if b.get("status") == "in_bin" else
                       "NO_PLAN" if b.get("status") == "out_of_range" else
                       "NOT_FOUND" if b.get("status") == "missing" else "MISS")
        else:
            r = io.pick(it, attempts=int(tm.p["pick_tries"])) or {}
            outcome = "SUCCESS" if r.get("status") == "picked" else "MISS"
            m.update(status=r.get("status"), verified_in_claw=bool(r.get("verified")), tries=r.get("attempts_used", 0))
        for line in demo.report():
            st.say(line)
        if outcome == "SUCCESS" and yes("  Did it hit anything or knock the bottle over?"):
            outcome = "COLLISION"
        st.end(outcome)
        _log(tm, tid, name, outcome, cond, m)
        demo.mem.save(os.path.join(OUT, f"{tid}_{stamp()}_world.json"))
        reset_pose(tm, st)


def test_grip_see():
    _go("test_grip_see", lambda tm, st, io: _grip(tm, st, io, False))


def test_grip_orientation():
    _go("test_grip_orientation", lambda tm, st, io: _grip(tm, st, io, True))
