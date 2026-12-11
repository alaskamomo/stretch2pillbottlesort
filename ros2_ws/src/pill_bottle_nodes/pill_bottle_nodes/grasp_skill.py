# grasp_skill.py: the pick sequence grasp_server runs for a PickBottle goal (no ROS imports, so it's unit tested
# with fakes in test/test_grasp_skill.py).
#   find it again -> plan (turn/drive the base until the planner says "reach") -> approach -> claw-camera refine
#   -> close + grip test (retries) -> [hold test] -> verify at the head camera -> read the label -> [put it back]
import time

from . import grasp

RESULT = {"status": "missed", "why": "", "xyz": None, "orientation": "", "outcome": "", "attempts_used": 0,
          "verified": False, "still_holding": False, "grip_effort": 0.0, "label": None}


def back_off(move, p, c):
    """After hitting something (Dec 9 log: 'wrist_extension contact detected' with the claw on the table): FIRST lift
    the claw up off it, then open, pull the arm in, level the wrist. Pulling in while still pressing on the table
    fails too (that's what stopped the run). Each step on its own, so one failing doesn't stop the rest."""
    lift = c.joints.get("joint_lift", 0.5) if hasattr(c, "joints") else 0.5
    for label, j in (("lift the claw up off whatever it hit", {"joint_lift": min(lift + 0.05, p.get("lift_max", 1.05))}),
                     ("open the claw", {"gripper_aperture": p.get("gripper_open", 0.10)}),
                     ("pull the arm back in", {"wrist_extension": 0.0}),
                     ("level the wrist", {"joint_wrist_pitch": 0.0})):
        try:
            move(label, **j)
        except Exception as e:
            if "cancel" in str(e).lower():
                raise


def open_over_spot(c, plan, p, move):
    """Open the claw ABOVE where the bottle was (travel height), then arm in: nothing ever falls on the floor."""
    move("raise above the table and the bottle", joint_lift=plan.lift_clear)
    move("reach back over its spot", wrist_extension=min(plan.arm_grasp, p.get("arm_max", 0.50)))
    move("open the claw over its spot", gripper_aperture=p.get("gripper_open", 0.10))
    move("arm in", wrist_extension=0.0)
    move("level the wrist", joint_wrist_pitch=0.0)


def pick(io, tm, item, stop_after="", read_label=True, place_back=False, attempts=0, hold_test_s=0.0):
    """item: {"id", "xyz" (odom)} to find it at a remembered spot, or {"id", "state": BottleState} to use a
    bottle that was just seen. Returns a RESULT-shaped dict."""
    c, p, say, move = tm.c, tm.p, tm.say, tm.move
    out = dict(RESULT)
    st = item.get("state") or io.reacquire(item["xyz"])
    if st is None:
        return dict(out, status="missing", why="not at the saved spot")
    out["orientation"] = st.orientation
    if stop_after == "plan":
        plan = c.plan(st)
        if plan is None:
            raise RuntimeError("grasp_planner isn't running")
        say(f"Plan [{plan.next_step}]: {plan.message}")
        return dict(out, status="planned" if plan.success else "out_of_range", why=plan.message, xyz=io.to_odom(st))

    n = int(attempts) or int(io.s["pick_attempts"])
    plan, log, bump = None, {}, 0.0
    for attempt in range(n):
        plan, st2, why = io.reach_plan(st)
        if plan is None:
            return dict(out, status="missing" if st2 is None else "out_of_range", why=why, attempts_used=attempt)
        st = st2
        st_odom = io.to_odom(st)
        log = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "source": "grasp_server", "bottle": item.get("id", ""),
               "attempt": attempt + 1, "orientation": st.orientation,
               "settings": {k: p[k] for k in grasp.GRASP_SETTINGS if k in p}}
        if bump:                                  # it hit something last time: come in a bit higher
            plan.lift = min(plan.lift + bump, p.get("lift_max", 1.05))
            plan.lift_clear = max(plan.lift_clear, plan.lift + 0.05)
        try:
            grasp.approach(c, plan, p, move, say, log)
            if p.get("use_gripper_refine", False) and str(p.get("base_moves", "all")) == "all":
                grasp.refine(c, p, move, say, log)    # claw camera only when asked for (it nudges the base)
            away = hasattr(io, "check_in_claw_away") and p.get("check_away", True)
            # Dec 10: the head camera check AT the table saw the bottle still on the table and said "held". With
            # the away check, the grip test here only uses the motor effort; the camera decides once turned away.
            outcome = grasp.close_and_check(c, plan, p, move, say, log,
                                            tag=f"_{item.get('id', 'bottle')}_try{attempt + 1}",
                                            confirm=None if away else getattr(io, "bottle_in_claw", None))
            # EVERY grab is checked (Dec 10): claw up, arm in, turn the base slightly away from the table, look at
            # the claw (the bottle's old spot is ignored, so a bottle still sitting there never counts).
            #   seen     -> held, on to the bin
            #   not seen -> turn back and SET THE CLAW DOWN where the bottle was before opening it (so if it was
            #               holding it after all, the bottle goes back to its spot, never onto the floor), try again
            # Dec 11: a FIRM grip goes straight on (the camera check missed a bottle that was in the claw, so it
            # kept putting it back). The camera check (turned slightly away) is only for a WEAK grip.
            if away and outcome in ("missed", "dropped"):
                strong = False
                if io.check_in_claw_away(st_odom):
                    say("   -> HELD: the head camera sees it in the claw")
                    log["camera_confirmed"] = True
                    outcome = "held"
                else:
                    say("   -> NOT in the claw" + (" (the grip felt firm, so it's set back down where it was first)"
                                                   if strong else "") + "; trying again")
                    io.turn_back()
                    if strong:
                        grasp.place(c, plan, p, move)    # back over the spot, down, open, arm in, up
                    else:                                # the bottle is probably still on the table: don't come
                        open_over_spot(c, plan, p, move) # down on it, just open above its spot
                    outcome = "not_in_claw"
        except Exception as e:
            if "cancel" in str(e).lower():
                raise                             # stopped at your request: really stop
            # Dec 9: the claw hit the table and the whole test stopped. Back off, come in higher, try again.
            say(f"   the arm hit something ({e}); backing off and trying again "
                f"{(bump + p.get('collision_bump_m', 0.02)) * 100:.0f} cm higher")
            back_off(move, p, c)
            bump += p.get("collision_bump_m", 0.02)
            out["hits"] = out.get("hits", 0) + 1
            outcome = "hit"
        log["outcome"] = outcome
        tm.save_log(log)
        out.update(outcome=outcome, attempts_used=attempt + 1)
        if outcome in ("held", "slipping"):
            break
        if outcome not in ("hit", "not_in_claw"):     # (not_in_claw: already set down and opened)
            grasp.release(c, plan, p, move)
        before = st.orientation
        st = io.reacquire(st_odom)
        if st is None:
            return dict(out, status="missing", why="lost it after a missed grab")
        if (st.orientation == "upright") != (before == "upright"):
            say(f"   the bottle is {'upright' if st.orientation == 'upright' else 'knocked over'} now (was "
                f"{'upright' if before == 'upright' else 'knocked over'}): replanning the grab for that")
        out["orientation"] = st.orientation
    else:
        return dict(out, status="missed", why=f"{n} grabs missed")

    out["xyz"] = st_odom                              # where it was picked up (the base may have turned since)
    current = {"plan": plan}

    def put_back():
        if place_back:
            grasp.place(c, current["plan"], p, move)
            tm.stow_for_base()

    if hold_test_s > 0:
        move("lift it", joint_lift=min(plan.lift + 0.10, p["lift_max"]))
        time.sleep(hold_test_s)
        _, effort = c.finger()
        out["still_holding"] = effort is not None and abs(effort) >= p["grip_effort_min"]
        out["grip_effort"] = abs(effort) if effort is not None else 0.0
    if stop_after == "grasp":
        put_back()
        return dict(out, status="picked")
    if log.get("camera_confirmed"):
        out["verified"] = True                     # the head camera already saw it in the claw
    elif io.s.get("verify_pick", True):
        out["verified"] = bool(tm.verify())
        if not out["verified"]:
            say("   (couldn't confirm it's a pill bottle at the head camera; carrying on)")
    if stop_after == "verify":
        return dict(out, status="picked")
    if read_label:
        label = tm.read_label(current, st.orientation, log)
        out["label"] = {k: label.get(k) for k in ("status", "fields", "views", "sources")}
        if label.get("status") == "regrasp_failed":
            tm.stow_for_base()
            return dict(out, status="dropped", why="lost it while re-gripping for the label")
    put_back()
    return dict(out, status="picked")
