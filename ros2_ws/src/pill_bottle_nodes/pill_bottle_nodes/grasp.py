# grasp.py: the grasp itself, shared by task_manager and test_grasp so a fix in one is a fix in both.
#   approach -> refine with claw camera -> close -> check it's holding -> small lift to test the grip
import os
import time

# Defaults; task_manager and test_grasp expose each as a ROS parameter.
GRASP_SETTINGS = {
    "gripper_open": 0.10,         # aperture (m) while approaching: wide, so the middle of the claw clears the bottle
    "gripper_squeeze": -0.03,     # aperture target when closing; below 0 squeezes harder (Dec 10: -0.01 too loose)
    # Stretch's fingers are flexible: the finger POSITION is the same empty or holding (test_gripper showed -0.028
    # both times). Only the motor EFFORT tells them apart (about -0.1 empty, -6.6 on the bottle).
    "grip_effort_min": 3.0,       # |effort| at or above this after closing = holding something (test_gripper prints it)
    "effort_drop_frac": 0.5,      # |effort| falling below this fraction of the closing effort while lifted = slipping
    "close_watch_s": 1.0,         # after closing, watch the effort this long and use the PEAK (one late reading
                                  # after the driver relaxes read as "missed" while it was holding, Dec 9)
    "lift_test": 0.05,            # lift this much after closing to test the grip
    "hold_test_s": 3.0,           # watch the finger this long while lifted
    "use_gripper_refine": False,  # claw-camera nudge before the final reach: off, the head camera plan is used.
                                  # Turn on only if grabs land off to the side: ros2 param set /grasp_server use_gripper_refine true
    "gripcam_sign": 1.0,          # flip to -1.0 if refining moves the base the wrong way
    "max_refine": 0.03,           # largest base correction from the claw camera (m)
    "arm_max": 0.50,
    "lift_max": 1.05,
    # Dec 10: reaching out OVER the bottle it went too far (the bottle ended up deep in the claw / under the camera
    # mount). Stop this much short of the planned reach before coming down and closing.
    # Change live: ros2 param set /grasp_server overhead_pullback_m 0.05
    "overhead_pullback_m": 0.02,  # stop this much short of the planned reach: Dec 10 photo, the bottle ended up
                                  # against the palm. Bottle against the palm: raise it; on the finger pads: lower it
    "approach_gap_m": 0.05,       # normal grab: come down with the fingertips this far in front of the bottle's center
    "approach_step_m": 0.02,      # ...then slide in this much at a time (slowly)
}

OUT = os.path.expanduser("~/pill_tests")


def grab_reach(plan, s):
    """How far the arm reaches for the grab: the plan, pulled back a little (overhead_pullback_m), never past arm_max
    and never less than the end caps reaching the bottle."""
    depth = getattr(plan, "grasp_depth", 0.0)
    pull = min(float(s.get("overhead_pullback_m", 0.0) or 0.0), max(depth, 0.0))
    return max(0.0, min(plan.arm_grasp - pull, s["arm_max"]))


def approach(c, plan, s, move, say, log):
    """Upright bottle on a table (normal grab), Dec 10:
         claw OPEN and tilted slightly down first, up at travel height -> reach out HIGH until the fingertips are a
         few cm in front of the bottle (past the table edge) -> come down there (in front of it, never on top of it)
         -> slide in SLOWLY until the bottle is in the MIDDLE of the claw (not the finger pads, not the palm).
       Floor (cap grab) and knocked-over (drop the claw) bottles: reach out over the bottle, then straight down."""
    move("retract the arm", wrist_extension=0.0)
    move("raise above the table and the bottle", joint_lift=plan.lift_clear)
    pitch = getattr(plan, "wrist_pitch", 0.0)
    move("point the wrist out" + (f", tilt the claw down {abs(pitch) * 57.3:.0f} deg" if pitch else "")
         + " and open the claw", joint_wrist_yaw=plan.wrist_yaw, joint_wrist_pitch=pitch,
         gripper_aperture=s["gripper_open"])
    if plan.base_translate:
        move(f"line up the base ({plan.base_translate:+.3f} m)", translate_mobile_base=plan.base_translate)
    final = grab_reach(plan, s)
    if getattr(plan, "grab", "normal") != "normal":
        move("reach out until the claw is over the bottle", wrist_extension=final)
        move("come straight down onto the bottle", joint_lift=plan.lift)
    else:
        depth = getattr(plan, "grasp_depth", 0.0)
        tips_at_bottle = plan.arm_grasp - depth                 # fingertips at the bottle's center
        stop = max(0.0, min(tips_at_bottle - s["approach_gap_m"], final))   # fingertips just in front of it
        move("reach out (high) until the open claw is just in front of the bottle", wrist_extension=stop)
        move("come down in front of the bottle", joint_lift=plan.lift)
        at, step = stop, max(0.005, s["approach_step_m"])
        while at < final - 1e-4:
            at = min(at + step, final)
            move(f"slide in slowly ({at:.3f} m)", wrist_extension=at)
    log.update(plan_lift=plan.lift, plan_arm=plan.arm_grasp, plan_base=plan.base_translate,
               grasp_depth=getattr(plan, "grasp_depth", None), grab=getattr(plan, "grab", "normal"))


def refine(c, s, move, say, log):
    """Use the claw camera to correct the base by a few cm before the final reach."""
    gv = c.wait_for("gripper_view", 3.0)
    log["claw_seen"] = bool(gv and gv.seen)
    if gv is None or not gv.seen:
        say("Claw camera: no bottle seen; keeping the head-camera plan.")
        return
    log.update(claw_orientation=gv.orientation, claw_offset_x=round(gv.offset_x_m, 4),
               claw_offset_y=round(gv.offset_y_m, 4), claw_conf=round(gv.confidence, 3))
    say(f"Claw camera: {gv.orientation}, {gv.offset_x_m * 100:+.1f} cm right, {gv.offset_y_m * 100:+.1f} cm down "
        f"(conf {gv.confidence:.2f})")
    if not s["use_gripper_refine"]:
        return
    if abs(gv.offset_x_m) > 3 * s["max_refine"]:
        say("   Offset too large to trust; not correcting.")
        return
    corr = max(-s["max_refine"], min(s["max_refine"], s["gripcam_sign"] * gv.offset_x_m))
    log["refine_base"] = round(corr, 4)
    if abs(corr) > 0.005:
        move(f"correct the base {corr * 100:+.1f} cm", translate_mobile_base=corr)


def close_and_check(c, plan, s, move, say, log, tag="", confirm=None):
    """Final reach, close, and test the grip with a small lift. Returns 'held', 'slipping', 'dropped' or 'missed'.
    confirm(): optional camera check (bottle in the claw?). The effort alone is never trusted to say "no bottle":
    when it reads low, the camera decides (Dec 9: it was holding the bottle and said it wasn't)."""

    def camera_says_held(why):
        if confirm is None:
            return False
        say(f"   effort says {why}; checking with the head camera...")
        try:
            ok = bool(confirm())
        except Exception as e:                       # a failed check never stops the run
            say(f"   (camera check failed: {e})")
            return False
        log["camera_confirmed"] = ok
        say("   -> HELD: the head camera sees the bottle in the claw." if ok else
            "   the head camera doesn't see a bottle in the claw either.")
        return ok

    stamp = time.strftime("%Y%m%d_%H%M%S")
    if c.snapshot("claw_image", os.path.join(OUT, f"{stamp}{tag}_claw_before_close.jpg")):
        log["claw_image"] = f"{stamp}{tag}_claw_before_close.jpg"
    arm = grab_reach(plan, s)
    depth = getattr(plan, "grasp_depth", 0.0)
    move(f"claw at {arm:.3f} m (bottle {depth * 100:.0f} cm past the end caps)", wrist_extension=arm)  # already there
    move("close the claw", gripper_aperture=s["gripper_squeeze"])
    time.sleep(0.2)
    f_closed, e_closed, peak = None, None, None
    end = time.time() + s.get("close_watch_s", 1.0)
    while True:
        f, e = c.finger()
        if f is not None:
            f_closed = f
        if e is not None:
            e_closed = e
            peak = abs(e) if peak is None else max(peak, abs(e))
        if time.time() >= end:
            break
        time.sleep(0.1)
    log.update(finger_closed=_r(f_closed), effort_closed=_r(e_closed), effort_peak=_r(peak))
    say(f"   closed: finger {_fmt(f_closed)} rad, effort {_fmt(e_closed)} (peak {_fmt(peak)})")
    if peak is None:
        say("   (no gripper effort in /joint_states; can't judge the grip, assuming held)")
        return "held"
    grip = peak
    if grip < s["grip_effort_min"]:
        if camera_says_held(f"{grip:.1f} (below {s['grip_effort_min']:.1f})"):
            return "held"
        say(f"   -> MISSED: effort {grip:.1f} is below {s['grip_effort_min']:.1f} and no bottle in the claw.")
        return "missed"

    lift_to = min(plan.lift + s["lift_test"], s["lift_max"])
    move(f"lift {s['lift_test'] * 100:.0f} cm to test the grip", joint_lift=lift_to)
    efforts = []
    end = time.time() + s["hold_test_s"]
    while time.time() < end:
        e = c.finger()[1]
        if e is not None:
            efforts.append(abs(e))
        time.sleep(0.1)
    tail = sorted(efforts[-7:]) if efforts else [grip]
    e_end = tail[len(tail) // 2]                     # median: one odd reading doesn't decide
    log.update(finger_after_lift=_r(c.finger()[0]), effort_after_lift=_r(e_end),
               effort_min_while_lifted=_r(min(efforts) if efforts else None))
    say(f"   after lifting {s['hold_test_s']:.0f} s: effort {e_end:.1f} (was {grip:.1f} when it closed)")
    if e_end < s["grip_effort_min"]:
        if camera_says_held(f"{e_end:.1f} after lifting"):
            return "held"
        say("   -> DROPPED: the effort fell to the empty level while lifting and the camera sees no bottle.")
        return "dropped"
    # Dec 11: with the firmer squeeze the claw closes with a big spike (20+) and then settles to a normal holding
    # effort (3-6). That settling is NOT slipping: still at the holding level after the lift = held.
    if e_end < s["effort_drop_frac"] * grip:
        say(f"   (effort settled from {grip:.1f} to {e_end:.1f} after closing; still at the holding level)")
    say("   -> HELD")
    if getattr(plan, "wrist_pitch", 0.0):
        move("level the wrist (bottle up for the head camera)", joint_wrist_pitch=0.0)
    return "held"


def release(c, plan, s, move):
    """Open and back away (used after a miss or a drop)."""
    move("open the claw", gripper_aperture=s["gripper_open"])
    move("retract the arm", wrist_extension=0.0)
    move("raise to travel height", joint_lift=plan.lift_clear)
    move("level the wrist", joint_wrist_pitch=0.0)


def place(c, plan, s, move):
    """Set the bottle back where it was."""
    move("raise to travel height", joint_lift=plan.lift_clear)
    if getattr(plan, "wrist_pitch", 0.0):
        move("tilt the claw down again", joint_wrist_pitch=plan.wrist_pitch)
    move("reach back out", wrist_extension=grab_reach(plan, s))
    move("lower onto the surface", joint_lift=plan.lift + 0.01)
    move("open the claw", gripper_aperture=s["gripper_open"])
    move("retract the arm", wrist_extension=0.0)
    move("raise to travel height", joint_lift=plan.lift_clear)
    move("level the wrist", joint_wrist_pitch=0.0)


def _r(v):
    return None if v is None else round(float(v), 4)


def _fmt(v):
    return "?" if v is None else f"{v:+.3f}"
