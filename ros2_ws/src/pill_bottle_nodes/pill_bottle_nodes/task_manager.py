# task_manager.py
#
# 1) TaskManager: the robot TOOLKIT the skill nodes are built on (moves through motion_node with dry_run/confirm,
#    stow, hold-up-and-verify at the head camera, label reading, the grasp log). look_server, grasp_server and
#    navigator each create one (skill_base.py). The testers use it for simple direct moves too.
#
# 2) The `task_manager` / `test_task` programs: ONE bottle, start to finish, as an action CLIENT of the skill nodes:
#      look around (look_server /pill_bottle/look, turning the base with navigator /pill_bottle/move_base)
#      -> pick it up, verify, read the label, put it back (grasp_server /pill_bottle/pick)
#    ros2 run pill_bottle_nodes task_manager                                  # asks once, then runs
#    ros2 run pill_bottle_nodes task_manager --ros-args -p dry_run:=true      # find + plan only (only the head moves)
#    ros2 run pill_bottle_nodes task_manager --ros-args -p stop_after:=grasp  # grab, then put it back
#    ros2 run pill_bottle_nodes test_task                                     # same as dry_run:=true
#    ... -p read_label:=false                                                 # skip the label step
import json
import math
import os
import time

import rclpy

from . import grasp
from . import label_reading as lr
from .client import ask, start
from .geometry import look_at, safe_moves
from .label_steps import REGRASP_SETTINGS, LabelSteps, make_regrasp

SETTINGS = {
    "dry_run": False,
    "yes": False,                       # skip the start question
    "confirm": False,                   # ask before every move
    "stop_after": "",                   # "", find, plan, grasp, verify
    "search_pans": [-1.6, -0.8, 0.0, -2.4],
    "search_tilt": -0.7,
    "settle_s": 1.0,
    "base_search_turn": math.radians(60),
    "max_base_turns": 6,
    "max_base_moves": 10,               # a bottle 2.5 m away can take 7 (T19 simulation)
    "max_attempts": 4,
    "hold_seconds": 8.0,
    "verify_conf": 0.25,
    "hold_lift": 0.9,
    "hold_arm": 0.10,
    "wrist_stow": 3.0,
    "rotate": "cw",                     # head image rotation, same as bottle_detector's
    "label_reader": "service",          # service = label_reader node on the laptop (Gemini needs its internet);
                                        # local = read in this process (EasyOCR only on the robot: no internet)
}
SETTINGS.update(grasp.GRASP_SETTINGS)
SETTINGS.update(lr.LABEL_SETTINGS)
SETTINGS.update(REGRASP_SETTINGS)


class TaskManager:
    def __init__(self, overrides=None, name="task_manager"):
        self.c = start(name)
        for k, v in SETTINGS.items():
            self.c.declare_parameter(k, (overrides or {}).get(k, v))
        self.p = {k: self.c.get_parameter(k).value for k in SETTINGS}

    def say(self, text):
        print(text, flush=True)

    def move(self, *label, **joints):
        text = label[0] if label else ""
        if self.p["dry_run"]:
            self.say(f"   (dry run) would {text or 'move'} {joints}")
            return True
        if self.p["confirm"] and not ask(f"Next: {text} {joints}?"):
            raise RuntimeError("stopped at your request")
        moves, notes = safe_moves(joints)
        for n in notes:
            self.say(f"   note: {n}")
        for i, mv in enumerate(moves):
            if len(moves) > 1:
                self.say(f"   {text or 'move'}: step {i + 1} of {len(moves)} ({mv['translate_mobile_base']:+.2f} m)")
            ok, msg = self.c.move(**mv)
            if not ok:
                raise RuntimeError(f"Move {mv} failed: {msg}")
        return True

    def stow_for_base(self):
        self.move("retract the arm", wrist_extension=0.0)
        self.move("stow the wrist", joint_wrist_yaw=self.p["wrist_stow"], joint_wrist_pitch=0.0)

    # ---------- stages ----------
    def find(self):
        p = self.p
        for turn in range(p["max_base_turns"]):
            for pan in p["search_pans"]:
                self.move("look", joint_head_pan=pan, joint_head_tilt=p["search_tilt"])
                t = time.time()
                time.sleep(p["settle_s"])
                st = self.c.wait_for("state", 4.0, newer_than=t + p["settle_s"])
                if st:
                    self.say(f"Found it: x {st.position.x:+.2f}, y {st.position.y:+.2f}, z {st.position.z:+.2f} m, "
                             f"{st.orientation}, on a surface at {st.surface_z:.2f} m")
                    return st
            if turn < p["max_base_turns"] - 1:
                self.say(f"Not in view; turning the base {math.degrees(p['base_search_turn']):.0f} deg.")
                self.stow_for_base()
                self.move("turn to search", rotate_mobile_base=p["base_search_turn"])
        return None

    def hold_up(self):
        """The verify pose: bottle raised and brought in, head looking at the claw."""
        p = self.p
        self.move("raise the bottle", joint_lift=p["hold_lift"])
        self.move("bring it in", wrist_extension=p["hold_arm"])
        head = self.c.position("link_head_tilt")
        grip = self.c.position("link_grasp_center")
        pan, tilt = look_at(head, grip)
        self.move("look at the claw", joint_head_pan=pan, joint_head_tilt=tilt)

    def verify(self):
        p = self.p
        self.hold_up()
        start_t, seen = time.time(), 0
        while time.time() - start_t < p["hold_seconds"]:
            det = self.c.wait_for("detections", 2.0)
            if det and any(d.name == "pill_bottle" and d.confidence >= p["verify_conf"] for d in det.detections):
                seen += 1
        self.say(f"Verification: bottle seen in {seen} frame(s) over {p['hold_seconds']:.0f} s")
        return seen >= 2

    def read_label(self, current, orientation, log):
        """T16: read the label at the verify pose; wrist turns, lift change and one regrasp if needed."""
        p = self.p
        if p["dry_run"]:
            return {"status": "skipped"}
        if p["label_reader"] == "service":
            from .label_reader import RemoteReader
            if getattr(self, "_remote_reader", None) is None:
                self._remote_reader = RemoteReader(self.c)
            reader = self._remote_reader
        else:
            reader = lr.build_reader(p, self.say)
        steps = LabelSteps(self.c, p, self.move, self.say, reader, rotate=p["rotate"])
        regrasp = make_regrasp(self.c, current, orientation, p, self.move, self.say, self.hold_up, steps, log)
        t0 = time.time()
        result = lr.run_label_sequence(steps.read_view, steps.set_yaw, steps.set_lift, regrasp, p, self.say)
        result["time_s"] = round(time.time() - t0, 1)
        f = result["fields"]
        if result["status"] == "read":
            self.say(f"Label: {f['drug_name']} {f['strength']}, patient {f['patient_name']}, Rx {f['rx_number']} "
                     f"({result['views']} view(s), {', '.join(result['sources'])})")
        else:
            self.say(f"Label {result['status'].upper()} after {result['views']} view(s). "
                     "Not guessing; this bottle needs a person to check it.")
        return result

    def save_log(self, log):
        os.makedirs(grasp.OUT, exist_ok=True)
        with open(os.path.join(grasp.OUT, "grasp_log.jsonl"), "a") as f:
            f.write(json.dumps(log) + "\n")


class TaskRunner:
    """One bottle through the skill nodes' actions (look_server, grasp_server, navigator)."""

    def __init__(self, overrides=None, name="task_manager"):
        from .action_io import ActionIO
        self.tm = TaskManager(overrides, name)
        self.c, self.p = self.tm.c, self.tm.p
        self.io = ActionIO(self.tm, self.p)

    def say(self, text):
        print(text, flush=True)

    def find(self):
        """Head sweep (look_server); turn the base between sweeps (navigator). Most confident bottle, or None."""
        p = self.p
        for turn in range(p["max_base_turns"]):
            for pan in p["search_pans"]:
                seen = [x for x in self.io.look(pan) if x[0] == "bottle"]
                if seen:
                    kind, odom, extra = max(seen, key=lambda x: x[2].get("confidence", 0.0))
                    self.say(f"Found it at odom ({odom[0]:+.2f}, {odom[1]:+.2f}, {odom[2]:+.2f}) m, "
                             f"{extra.get('orientation', '?')}, confidence {extra.get('confidence', 0):.2f}")
                    return odom, extra
            if p["dry_run"] or turn == p["max_base_turns"] - 1:
                break
            self.say(f"Not in view; turning the base {math.degrees(p['base_search_turn']):.0f} deg.")
            try:
                self.io.rotate(p["base_search_turn"])
            except RuntimeError as e:
                self.say(f"Can't turn the base ({e}); base moves may be paused. Stopping the search.")
                break
        return None

    def run(self):
        from pill_bottle_interfaces.action import PickBottle

        from .actions import point
        p = self.p
        if not self.c.wait_joints():
            self.say("No /joint_states. Start robot.launch.py first.")
            return
        if not p["dry_run"] and not p["yes"] and not p["confirm"]:
            if not ask("FULL RUN: the arm AND base will move. Clear the area, hand on the runstop. Start?"):
                return
        found = self.find()
        if found is None:
            self.say("No pill bottle found.")
            return
        if p["stop_after"] == "find":
            return
        stop = "plan" if p["dry_run"] else p["stop_after"]
        g = PickBottle.Goal()
        g.use_target, g.target, g.item_id = True, point(found[0]), "bottle"
        g.stop_after, g.read_label = stop, bool(p["read_label"]) and not p["dry_run"]
        g.place_back = stop != "verify"
        g.attempts = int(p["max_attempts"])
        if p["confirm"] and not ask(f"Next: pick it up (stop_after '{stop}')?"):
            return
        r = self.c.action("pick", g, 900.0, feedback=lambda t: self.say("   " + t))
        self.say(f"\nRESULT: {r.status.upper()} {r.why}  (last grab: {r.outcome or '-'}, {r.attempts_used} "
                 f"attempt(s), verified: {r.verified})")
        if r.label_json:
            lab = json.loads(r.label_json)
            f = lab.get("fields") or {}
            self.say(f"Label {lab.get('status')}: {f.get('drug_name')} {f.get('strength')}" if f else
                     f"Label {lab.get('status')}")
        if stop == "verify" and r.status == "picked":
            self.say("Stopped after verifying (stop_after:=verify). The bottle is still in the claw.")


def _main(overrides=None, name="task_manager"):
    tm = TaskRunner(overrides, name)
    try:
        tm.run()
    except RuntimeError as e:
        print(f"Stopped: {e}")
    except KeyboardInterrupt:
        print("Stopped (Ctrl+C).")
    finally:
        tm.c.close()
        rclpy.try_shutdown()


def main():
    _main()


def test_task():
    """Tester for task_manager: find + plan with no motion (override with -p dry_run:=false -p stop_after:=...)."""
    _main({"dry_run": True}, name="test_task")
