# action_io.py: the `io` mission.Mission drives, made of ACTION CALLS to the skill nodes. Used by demo_run and the
# T12/T13/T18 testers. Nothing here moves the robot or runs YOLO itself; it asks:
#   look(pan), reacquire(spot)  -> look_server   /pill_bottle/look
#   count_in_bin(bin)           -> look_server   /pill_bottle/count_bin
#   pick(item), drop(bin)       -> grasp_server  /pill_bottle/pick, /pill_bottle/drop
#   drive_to(...), move_base()  -> navigator     /pill_bottle/drive_to, /pill_bottle/move_base
#   scan_circles()              <- navigator     /pill_bottle/obstacles (topic)
#   pose()                      <- tf (odom -> base_link)
# With -p confirm:=true it asks before each action that moves the robot.
import json
import math
import time

import cv2

from .actions import circles, point, seen_to_tuple, xyz
from .client import ask
from .world import pose_from_matrix
from .world_robot import ROBOT_WORLD_SETTINGS, _tp, make_state


class ActionIO:
    def __init__(self, tm, s=None):
        self.tm, self.c, self.p = tm, tm.c, tm.p
        self.s = dict(ROBOT_WORLD_SETTINGS, **(s or {}))
        self.path = []                 # odom (x, y) after every base move, for the map picture

    def say(self, text):
        self.tm.say(text)

    def _call(self, name, goal, timeout_s=600.0, raise_on_abort=False):
        return self.c.action(name, goal, timeout_s, feedback=lambda t: self.say("   " + t),
                             raise_on_abort=raise_on_abort)

    def _ok_to(self, text):
        if self.p.get("confirm") and not ask(f"Next: {text}?"):
            raise RuntimeError("stopped at your request")

    def _mark(self):
        try:
            self.path.append(self.pose()[:2])
        except Exception:
            pass

    # ---------- where things are ----------
    def pose(self):
        return pose_from_matrix(self.c.matrix("odom", "base_link"))

    def to_odom(self, st):
        o = _tp(self.c.matrix("odom", "base_link"), [(st.position.x, st.position.y, st.position.z)])[0]
        return tuple(float(v) for v in o)

    def _look(self, goal, timeout_s=60.0):
        return [seen_to_tuple(o) for o in self._call("look", goal, timeout_s, raise_on_abort=True).objects]

    def look(self, pan, tilt=0.0):
        from pill_bottle_interfaces.action import Look
        g = Look.Goal()
        g.pan, g.tilt = float(pan), float(tilt)
        return [(kind, odom, extra) for kind, odom, _b, extra in self._look(g)]

    def look_near(self, target_odom, radius=0.6):
        """Aim the head right at a spot (tilting down to it) and return everything within radius of it."""
        from pill_bottle_interfaces.action import Look
        g = Look.Goal()
        g.use_target, g.target, g.radius = True, point(target_odom), float(radius)
        return [(kind, odom, extra) for kind, odom, _b, extra in self._look(g)]

    def reacquire(self, target_odom):
        """BottleState (base_link) of the bottle nearest a remembered odom spot, or None."""
        from pill_bottle_interfaces.action import Look
        g = Look.Goal()
        g.use_target, g.target, g.radius, g.kinds = True, point(target_odom), float(self.s["reacquire_m"]), ["bottle"]
        seen = self._look(g, 90.0)
        if not seen:
            return None
        _k, _o, base, extra = min(seen, key=lambda x: math.hypot(x[1][0] - target_odom[0], x[1][1] - target_odom[1]))
        return make_state(base, extra)

    # ---------- lidar ----------
    def scan_circles(self):
        msg = self.c.wait_for("obstacles", 3.0, newer_than=time.time() - 1.5)
        if msg is None:
            if self.s["require_lidar"]:
                raise RuntimeError("no /pill_bottle/obstacles: start the navigator and the lidar (robot.launch.py "
                                   "lidar:=true), or -p require_lidar:=false to test without it, at your own risk")
            return []
        return [(c.x, c.y, c.r) for c in msg.obstacles]

    def scan_robot(self):
        return []                      # the navigator checks the lidar itself before every drive

    # ---------- base (navigator) ----------
    def drive_to(self, xy, stand=True, what="target", stand_off=None, obstacles=()):
        from pill_bottle_interfaces.action import DriveTo
        self._ok_to(f"drive to the {what} at ({xy[0]:+.2f}, {xy[1]:+.2f})")
        g = DriveTo.Goal()
        g.target, g.stand, g.what = point((xy[0], xy[1], 0.0)), bool(stand), str(what)
        g.stand_off = float(stand_off) if stand_off else 0.0
        g.obstacles = circles(obstacles)
        r = self._call("drive_to", g, 900.0)
        self._mark()
        stats = {"replans": r.replans, "detours": r.detours, "stopped_by_lidar": r.stopped_by_lidar,
                 "drives": r.drives}
        return bool(r.success), r.why, stats, [(c.x, c.y, c.r) for c in r.obstacles_seen]

    def move_base(self, kind, amount):
        from pill_bottle_interfaces.action import MoveBase
        self._ok_to(f"{kind} the base {amount:+.2f}")
        g = MoveBase.Goal()
        g.kind, g.amount, g.check_lidar = kind, float(amount), True
        r = self._call("move_base", g, 120.0)
        self._mark()
        return bool(r.success), r.why

    def rotate(self, rad):
        ok, why = self.move_base("rotate", rad)
        if not ok:
            raise RuntimeError(why)

    def translate(self, m):
        ok, why = self.move_base("translate", m)
        if not ok:
            raise RuntimeError(why)

    # ---------- arm (grasp_server) ----------
    def pick(self, item, attempts=0):
        from pill_bottle_interfaces.action import PickBottle
        self._ok_to(f"pick up {item['id']}")
        g = PickBottle.Goal()
        avoid = [[round(p[0], 3), round(p[1], 3)] for p in item.get("avoid", [])]
        g.use_target, g.target = True, point(item["xyz"])
        g.item_id = str(item["id"]) + ("|" + json.dumps(avoid) if avoid else "")
        g.read_label = bool(self.p.get("read_label", True))
        g.attempts = int(attempts)
        r = self._call("pick", g, 900.0)
        if r.status == "canceled":
            raise RuntimeError("pick was canceled")
        import re
        hit = re.search(r"\[hit the table (\d+)x\]", r.why or "")
        out = {"status": r.status if r.status != "error" else "missed", "why": r.why,
               "hits": int(hit.group(1)) if hit else 0,
               "orientation": r.orientation or None, "verified": r.verified, "attempts_used": r.attempts_used,
               "outcome": r.outcome}
        if r.status == "picked":
            out["xyz"] = xyz(r.position)
        if r.label_json:
            out["label"] = json.loads(r.label_json)
        return out

    def drop(self, bin_item):
        from pill_bottle_interfaces.action import DropInBin
        self._ok_to("drop the bottle in the bin")
        g = DropInBin.Goal()
        g.bin, g.rim_z = point(bin_item["xyz"]), float(bin_item.get("rim_z") or 0.0)
        r = self._call("drop", g, 600.0)
        self._mark()
        return bool(r.success)

    def count_in_bin(self, bin_item):
        from pill_bottle_interfaces.action import CountBin
        g = CountBin.Goal()
        g.bin, g.rim_z = point(bin_item["xyz"]), float(bin_item.get("rim_z") or 0.0)
        n = self._call("count_bin", g, 60.0, raise_on_abort=True).count
        return None if n < 0 else int(n)

    # ---------- planning without moving (T1a) ----------
    def plan_for(self, item, base_moves=None):
        """The whole grasp plan for a remembered bottle from where the robot is now, base moves SIMULATED
        (orientation_grasp.plan_sequence), so nothing moves. base_moves: all | rotate | none (default: this
        node's base_moves parameter, else rotate)."""
        from .geometry import PLANNER_SETTINGS, grasp_center_at_yaw0
        from .orientation_grasp import plan_sequence
        from .world import to_robot
        pose = self.pose()
        rel = to_robot(pose, item["xyz"][:2])
        g0 = grasp_center_at_yaw0(self.c.position("link_wrist_yaw"), self.c.position("link_grasp_center"))
        p = {**PLANNER_SETTINGS, **{k: self.p[k] for k in PLANNER_SETTINGS if k in self.p}}
        p["base_moves"] = base_moves or self.p.get("base_moves", "rotate")
        # axis_yaw from look_server is in base_link at the time it was seen; the base hasn't moved since (T1a)
        return plan_sequence((rel[0], rel[1], item["xyz"][2]), item.get("orientation") or "upright",
                             float(item.get("surface_z", 0.0) or 0.0), float(item.get("axis_yaw", 0.0) or 0.0),
                             self.c.joints["wrist_extension"], self.c.joints["joint_lift"], g0, p,
                             max_moves=int(self.p.get("max_base_moves", 10)))

    def drive_toward(self, xyz_odom, keep_m=0.65, max_m=0.40):
        """Turn to face a spot and drive up so it's keep_m from the base center (at most max_m). Arm in and down
        first. Returns how far it drove (0 if it was already close)."""
        from .world import to_robot
        rel = to_robot(self.pose(), xyz_odom[:2])
        d = min(math.hypot(rel[0], rel[1]) - keep_m, max_m)
        if d < 0.05:
            return 0.0
        self._ok_to(f"drive up {d:.2f} m")
        self.tm.stow_for_base()
        self.tm.move("turn to face it", rotate_mobile_base=math.atan2(rel[1], rel[0]))
        self.tm.move(f"drive up {d:.2f} m", translate_mobile_base=d)
        return d

    def back_up(self, d):
        """Drive straight back d metres (after looking into the bin up close)."""
        if d > 0:
            self.tm.move(f"back up {d:.2f} m", translate_mobile_base=-float(d))

    def go_to(self, xy_odom, max_m=0.6):
        """Turn to face a spot on the floor and drive there (at most max_m). Returns the distance driven."""
        from .world import to_robot
        rel = to_robot(self.pose(), xy_odom[:2])
        d = min(math.hypot(rel[0], rel[1]), max_m)
        if d < 0.03:
            return 0.0
        self._ok_to(f"move {d:.2f} m")
        self.tm.stow_for_base()
        self.tm.move("turn toward the new spot", rotate_mobile_base=math.atan2(rel[1], rel[0]))
        self.tm.move(f"drive {d:.2f} m", translate_mobile_base=d)
        return d

    def bin_reach(self, bin_item, drop_clearance=0.08):
        """Can the arm get over the bin from here, turning only? -> (ok, metres it would have to move up, reason).
        Same plan as the drop (bottle bottom drop_clearance over the rim, arm to the bin's center)."""
        from .geometry import PLANNER_SETTINGS, grasp_center_at_yaw0
        from .orientation_grasp import plan_sequence
        from .world import to_robot
        rel = to_robot(self.pose(), bin_item["xyz"][:2])
        rim = float(bin_item.get("rim_z") or bin_item["xyz"][2])
        g0 = grasp_center_at_yaw0(self.c.position("link_wrist_yaw"), self.c.position("link_grasp_center"))
        p = {**PLANNER_SETTINGS, **{k: self.p[k] for k in PLANNER_SETTINGS if k in self.p}}
        p["base_moves"], p["grasp_depth"] = self.p.get("base_moves", "rotate"), 0.0     # over the center, not past it
        seq = plan_sequence((rel[0], rel[1], rim), "upright", rim + drop_clearance, 0.0,
                            self.c.joints["wrist_extension"], self.c.joints["joint_lift"], g0, p,
                            max_moves=int(self.p.get("max_base_moves", 10)))
        f = seq["final"]
        move = max(0.0, float(f.get("base_translate", 0.0))) if not seq["ok"] else 0.0
        return bool(seq["ok"]), move, "" if seq["ok"] else seq["reason"]

    def save_map(self, memory, path, title=""):
        from .map_drawing import draw_map
        try:
            pose = self.pose()
        except Exception:
            pose = None
        return cv2.imwrite(path, draw_map(memory, pose, self.path, title=title))
