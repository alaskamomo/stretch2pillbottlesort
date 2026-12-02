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

    def look(self, pan):
        from pill_bottle_interfaces.action import Look
        g = Look.Goal()
        g.pan = float(pan)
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
    def pick(self, item):
        from pill_bottle_interfaces.action import PickBottle
        self._ok_to(f"pick up {item['id']}")
        g = PickBottle.Goal()
        g.use_target, g.target, g.item_id = True, point(item["xyz"]), str(item["id"])
        g.read_label = bool(self.p.get("read_label", True))
        r = self._call("pick", g, 900.0)
        if r.status == "canceled":
            raise RuntimeError("pick was canceled")
        out = {"status": r.status if r.status != "error" else "missed", "why": r.why,
               "orientation": r.orientation or None, "verified": r.verified}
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

    def save_map(self, memory, path, title=""):
        from .map_drawing import draw_map
        try:
            pose = self.pose()
        except Exception:
            pose = None
        return cv2.imwrite(path, draw_map(memory, pose, self.path, title=title))
