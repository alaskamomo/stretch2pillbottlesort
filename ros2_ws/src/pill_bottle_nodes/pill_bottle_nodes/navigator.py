# navigator node (skill, runs on the ROBOT): getting the base somewhere without hitting anything.
#   action /pill_bottle/drive_to   DriveTo: plan around the obstacles it's given + what the lidar sees, drive in
#                                  <= 0.5 m steps, check the lidar strip before every drive, replan when blocked
#   action /pill_bottle/move_base  MoveBase: one turn or drive (arm stowed first), lidar-checked
#   topic  /pill_bottle/obstacles  lidar obstacles in odom, about once a second (Obstacles)
# Path planning is world.py + mission.Mission.drive_to, the same code the simulated-room tests run.
#   ros2 run pill_bottle_nodes navigator
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup

from pill_bottle_interfaces.action import DriveTo, MoveBase
from pill_bottle_interfaces.msg import Obstacles

from .actions import circles, from_circles, xyz
from .mission import MISSION_SETTINGS, Mission
from .skill_base import SkillServer
from .world import WORLD_SETTINGS, WorldMemory, corridor_blocked, rear_blocked, scan_clusters, scan_points
from .world_robot import _tp


class NavMemory:
    """What Mission.drive_to needs from a memory: the caller's obstacles (fixed) + lidar obstacles found on the way.
    Lidar blobs on a known bottle or the bin are that object, not a new obstacle (as in WorldMemory)."""

    def __init__(self, known, s):
        self.known = [tuple(c) for c in known]
        self.lidar = WorldMemory(s)
        for x, y, _r, i in self.known:
            if i and (i == "bin" or i.startswith("bottle")):
                self.lidar.items.append({"id": i, "type": "bin" if i == "bin" else "bottle", "xyz": (x, y, 0.0),
                                         "n_seen": 1})

    def obstacles(self, *a, **k):
        return self.known + self.lidar.obstacles(avoid_objects=False)

    def add_obstacles(self, found):
        return self.lidar.add_obstacles(found)

    def found(self):
        return self.lidar.obstacles(avoid_objects=False)


def move_checked(io, kind, amount, s):
    """One base move. Returns (ok, why, blocked_at)."""
    if kind == "rotate":
        io.rotate(amount)
        return True, "", -1.0
    if kind != "translate":
        raise RuntimeError(f"MoveBase kind must be rotate or translate, not '{kind}'")
    pts = io.scan_robot()
    hit = corridor_blocked(pts, amount, s) if amount >= 0 else rear_blocked(pts, amount, s)
    if hit is not None:
        return False, f"something {hit:.2f} m {'ahead' if amount >= 0 else 'behind'}", float(hit)
    io.translate(amount)
    return True, "", -1.0


class Navigator(SkillServer):
    def __init__(self):
        super().__init__("navigator", dict(WORLD_SETTINGS, **MISSION_SETTINGS))
        self.serve("drive_to", DriveTo, self.drive_to)
        self.serve("move_base", MoveBase, self.move_base)
        self.obs_pub = self.node.create_publisher(Obstacles, "/pill_bottle/obstacles", 1)
        self.node.create_timer(1.0, self.publish_obstacles, callback_group=MutuallyExclusiveCallbackGroup())

    def drive_to(self, g):
        mem = NavMemory(from_circles(g.obstacles), self.tm.p)
        m = Mission(self.io, mem, self.tm.p, self.say)
        ok, why = m.drive_to(xyz(g.target)[:2], stand=g.stand, what=g.what or "target",
                             stand_off=g.stand_off if g.stand_off > 0 else None)
        res = DriveTo.Result()
        res.success, res.why = bool(ok), why
        res.replans, res.detours = m.stats["replans"], m.stats["detours"]
        res.stopped_by_lidar, res.drives = m.stats["stopped_by_lidar"], m.stats["drives"]
        res.obstacles_seen = circles(mem.found())
        return res

    def move_base(self, g):
        if g.check_lidar:
            ok, why, hit = move_checked(self.io, g.kind, g.amount, self.tm.p)
        else:
            (self.io.rotate if g.kind == "rotate" else self.io.translate)(g.amount)
            ok, why, hit = True, "", -1.0
        res = MoveBase.Result()
        res.success, res.why, res.blocked_at = ok, why, hit
        return res

    def publish_obstacles(self):
        msg = self.tm.c.latest("scan")
        if msg is None:
            return
        try:
            T = self.tm.c.matrix("odom", msg.header.frame_id, msg.header.stamp)
        except Exception:
            return
        out = []
        for cx, cy, r in scan_clusters(scan_points(list(msg.ranges), msg.angle_min, msg.angle_increment)):
            o = _tp(T, [(cx, cy, 0.0)])[0]
            out.append((float(o[0]), float(o[1]), r))
        ob = Obstacles()
        ob.header.stamp = msg.header.stamp
        ob.header.frame_id = "odom"
        ob.obstacles = circles(out)
        self.obs_pub.publish(ob)


def main():
    Navigator().spin()
