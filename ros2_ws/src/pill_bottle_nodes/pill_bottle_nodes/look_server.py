# look_server node (skill, runs on the ROBOT): "where are the bottles and the bin?"
#   action /pill_bottle/look       turn the head (to a pan, or at a remembered spot), take a fresh YOLO frame and
#                                  locate every bottle / the bin with depth -> SeenObject[] in odom and base_link
#   action /pill_bottle/count_bin  look into the clear bin and count the bottles inside it
# Uses /pill_bottle/detections (bottle_detector on the laptop), the throttled depth + camera_info, tf, and moves the
# head through motion_node.
#   ros2 run pill_bottle_nodes look_server
import math

from pill_bottle_interfaces.action import CountBin, Look
from pill_bottle_interfaces.msg import SeenObject

from .actions import point, xyz
from .skill_base import SkillServer
from .world import to_robot


def seen_msg(kind, xyz_base, xyz_odom, extra):
    o = SeenObject()
    o.kind = kind
    o.position = point(xyz_odom)
    o.position_base = point(xyz_base)
    o.confidence = float(extra.get("confidence", 0.0))
    o.orientation = str(extra.get("orientation", ""))
    o.tilt_deg = float(extra.get("tilt_deg", 0.0))
    o.surface_z = float(extra.get("surface_z", 0.0))
    o.axis_yaw = float(extra.get("axis_yaw", 0.0))
    o.num_points = int(extra.get("num_points", 0))
    o.rim_z = float(extra.get("rim_z", 0.0))
    return o


def near_target(io, target, radius, kinds, pans=(0.0, 0.3, -0.3)):
    """Look at a remembered odom spot (and a little either side); everything of `kinds` within radius of it, from
    the first view that has any. Same search as RosIO.reacquire."""
    rel = to_robot(io.pose(), target[:2])
    r = math.hypot(*rel)
    for dp in pans:
        ang = math.atan2(rel[1], rel[0]) + dp
        io.look_at_base((r * math.cos(ang), r * math.sin(ang), target[2]))
        for i in range(3):
            det, depth, info = io.frame(settle=i == 0)
            seen = [x for x in io.locate(det, depth, info, kinds=kinds)
                    if math.hypot(x[1][0] - rel[0], x[1][1] - rel[1]) <= radius]
            if seen:
                return seen
    return []


class LookServer(SkillServer):
    def __init__(self):
        super().__init__("look_server")
        self.serve("look", Look, self.look)
        self.serve("count_bin", CountBin, self.count_bin)

    def look(self, g):
        kinds = tuple(g.kinds) or ("bottle", "bin")
        if g.use_target:
            found = near_target(self.io, xyz(g.target), g.radius or self.io.s["reacquire_m"], kinds)
        else:
            self.io.head(g.pan, self.io.s["look_tilt"])
            det, depth, info = self.io.frame()
            if det is None:
                raise RuntimeError("no detections: is bottle_detector running on the laptop?")
            found = self.io.locate(det, depth, info, kinds=kinds)
        res = Look.Result()
        res.objects = [seen_msg(k, b, o, e) for k, b, o, e in found]
        res.message = f"{len(found)} found"
        self.say(f"look: {', '.join(f'{k} ({o[0]:+.2f}, {o[1]:+.2f})' for k, _b, o, _e in found) or 'nothing'}")
        return res

    def count_bin(self, g):
        rim = g.rim_z if g.rim_z > 0 else 0.2
        n = self.io.count_in_bin({"xyz": xyz(g.bin), "rim_z": rim})
        res = CountBin.Result()
        res.count = -1 if n is None else int(n)
        self.say(f"count_bin: {'bin not seen' if n is None else n}")
        return res


def main():
    LookServer().spin()
