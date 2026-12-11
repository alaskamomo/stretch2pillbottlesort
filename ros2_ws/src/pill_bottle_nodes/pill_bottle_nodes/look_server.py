# look_server node (skill, runs on the ROBOT): "where are the bottles and the bin?"
#   action /pill_bottle/look       turn the head (to a pan, or at a remembered spot), take a fresh YOLO frame and
#                                  locate every bottle / the bin with depth -> SeenObject[] in odom and base_link
#   action /pill_bottle/count_bin  look into the clear bin and count the bottles inside it
# Uses /pill_bottle/detections (bottle_detector on the laptop), the throttled depth + camera_info, tf, and moves the
# head through motion_node.
#   ros2 run pill_bottle_nodes look_server
import math
import os
import time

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
    o.in_bin = bool(extra.get("in_bin", False))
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
            seen = [x for x in io.locate(det, depth, info, kinds=kinds, conf=io._param("target_det_conf"))
                    if math.hypot(x[1][0] - rel[0], x[1][1] - rel[1]) <= radius]
            if seen:
                return seen
    return []


def sharpness(img):
    """Variance of the Laplacian: low = blurry (the head was still moving, or out of focus)."""
    import cv2
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def label_picture(img, det, found, rotate="cw"):
    """YOLO boxes on the raw head image, rotated upright, with a list of what was found along the bottom."""
    import cv2
    import numpy as np
    from .geometry import rotate_image
    img = img.copy()
    colors = {"pill_bottle": (0, 200, 0), "bin": (255, 160, 0)}
    for d in (det.detections if det is not None else []):
        if d.name not in colors:
            continue
        cv2.rectangle(img, (int(d.x_min), int(d.y_min)), (int(d.x_max), int(d.y_max)), colors[d.name], 3)
        cv2.putText(img, f"{d.name} {d.confidence:.2f}", (int(d.x_min), max(20, int(d.y_min) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, colors[d.name], 2)
    img = rotate_image(img, rotate)
    lines = []
    for k, _b, o, e in found:
        if k == "bin":
            lines.append(f"BIN  ({o[0]:+.2f}, {o[1]:+.2f}, {o[2]:+.2f}) m")
        else:
            where = "IN THE BIN" if e.get("in_bin") else ("upright" if e.get("orientation") == "upright" else "knocked over")
            lines.append(f"BOTTLE  ({o[0]:+.2f}, {o[1]:+.2f}, {o[2]:+.2f}) m  {where}"
                         + (f"  ({e['why']})" if e.get("why") and not e.get("in_bin") else ""))
    bar = np.zeros((30 * len(lines) + 20, img.shape[1], 3), np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(bar, t, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return np.vstack([img, bar])


class LookServer(SkillServer):
    def __init__(self):
        super().__init__("look_server")
        self.serve("look", Look, self.look)
        self.serve("count_bin", CountBin, self.count_bin)
        self.node.declare_parameter("save_pictures", True)
        self.node.declare_parameter("sharp_min", 40.0)        # Laplacian variance below this = blurry, try another frame
        self.pic_dir = os.path.expanduser(os.path.join("~/pill_tests/pictures", time.strftime("%Y%m%d")))

    def save_picture(self, found, det, pan):
        """A labelled head-camera picture of a look that found something. Waits for a sharp frame (the head
        has stopped), up to 3 tries, and keeps the sharpest. ~/pill_tests/pictures/<date>/<time>_<what>.jpg"""
        if not self.node.get_parameter("save_pictures").value:
            return
        import cv2
        from .common import image_to_numpy
        best, best_s = None, -1.0
        t = time.time()
        for _ in range(3):
            msg = self.io.c.wait_for("head_color", 2.0, newer_than=t)
            if msg is None:
                break
            img = image_to_numpy(msg)
            sh = sharpness(img)
            if sh > best_s:
                best, best_s = img, sh
            if sh >= float(self.node.get_parameter("sharp_min").value):
                break
            t = time.time()
        if best is None:
            return
        what = "_".join(sorted({k for k, *_ in found}))
        os.makedirs(self.pic_dir, exist_ok=True)
        path = os.path.join(self.pic_dir, f"{time.strftime('%H%M%S')}_pan{math.degrees(pan):+.0f}_{what}.jpg")
        cv2.imwrite(path, label_picture(best, det, found, self.io.s.get("rotate", "cw")))
        self.say(f"   picture: {path}" + ("" if best_s >= float(self.node.get_parameter("sharp_min").value) else " (a bit blurry)"))

    def look(self, g):
        kinds = tuple(g.kinds) or ("bottle", "bin")
        if g.use_target:
            found = near_target(self.io, xyz(g.target), g.radius or self.io.s["reacquire_m"], kinds)
        else:
            self.io.head_or_turn(g.pan, g.tilt if g.tilt else self.io.s["look_tilt"])
            det, depth, info = self.io.frame()
            if det is None:                       # the detector was slow this once: wait a bit and try again
                det, depth, info = self.io.frame()
            if det is None:                       # still nothing: report this view as empty and carry on
                self.say("look: no picture from bottle_detector at this pan (slow or stopped?); skipping it")
                found = []
            else:
                found = self.io.locate(det, depth, info, kinds=kinds)
        if found:
            try:
                self.save_picture(found, det if not g.use_target else None, g.pan)
            except Exception as e:                 # a picture is never worth stopping the run for
                self.say(f"   (couldn't save the picture: {e})")
        res = Look.Result()
        res.objects = [seen_msg(k, b, o, e) for k, b, o, e in found]
        res.message = f"{len(found)} found"
        def desc(k, o, e):
            if k != "bottle":
                return f"{k} ({o[0]:+.2f}, {o[1]:+.2f})"
            show = self.io.s.get("use_orientation", True)
            w = "in the bin" if e.get("in_bin") else ("" if not show else
                                                     "upright" if e.get("orientation") == "upright" else "knocked over")
            return (f"bottle ({o[0]:+.2f}, {o[1]:+.2f})" + (f" {w}" if w else "")
                    + (f" [{e['why']}]" if e.get("why") and show else ""))
        self.say(f"look: {', '.join(desc(k, o, e) for k, _b, o, e in found) or 'nothing'}")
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
