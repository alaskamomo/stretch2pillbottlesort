# world_robot.py: the robot-side building blocks the skill nodes (look_server, grasp_server, navigator) are made of.
# RosIO talks to the robot directly: moves through motion_node, the head camera + depth, the lidar and tf.
# (The mission and testers don't use it; they call the skill nodes' actions through action_io.ActionIO.)
#   look(pan)        head to pan -> YOLO boxes -> depth points -> bottles (with orientation) and the bin, in odom
#   scan_circles()   lidar -> obstacles in odom;  scan_robot(): lidar points in base_link for the live check
#   rotate / translate   base moves through motion_node (arm in and lifted clear of the lidar first)
#   pick(item)       look at the saved spot, plan (turn/drive the base), grasp (retries), verify, read the label
#   drop(bin)        T12: turn/drive until the bin is beside the arm, lift over the rim, reach, open, retract
#   count_in_bin     bottles the head camera sees inside the bin's box
import math
import os
import time

import cv2
import numpy as np

from .common import depth_to_meters, image_to_numpy
from .geometry import (PLANNER_SETTINGS, box_points, mask_points, classify_bottle, surface_strip_points, grasp_center_at_yaw0, look_at,
                       transform_points, wrap)
from .world import bin_from_points, plan_drop, pose_from_matrix, scan_clusters, scan_points, to_robot

ROBOT_WORLD_SETTINGS = {
    "look_tilt": -0.40,            # head tilt for a look-around (rad): across a table top about 1 m out (Dec 9; was
                                   # -0.55, aimed at the floor). Bottles on the floor: ros2 param set /look_server look_tilt -0.6
    "look_settle_s": 1.2,          # wait after a head move (YOLO runs at about 2 Hz)
    "det_conf": 0.40,              # YOLO confidence to accept a bottle/bin while looking around
    "bottle_class": "pill_bottle",
    "bin_class": "bin",            # the detector needs this class (T11)
    "min_points": 30,              # depth points needed on a box
    "min_range_m": 0.22,           # closer than this to base_link = part of the robot
    "max_see_m": 3.5,              # ignore anything farther (depth is too noisy)
    "require_lidar": True,         # no /scan -> refuse to drive (set false only to test without the lidar)
    "travel_lift": 0.35,           # lift at least this high before driving, so the arm is above the lidar
    "reacquire_m": 0.35,           # a bottle within this of where it should be is the same bottle
    "pick_attempts": 3,
    "base_moves": "all",
    "look_lift": 0.85,             # before a look the arm comes in and, if higher, down to this lift (m): above a table
                                   # (never under it) and below the head camera's line of sight
    "look_lift_above": 0.95,       # ...only when the lift is above this (the "hold it up to the camera" pose)
    "floor_tilt_below": -0.6,      # a head tilt below this is a floor look (the arm goes up to look_lift first)
    "floor_turn_rad": 0.6,         # floor looks more than this far to the side: turn the base and look past the front
    "drive_up_max_m": 2.50,        # a bottle or the bin out of the arm's reach -> turn to face it, drive up (up to this
                                   # much per bottle), then replan. Big on purpose: where the robot starts shouldn't
                                   # matter (Dec 9: 0.40 + the start back-up = "out of reach"). 0 = never drive
    "bin_stop_short_m": 0.10,      # driving up to the bin to drop: stop this much short (bin still in view)...
    "bin_inch_from_m": 0.20,       # ...then, once it's this close to reaching, inch closer
    "bin_inch_m": 0.05,            # ...this much at a time
    "drive_stand_off_m": 0.45,     # ...but never drive closer than this to it (base center), so the base stays clear
                                   # of the table           # all = turn and drive for a grab/drop; rotate = turn in place only (the demo);
                                   # none = never. A bottle it can't reach is reported, not driven to.
                                   # robot.launch.py base_moves:=rotate sets this on grasp_server AND grasp_planner
    "verify_pick": True,
    # SAM 3 masks (Dec 11), from sam3_masker on the laptop. Only where the YOLO box is the problem: the bin is in view
    # AND a bottle's box overlaps it, before a drop, and when counting the bin. "off" = YOLO boxes only;
    # "always" = every look (slow: ~2 s a look on a GPU). Not running -> YOLO boxes, nothing breaks.
    "sam3": "auto",
    "sam3_timeout_s": 30.0,
    # Grab check (Dec 10): after each grab, claw up and in, turn the base SLIGHTLY away from the table, look at the
    # claw. The bottle's old spot on the table is ignored (a bottle still sitting there never counts as held).
    "check_turn_deg": 30.0,
    "claw_moved_m": 0.10,          # a bottle the camera sees in the claw must be this far from where it was sitting
    "claw_not_bin_m": 0.20,
    # Dec 11: upright / knocked-over guessing OFF for the demo (it called upright bottles knocked over and used the
    # wrong grab). Off = every bottle is upright (normal grab). run_laptop.sh sets PILL_ORIENTATION=off for the demo.
    "use_orientation": os.environ.get("PILL_ORIENTATION", "on").lower() != "off",
    "bin_scan_deg": (30, -30, 60, -60, 90, -90, 135, -135, 180),   # head scan (from where it thinks the bin is)
    "bin_memory_drive_m": 0.20,    # up close only: if the bin drops out of view, its last seen spot may be used
                                   # for at most this much driving. Otherwise it must SEE the bin before moving.        # a "bin" detected this close to the claw is the claw holding a bottle: ignored
    # FLOOR bottles (Dec 10): before looking for one to grab it, turn the base to face it (the arm side is then out of
    # the picture) and back up if it's too close for the head camera to see/measure.
    "floor_below_m": 0.30,         # a bottle lower than this is on the floor
    "floor_see_min_m": 0.60,       # the head camera can't see/measure the floor closer than this (base center)
    "floor_face_rad": 0.35,        # floor bottle more than this off straight ahead: turn the base to face it
    "drop_clearance_m": 0.08,      # bottle bottom this far above the bin rim when it lets go
    "bin_depth_offset_m": 0.10,    # bin center = its NEAR wall + this (half the bin's short side; measure yours)
    "bin_inside_m": 0.12,
    # Upright vs knocked over: how high the bottle's TOP is over the table right under it. Upright ~8 cm, knocked
    # over ~4 cm (one bottle diameter). Each look prints "top N cm". If yours differ, set the cut-offs halfway:
    #   ros2 param set /look_server upright_top_min_m 0.06     (and /grasp_server, which looks again before a grab)
    "same_box_bottle_m": 0.05,     # two bottle boxes in one picture closer than this = the same bottle
    "bottle_det_conf": 0.25,       # bottles in ANY look: a knocked-over bottle scores lower than an upright one.
                                   # Below det_conf it must also be bottle-sized:
    "bottle_max_size_m": 0.14,     # ...no side of its depth points longer than this
    "target_det_conf": 0.25,       # looking right at a remembered bottle: accept weaker detections (a knocked-over
                                   # bottle scores lower than an upright one)
    "upright_top_min_m": 0.057,
    "lying_top_max_m": 0.050,          # a bottle this close to the bin's center (x, y) is inside it
    "drop_wait_s": 1.0,
}


def _tp(T, pts):
    return transform_points(np.asarray(T, float), np.asarray(pts, float).reshape(-1, 3))


class RosIO:
    def __init__(self, tm, s=None):
        self.tm, self.c = tm, tm.c
        self.p = tm.p
        self.s = dict(ROBOT_WORLD_SETTINGS, **(s or {}))
        self.path = []                 # odom (x, y) after every base move, for the map picture
        self.avoid = []                # odom (x, y) of the OTHER bottles while picking one: never grab those instead
        self._labels = None            # (detection-frame stamp, uint8 label image) from sam3_masker
        self._sam3_off_until = 0.0     # sam3_masker not running: don't ask again until then

    def say(self, text):
        self.tm.say(text)

    # ---------- where things are ----------
    def pose(self):
        return pose_from_matrix(self.c.matrix("odom", "base_link"))

    def holding(self):
        """True if the claw is closed on something (motor effort), so the arm must not be moved around."""
        try:
            _f, e = self.c.finger()
        except AttributeError:
            return False
        return e is not None and abs(e) >= self.p.get("grip_effort_min", 3.0)

    def clear_view(self, floor=False):
        """Arm in and (if it's up at the camera) down to look_lift, before EVERY look (Dec 9: the raised arm hid the
        bottle and it was 'lost'). Same while holding a bottle. (The one time the arm is meant to be in view is the
        "hold it up to the head camera" check, which doesn't go through here.)"""
        j = self.c.joints
        if j.get("wrist_extension", 0.0) > 0.02:
            try:
                self.tm.move("arm in (out of the camera's view)", wrist_extension=0.0)
            except Exception as e:
                if "cancel" in str(e).lower():
                    raise
                # the claw is resting on something (Dec 9 log): lift it off first, then pull the arm in
                self.say(f"   pulling the arm in hit something ({e}); lifting it 5 cm first")
                self.tm.move("lift the claw up off it", joint_lift=min(j.get("joint_lift", 0.5) + 0.05, 1.05))
                self.tm.move("arm in (out of the camera's view)", wrist_extension=0.0)
        if j.get("joint_lift", 0.0) > self.s["look_lift_above"]:
            self.tm.move("lift down (out of the camera's view)", joint_lift=self.s["look_lift"], joint_wrist_pitch=0.0)
        elif floor and j.get("joint_lift", 1.0) < self.s["look_lift"] - 0.05:
            # looking DOWN at the floor: a low arm is right in the picture (Dec 9: "not there" for a floor bottle
            # because the arm covered it). Arm in first, then up to table height, out of the way.
            self.tm.move("lift the arm up out of the floor view", joint_lift=self.s["look_lift"], joint_wrist_pitch=0.0)

    def head(self, pan, tilt):
        self.clear_view(floor=tilt < self.s["floor_tilt_below"])
        pan = max(-4.0, min(1.7, pan))
        self.tm.move("look", joint_head_pan=pan, joint_head_tilt=max(-1.5, min(0.5, tilt)))

    def head_or_turn(self, pan, tilt):
        """Floor look off to the side: the arm side would be in the picture, so turn the BASE to that direction
        and look down past the front instead. Table looks just turn the head."""
        if tilt < -0.6 and abs(pan) > self.s["floor_turn_rad"]:
            self.rotate(pan)
            pan = 0.0
        self.head(pan, tilt)

    def look_at_base(self, xyz_base):
        pan, tilt = look_at(self.c.position("link_head_tilt"), xyz_base)
        self.head(pan, tilt)

    def frame(self, settle=True, masks=None):
        """Fresh detections + the latest depth and camera info.
        masks: None = SAM 3 masks only if a bottle's box overlaps the bin's (setting sam3 "auto"), True = whenever the
        bin is in view (drop, bin count), False = never. locate() uses them for that frame automatically."""
        if settle:
            time.sleep(self.s["look_settle_s"])
        t = time.time()
        det = self.c.wait_for("detections", 3.0, newer_than=t)
        depth = self.c.latest("depth")
        info = self.c.latest("camera_info")
        if det is not None and self._want_masks(det, masks):
            got = self._get_masks()
            if got is not None:
                det = got
        return det, depth, info

    def _want_masks(self, det, masks):
        mode = str(self._param("sam3")).lower()
        if mode == "off" or masks is False or time.time() < self._sam3_off_until:
            return False
        if mode == "always":
            return len(det.detections) > 0
        bins = [d for d in det.detections if d.name == self.s["bin_class"] and d.confidence >= self.s["det_conf"]]
        if not bins:
            return False
        if masks:
            return True
        overlap = lambda a, b: min(a.x_max, b.x_max) > max(a.x_min, b.x_min) and min(a.y_max, b.y_max) > max(a.y_min, b.y_min)
        return any(overlap(d, b) for d in det.detections if d.name == self.s["bottle_class"] for b in bins)

    def _get_masks(self):
        """Ask sam3_masker for masks; returns the detection frame it masked (its boxes) or None (use YOLO boxes)."""
        t = time.time()
        for k in ("masks", "masked_detections"):
            self.c._ensure(k, 0.0)                 # subscribe BEFORE asking, so the answer isn't missed
        ok, msg = self.c.sam3_mask(float(self._param("sam3_timeout_s")))
        if not ok:
            if "isn't running" in msg:
                self._sam3_off_until = time.time() + 60.0
            self.say(f"   (SAM 3 masks not used: {msg}; using the YOLO boxes)")
            return None
        lab = self.c.wait_for("masks", 3.0, newer_than=t)
        mdet = self.c.wait_for("masked_detections", 0.5, newer_than=t)
        if lab is None or mdet is None or (lab.header.stamp.sec, lab.header.stamp.nanosec) != \
                (mdet.header.stamp.sec, mdet.header.stamp.nanosec):
            self.say("   (SAM 3 masks didn't arrive; using the YOLO boxes)")
            return None
        self._labels = ((lab.header.stamp.sec, lab.header.stamp.nanosec), image_to_numpy(lab))
        self.say(f"   SAM 3: {msg}")
        return mdet

    def locate(self, det, depth_msg, info, kinds=("bottle", "bin"), min_range=None, conf=None):
        """[(kind, xyz_base, xyz_odom, extra)] for every bottle/bin box with enough depth points."""
        if det is None or depth_msg is None or info is None:
            return []
        depth = depth_to_meters(depth_msg)
        if depth.shape != (det.image_height, det.image_width):
            self.say(f"   depth {depth.shape} doesn't match the color image; is align_depth on?")
            return []
        K = list(info.k)
        T_base_cam = self.c.matrix("base_link", det.header.frame_id, det.header.stamp)
        T_odom_base = self.c.matrix("odom", "base_link", det.header.stamp)
        cam_xy = (T_base_cam[0][3], T_base_cam[1][3])
        names = {self.s["bottle_class"]: "bottle", self.s["bin_class"]: "bin"}
        lab = None
        if self._labels is not None and self._labels[0] == (det.header.stamp.sec, det.header.stamp.nanosec) \
                and self._labels[1].shape == depth.shape:
            lab = self._labels[1]

        def pts_for(j, d, band):
            """SAM 3 mask pixels for detection j if this frame was masked (the bin's mask has the bottles cut out),
            else the YOLO box."""
            if lab is not None:
                m = lab == (j + 1)
                if m.sum() >= 50:
                    return mask_points(depth, m, K, band=band)
            return box_points(depth, (d.x_min, d.y_min, d.x_max, d.y_max), K, band=band)

        bins = []                                  # (box, distance from the camera to the bin's front wall)
        for j, d in enumerate(det.detections):
            if d.name == self.s["bin_class"] and d.confidence >= self.s["det_conf"]:
                bp = pts_for(j, d, 0.30)
                if len(bp) >= self.s["min_points"]:
                    bp = _tp(T_base_cam, bp)
                    wall = min(math.hypot(q[0] - cam_xy[0], q[1] - cam_xy[1]) for q in bp)
                    bins.append(((d.x_min, d.y_min, d.x_max, d.y_max), wall))
        try:                                       # where the claw is (base_link): a "bin" there is the claw + bottle
            grip = tuple(self.c.position("link_grasp_center"))[:3]
        except Exception:
            grip = None
        out = []
        for j, d in enumerate(det.detections):
            kind = names.get(d.name)
            need = self.s["det_conf"] if conf is None else conf
            if kind == "bottle":                  # knocked-over bottles score lower than upright ones (Dec 9: ignored)
                need = min(need, self._param("bottle_det_conf"))
            if kind not in kinds or d.confidence < need:
                continue
            band = 0.06 if kind == "bottle" else 0.30
            pts = pts_for(j, d, band)
            if len(pts) < self.s["min_points"]:
                continue
            near = float(np.median(pts[:, 2]))                     # camera depth of the object (before _tp)
            pts = _tp(T_base_cam, pts)
            if kind == "bottle" and d.confidence < self.s["det_conf"]:
                # a weaker detection only counts if it's bottle-sized (not a cup, a cable, a shadow on the table)
                ext = np.percentile(pts, 95, axis=0) - np.percentile(pts, 5, axis=0)
                if max(ext) > self.s["bottle_max_size_m"] or max(ext[:2]) < 0.02:
                    continue
            extra = {"confidence": round(float(d.confidence), 2)}
            if kind == "bottle":
                strip = surface_strip_points(depth, (d.x_min, d.y_min, d.x_max, d.y_max), K, near)
                surf = float(np.median(_tp(T_base_cam, strip)[:, 2])) if len(strip) >= 10 else None
                info_b = classify_bottle(pts, radius=PLANNER_SETTINGS["bottle_radius"],
                                         length=PLANNER_SETTINGS["bottle_length"], surface_z=surf,
                                         upright_top_min=self._param("upright_top_min_m"),
                                         lying_top_max=self._param("lying_top_max_m"))
                xyz = tuple(float(v) for v in info_b["center"])
                if not self.s.get("use_orientation", True):
                    info_b = dict(info_b, orientation="upright", tilt_deg=0.0)
                extra.update(orientation=info_b["orientation"], tilt_deg=round(info_b["tilt_deg"]),
                             surface_z=round(info_b["surface_z"], 3), axis_yaw=round(info_b["axis_yaw"], 3),
                             num_points=int(len(pts)),
                             why=(f"top {info_b['top'] * 100:.1f} cm over the table" if info_b.get("top") is not None
                                  else f"no table under it; shape {info_b.get('height', 0) * 100:.1f} cm tall, "
                                       f"{info_b.get('width', 0) * 100:.1f} cm wide"))
                dist_cam = math.hypot(xyz[0] - cam_xy[0], xyz[1] - cam_xy[1])
                extra["in_bin"] = any(bottle_in_bin_box((d.x_min, d.y_min, d.x_max, d.y_max), box, dist_cam, wall)
                                      for box, wall in bins)
            else:
                xyz, rim = bin_from_points(pts, cam_xy, self.s["bin_depth_offset_m"])
                if grip is not None and math.dist(xyz, grip) < self.s["claw_not_bin_m"]:
                    continue     # Dec 10: the bottle held in the claw was boxed as a "bin": that's not the bin
                extra.update(rim_z=round(rim, 3))
            dist = math.hypot(xyz[0], xyz[1])
            if dist < (self.s["min_range_m"] if min_range is None else min_range) or dist > self.s["max_see_m"]:
                continue
            odom = _tp(T_odom_base, [xyz])[0]
            out.append((kind, xyz, tuple(float(v) for v in odom), extra))
        return dedupe_bottles(out, self.s["same_box_bottle_m"])

    def _param(self, k):
        """A setting, read LIVE from the node's parameters when it has one (ros2 param set takes effect at once)."""
        try:
            if self.c.has_parameter(k):
                return self.c.get_parameter(k).value
        except Exception:
            pass
        return self.s.get(k, ROBOT_WORLD_SETTINGS[k])

    def check_in_claw_away(self, origin_odom=None):
        """Dec 10: 'holding it' when it wasn't - the head camera saw the bottle still ON THE TABLE right under the
        claw. So: arm in, turn the base AWAY from the table, then look at the claw. Nothing behind it but the room.
        Returns True if a bottle is in the claw. Leaves the base turned; turn_back() undoes the turn."""
        self._yaw_before_check = self.pose()[2]
        lift = self.c.joints.get("joint_lift", 0.8)
        self.tm.move("lift well above the table (clear of the bin and other bottles)", joint_lift=min(lift + 0.15, self.p.get("lift_max", 1.05)))
        self.tm.move("arm in", wrist_extension=0.0)
        if abs(self.s["check_turn_deg"]) > 1.0:
            self.tm.move(f"turn {self.s['check_turn_deg']:.0f} deg away from the table to check the claw",
                         rotate_mobile_base=wrap(math.radians(self.s["check_turn_deg"])))
            self._mark()
        seen = self.bottle_in_claw(not_at=origin_odom)
        self.say("   claw check (turned slightly away, the bottle's old spot ignored): "
                 + ("bottle IN the claw" if seen else "NO bottle in the claw"))
        return seen

    def turn_back(self):
        y0 = getattr(self, "_yaw_before_check", None)
        if y0 is None:
            return
        d = wrap(y0 - self.pose()[2])
        self._yaw_before_check = None
        if abs(d) < 0.03:                         # it didn't turn (check_turn_deg 0)
            return
        self.tm.move("arm in", wrist_extension=0.0)
        self.tm.move("turn back toward the table", rotate_mobile_base=d)
        self._mark()

    def bottle_in_claw(self, frames=6, near_m=0.12, not_at=None):
        """Hold the claw up to the head camera and check a pill bottle is IN it (its depth points within near_m of
        the grasp center), not just somewhere in the picture. The one time the arm is meant to be in view."""
        p = self.tm.p
        self.tm.move("raise the claw", joint_lift=min(p.get("hold_lift", 0.9), 1.05))
        if abs(self.c.joints.get("joint_wrist_pitch", 0.0)) > 0.05:
            self.tm.move("level the wrist", joint_wrist_pitch=0.0)
        self.tm.hold_up()
        grip = self.c.position("link_grasp_center")
        for _ in range(frames):
            det, depth, info = self.frame()
            for _kind, xyz, odom, _e in self.locate(det, depth, info, kinds=("bottle",), min_range=0.0):
                if not_at is not None and math.hypot(odom[0] - not_at[0], odom[1] - not_at[1]) < self.s["claw_moved_m"]:
                    continue                      # that's the bottle still sitting where it was, not one in the claw
                if grip is not None and math.dist(xyz, tuple(grip)[:3]) <= near_m:
                    return True
        return False

    def look(self, pan):
        self.head(pan, self.s["look_tilt"])
        det, depth, info = self.frame()
        return [(kind, odom, extra) for kind, _b, odom, extra in self.locate(det, depth, info)]

    # ---------- lidar ----------
    def _scan(self):
        msg = self.c.wait_for("scan", 2.0, newer_than=time.time() - 0.5)
        if msg is None:
            if self.s["require_lidar"]:
                raise RuntimeError("no /scan from the lidar. Start it: ros2 launch pill_bottle_nodes robot.launch.py "
                                   "lidar:=true (or -p require_lidar:=false to test without it, at your own risk)")
            return None, []
        return msg, scan_points(list(msg.ranges), msg.angle_min, msg.angle_increment)

    def scan_circles(self):
        msg, pts = self._scan()
        if msg is None:
            return []
        T = self.c.matrix("odom", msg.header.frame_id, msg.header.stamp)
        out = []
        for cx, cy, r in scan_clusters(pts):
            o = _tp(T, [(cx, cy, 0.0)])[0]
            out.append((float(o[0]), float(o[1]), r))
        return out

    def scan_robot(self):
        msg, pts = self._scan()
        if msg is None:
            return []
        T = self.c.matrix("base_link", msg.header.frame_id, msg.header.stamp)
        good = [(p[0], p[1], 0.0) for p in pts if p is not None]
        return [(float(q[0]), float(q[1])) for q in _tp(T, good)] if good else []

    # ---------- base ----------
    def before_drive(self):
        self.tm.stow_for_base()
        lift = self.c.joints.get("joint_lift", 1.0)
        if lift < self.s["travel_lift"]:
            self.tm.move("raise the arm above the lidar", joint_lift=self.s["travel_lift"])

    def rotate(self, rad):
        self.before_drive()
        self.tm.move(f"turn the base {math.degrees(wrap(rad)):+.0f} deg", rotate_mobile_base=wrap(rad))
        self._mark()

    def translate(self, m):
        self.before_drive()
        self.tm.move(f"drive {m:+.2f} m", translate_mobile_base=m)   # tm.move splits long drives into safe steps
        self._mark()

    def _mark(self):
        try:
            self.path.append(self.pose()[:2])
        except Exception:
            pass

    # ---------- picking ----------
    def see_floor_spot(self, target_odom):
        """A bottle on the floor: face it with the base (the arm is then out of the camera's view) and back up if
        it's too close for the head camera. Turning and backing up only (never drives toward anything)."""
        if target_odom[2] >= self.s["floor_below_m"]:
            return
        rel = to_robot(self.pose(), target_odom[:2])
        r, ang = math.hypot(*rel), math.atan2(rel[1], rel[0])
        back = self.s["floor_see_min_m"] - r + 0.05
        if back > 0.0:
            left = self.s["drive_up_max_m"] - getattr(self, "_driven", 0.0)
            back = min(back, max(left, 0.0))
        if abs(ang) > self.s["floor_face_rad"] or back > 0.02:
            self.say(f"   it's on the floor {r:.2f} m away: turning to face it" + (f" and backing up {back:.2f} m"
                                                                                  " so the head camera can see it"
                                                                                  if back > 0.02 else ""))
            self.rotate(ang)
            if back > 0.02:
                self.translate(-back)
                self._driven = getattr(self, "_driven", 0.0) + back

    def remembered_state(self, target_odom, st_old, yaw_old):
        """The bottle where it was last seen (odom), as a BottleState from where the base is NOW. Used when it can't
        be seen again right after a base move (Dec 10: lost a floor bottle right next to it)."""
        pose = self.pose()
        rel = to_robot(pose, target_odom[:2])
        extra = {"orientation": st_old.orientation, "tilt_deg": st_old.axis_tilt_deg,
                 "axis_yaw": wrap(st_old.axis_yaw + yaw_old - pose[2]), "surface_z": st_old.surface_z,
                 "confidence": st_old.confidence, "num_points": st_old.num_points}
        return make_state((rel[0], rel[1], st_old.position.z), extra)

    def reacquire(self, target_odom, pans=(0.0, 0.3, -0.3), face=True):
        """Look at where the bottle should be; return a BottleState (base_link) for the bottle nearest that spot,
        or None. Uses every bottle box in view (the localizer only publishes the most confident one, which may
        be a different bottle when several are out)."""
        if face:                                   # not mid-plan: the planner just turned the arm toward it
            self.see_floor_spot(target_odom)
        pose = self.pose()
        rel = to_robot(pose, target_odom[:2])
        for dp in pans:
            ang = math.atan2(rel[1], rel[0]) + dp
            r = math.hypot(*rel)
            self.look_at_base((r * math.cos(ang), r * math.sin(ang), target_odom[2]))
            for _ in range(3):
                det, depth, info = self.frame(settle=_ == 0)
                seen = [x for x in self.locate(det, depth, info, kinds=("bottle",), conf=self._param("target_det_conf"))
                        if math.hypot(x[1][0] - rel[0], x[1][1] - rel[1]) <= self.s["reacquire_m"]
                        and not self.is_other_bottle(x[2], target_odom)]
                if seen:
                    kind, xyz, odom, extra = min(seen, key=lambda x: math.hypot(x[1][0] - rel[0], x[1][1] - rel[1]))
                    return make_state(xyz, extra)
        return None

    def is_other_bottle(self, odom_xy, target_odom):
        """Closer to one of the OTHER known bottles than to the one being picked? Then it's that one (Dec 9: the
        knocked-over bottle wasn't detected up close and it grabbed the upright one next to it instead)."""
        d = math.hypot(odom_xy[0] - target_odom[0], odom_xy[1] - target_odom[1])
        return any(math.hypot(odom_xy[0] - a[0], odom_xy[1] - a[1]) < d for a in self.avoid)

    def to_odom(self, st):
        T = self.c.matrix("odom", "base_link")
        o = _tp(T, [(st.position.x, st.position.y, st.position.z)])[0]
        return tuple(float(v) for v in o)

    def drive_up(self, rel_xy, need_m, what):
        """Turn-only mode, something just out of reach: turn the front of the base to face it and drive up need_m
        (+3 cm), within drive_up_max_m in total and never closer than stand_off_m. True if it drove."""
        r = math.hypot(rel_xy[0], rel_xy[1])
        left = self.s["drive_up_max_m"] - self._driven
        if need_m < 0:                                # too close (a bottle on the floor next to the base): back up
            d = min(-need_m + 0.03, left)
            if d < -need_m:
                self.say(f"   {what} is too close and backing up {-need_m:.2f} m isn't allowed (max "
                         f"{self.s['drive_up_max_m']:.2f} m); skipping it")
                return False
            self.say(f"   {what} is too close: turning to face it and backing up {d:.2f} m, then replanning")
            self.rotate(math.atan2(rel_xy[1], rel_xy[0]))
            self.translate(-d)
            self._driven += d
            return True
        d = min(need_m + 0.03, r - self.s["drive_stand_off_m"], left)
        if need_m <= 0 or d < need_m:
            self.say(f"   {what} is {need_m:.2f} m out of reach and driving up that far isn't allowed "
                     f"(max {self.s['drive_up_max_m']:.2f} m total, stay {self.s['drive_stand_off_m']:.2f} m away); skipping it")
            return False
        self.say(f"   {what} is {need_m:.2f} m out of reach: turning to face it and driving up {d:.2f} m, then replanning")
        self.rotate(math.atan2(rel_xy[1], rel_xy[0]))
        self.translate(d)
        self._driven += d
        return True

    def reach_plan(self, st):
        """Plan, turn/drive the base, look again at the same bottle, plan again... until 'reach'."""
        self._driven = 0.0                         # drive_up budget, per bottle
        target = self.to_odom(st)
        for _ in range(self.p["max_base_moves"] + 1):
            plan = self.c.plan(st)
            if plan is None:
                raise RuntimeError("grasp_planner isn't running")
            self.say(f"   plan [{plan.next_step}]: {plan.message}")
            if (base_mode(self.s) == "rotate" and plan.next_step == "drive_base"
                    and abs(plan.base_translate) > 0.01):    # too far: drive up; too close (floor): back up
                yaw_old = self.pose()[2]
                if not self.drive_up((st.position.x, st.position.y), plan.base_translate, "the bottle"):
                    return None, st, plan.message
                st = self._again(target, st, yaw_old)
                target = self.to_odom(st)
                continue
            if not plan.success:
                return None, st, plan.message
            if plan.next_step == "reach":
                return plan, st, ""
            mode = base_mode(self.s)
            if mode == "none" or (mode == "rotate" and plan.next_step != "rotate_base"):
                return None, st, (f"needs a base move ({plan.next_step}) and base moves are "
                                  f"{'off' if mode == 'none' else 'turn-only'}: put the bottle within the arm's reach")
            yaw_old = self.pose()[2]
            if plan.next_step == "rotate_base":
                self.rotate(plan.base_rotate)
            else:
                self.translate(plan.base_translate)
            st = self._again(target, st, yaw_old)
            target = self.to_odom(st)
        return None, st, "too many base moves"

    def _again(self, target, st_old, yaw_old):
        """Look again after a base move. Not seen (too close, the arm in the way...)? Keep going from where it WAS:
        the base only moved a known amount, so it's still there. Never 'lost' just because the robot moved."""
        st = self.reacquire(target, face=False)
        if st is not None:
            return st
        self.say("   can't see it from here; using where I last saw it")
        return self.remembered_state(target, st_old, yaw_old)

    def pick(self, item):
        """Same as grasp_server's PickBottle (grasp_skill.pick), in this process."""
        from .grasp_skill import pick
        r = pick(self, self.tm, item, read_label=self.p.get("read_label", True))
        out = {k: r[k] for k in ("status", "why", "orientation") if r[k]}
        if r["xyz"] is not None and r["status"] == "picked":
            out["xyz"] = r["xyz"]
        if r["label"]:
            out["label"] = r["label"]
        return out

    # ---------- the bin ----------
    def find_bin_here(self, bin_odom, scan=False):
        """Look at the remembered bin; return (xyz_base, rim_z, odom) from a fresh view, or Nones if not seen.
        scan=True: not where it should be (odometry drifts after driving and turning, Dec 11) -> pan the head
        around until it's in the picture."""
        pose = self.pose()
        rel = to_robot(pose, bin_odom[:2])
        self.look_at_base((rel[0], rel[1], 0.2))
        det, depth, info = self.frame(masks=True)          # SAM 3: the bin's own pixels, before a drop
        seen = [x for x in self.locate(det, depth, info, kinds=("bin",))
                if math.hypot(x[1][0] - rel[0], x[1][1] - rel[1]) < 0.5]
        if seen:
            kind, xyz, odom, extra = max(seen, key=lambda x: x[3]["confidence"])
            return xyz, extra["rim_z"], odom
        if not scan:
            return None, None, None
        self.say("   the bin isn't where I expected it: scanning with the head to find it")
        r = min(max(math.hypot(rel[0], rel[1]), 0.8), 2.5)
        a0 = math.atan2(rel[1], rel[0])
        for dd in self.s["bin_scan_deg"]:
            a = a0 + math.radians(dd)
            try:
                self.look_at_base((r * math.cos(a), r * math.sin(a), 0.2))
            except Exception as e:
                if "cancel" in str(e).lower():
                    raise
                continue                                    # past the head's pan limit
            det, depth, info = self.frame(masks=False)
            seen = self.locate(det, depth, info, kinds=("bin",))
            if seen:
                kind, xyz, odom, extra = max(seen, key=lambda x: x[3]["confidence"])
                self.say(f"   found the bin ({math.hypot(xyz[0], xyz[1]):.2f} m away); using where I see it now")
                return xyz, extra["rim_z"], odom
        return None, None, None

    def drop(self, bin_item):
        self._driven = 0.0                         # drive_up budget, per drop
        bump, hits = 0.0, 0
        rim = bin_item.get("rim_z")
        bin_odom = bin_item["xyz"]
        seen_at = None                             # self._driven when the bin was last SEEN in this drop
        for _ in range(self.p["max_base_moves"] + 10):            # + room for inching up in small steps
            # Dec 11: it must SEE the bin before it moves toward it or drops (it drove 2 m to a bottle, the remembered
            # bin spot drifted, and it reached out over the floor). Memory only for a few cm of inching up close.
            may_remember = seen_at is not None and self._driven - seen_at <= self.s["bin_memory_drive_m"]
            xyz, rim_now, odom = self.find_bin_here(bin_odom, scan=not may_remember)
            if xyz is None:
                if not may_remember or rim is None:
                    self.say("   can't see the bin: not moving toward it and not dropping (still holding the bottle)")
                    return False
                rel = to_robot(self.pose(), bin_odom[:2])
                self.say(f"   the bin is out of view up close; using where I saw it "
                         f"{(self._driven - seen_at) * 100:.0f} cm of driving ago")
                xyz = (rel[0], rel[1], rim)
            else:
                rim, bin_odom = rim_now, odom
                seen_at = self._driven
            wrist = self.c.position("link_wrist_yaw")
            grasp_c = self.c.position("link_grasp_center")
            g0 = grasp_center_at_yaw0(wrist, grasp_c)
            mode = base_mode(self.s)
            # grasp_depth 0: the bottle goes over the bin's center, not 7 cm past it
            plan = plan_drop(xyz, rim, self.c.joints["wrist_extension"], self.c.joints["joint_lift"], g0,
                             dict(PLANNER_SETTINGS, base_moves=mode, grasp_depth=0.0), self.s["drop_clearance_m"])
            self.say(f"   drop plan [{plan['next_step']}]: {plan['message']}")
            if (not plan["success"] and mode == "rotate" and plan["next_step"] == "drive_base"
                    and plan["base_translate"] > 0):
                # Dec 11: drive up but stop short, where the bin is still in view; then INCH closer in small steps
                # (if it drops out of view up close, the last place it was seen is used).
                need = plan["base_translate"]
                if need > self.s["bin_inch_from_m"]:
                    step, what = need - self.s["bin_stop_short_m"], "the bin (stopping short, to keep it in view)"
                else:
                    step, what = min(need, self.s["bin_inch_m"]), "the bin (inching closer)"
                if not self.drive_up(xyz[:2], step, what):
                    return False
                continue                                         # look at the bin again and replan
            if not plan["success"]:
                return False
            if plan["next_step"] == "rotate_base":
                if mode == "none":
                    self.say("   the bin needs a base turn and base moves are off; not dropping")
                    return False
                self.rotate(plan["base_rotate"])
                continue
            if plan["next_step"] == "drive_base":
                if mode != "all":
                    self.say("   the bin is out of the arm's reach and base driving is off; not dropping")
                    return False
                self.translate(plan["base_translate"])
                self._driven += abs(plan["base_translate"])
                continue
            m = self.tm.move
            try:
                m("retract the arm", wrist_extension=0.0)
                m("lift over the bin rim", joint_lift=min(plan["lift_clear"] + bump, 1.05))
                m("point the wrist out", joint_wrist_yaw=0.0)
                if plan["base_translate"] and mode == "all":
                    m(f"line up with the bin ({plan['base_translate']:+.3f} m)",
                      translate_mobile_base=plan["base_translate"])
                m("reach over the bin", wrist_extension=plan["arm_grasp"])
                m("lower toward the rim", joint_lift=min(plan["lift"] + bump, 1.05))
            except Exception as e:
                if "cancel" in str(e).lower() or hits >= 2:
                    raise
                # hit the bin or the table: keep holding the bottle, back off, come in higher (Dec 9)
                hits += 1
                bump += 0.04
                self.say(f"   the arm hit something on the way to the bin ({e}); backing off and trying "
                         f"{bump * 100:.0f} cm higher")
                lift_now = self.c.joints.get("joint_lift", plan["lift"])
                for label, j in (("lift up off it", {"joint_lift": min(lift_now + 0.05, 1.05)}),
                                 ("pull the arm back in", {"wrist_extension": 0.0}),
                                 ("lift up", {"joint_lift": min(plan["lift_clear"] + bump, 1.05)})):
                    try:
                        m(label, **j)
                    except Exception as e2:
                        if "cancel" in str(e2).lower():
                            raise
                continue
            m("let go", gripper_aperture=self.p["gripper_open"])
            time.sleep(self.s["drop_wait_s"])
            m("lift clear", joint_lift=plan["lift_clear"])
            m("retract", wrist_extension=0.0)
            self.tm.stow_for_base()
            return True
        return False

    def count_in_bin(self, bin_item):
        """Bottles whose box center is inside the bin's box, best of 5 frames (bottles hide each other, so the
        robot's own drop count is the main number and this is the double-check)."""
        rel = to_robot(self.pose(), bin_item["xyz"][:2])
        self.look_at_base((rel[0], rel[1], bin_item.get("rim_z", 0.2)))
        r = self.s.get("bin_inside_m", 0.12)
        best = None
        for _ in range(5):
            det, depth, info = self.frame(settle=False, masks=(_ == 0))   # SAM 3 on the first of the 5 looks
            if det is None:
                continue
            bins = [d for d in det.detections if d.name == self.s["bin_class"]]
            n_box = None
            if bins:
                b = max(bins, key=lambda d: d.confidence)
                n_box = sum(1 for d in det.detections if d.name == self.s["bottle_class"] and d.confidence >= 0.25
                            and b.x_min <= (d.x_min + d.x_max) / 2 <= b.x_max
                            and b.y_min <= (d.y_min + d.y_max) / 2 <= b.y_max)
            # Up close the bin can fill the picture and its box gets missed or cut off (Dec 9: "0 in the bin" with
            # one in it). So also count bottles whose 3D spot is inside the bin's footprint.
            n_pos = sum(1 for _k, xyz, _o, e in self.locate(det, depth, info, kinds=("bottle",))
                        if e.get("in_bin") or math.hypot(xyz[0] - rel[0], xyz[1] - rel[1]) <= r)
            n = max(n_box or 0, n_pos)
            if n_box is None and not n_pos:
                continue                                  # neither the bin nor a bottle in it: no answer
            best = n if best is None else max(best, n)
        return best

    def save_map(self, memory, path, title=""):
        from .map_drawing import draw_map
        try:
            pose = self.pose()
        except Exception:
            pose = None
        return cv2.imwrite(path, draw_map(memory, pose, self.path, title=title))


def dedupe_bottles(found, within_m=0.05):
    """The detector sometimes draws two boxes on ONE bottle (Dec 9: one bottle counted twice -> an "extra" bottle).
    Bottles in the same picture closer than within_m are one bottle: keep the most confident box."""
    keep = []
    for f in sorted(found, key=lambda f: -float(f[3].get("confidence", 0.0))):
        if f[0] == "bottle" and any(k[0] == "bottle" and math.hypot(k[1][0] - f[1][0], k[1][1] - f[1][1]) < within_m
                                    for k in keep):
            continue
        keep.append(f)
    return keep


def bottle_in_bin_box(bottle_box, bin_box, bottle_dist, wall_dist, inside_frac=0.7, wall_slack=0.02):
    """A bottle is IN the bin when most of its box is inside the bin's box (the bin is clear, so bottles show
    through it) AND it's behind the bin's front wall. A bottle standing in front of or beside the bin isn't."""
    bx0, by0, bx1, by1 = bottle_box
    x0, y0, x1, y1 = bin_box
    area = max(1e-6, (bx1 - bx0) * (by1 - by0))
    ix = max(0.0, min(bx1, x1) - max(bx0, x0))
    iy = max(0.0, min(by1, y1) - max(by0, y0))
    return (ix * iy) / area >= inside_frac and bottle_dist >= wall_dist - wall_slack


def base_mode(s):
    """"all" | "rotate" | "none" from the base_moves setting (true/false also accepted)."""
    v = str(s.get("base_moves", "all")).strip().lower()
    if v in ("true", "1", "yes", "all"):
        return "all"
    if v in ("rotate", "turn", "turn_only", "turn-only"):
        return "rotate"
    return "none"


def make_state(xyz_base, extra):
    """BottleState (base_link) for the grasp planner, from a located bottle."""
    from pill_bottle_interfaces.msg import BottleState
    st = BottleState()
    st.header.frame_id = "base_link"
    st.position.x, st.position.y, st.position.z = (float(v) for v in xyz_base)
    st.orientation = extra.get("orientation", "upright")
    st.axis_tilt_deg = float(extra.get("tilt_deg", 0.0))
    st.axis_yaw = float(extra.get("axis_yaw", 0.0))
    st.surface_z = float(extra.get("surface_z", 0.0))
    st.confidence = float(extra.get("confidence", 0.0))
    st.num_points = int(extra.get("num_points", 0))
    return st

