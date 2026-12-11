# geometry.py: the math the nodes share. No ROS imports, so it can be unit tested anywhere.
import math

import numpy as np


# ---------- image rotation (the head camera is mounted sideways) ----------

def rotate_image(img, rotate):
    """Rotate a raw camera frame so it looks upright, like the YOLO training images."""
    import cv2
    if rotate == "cw":
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if rotate == "ccw":
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if rotate == "180":
        return cv2.rotate(img, cv2.ROTATE_180)
    return img


def rotated_to_raw(u, v, raw_w, raw_h, rotate):
    """Map a pixel in the rotated (upright) image back to the raw camera image."""
    if rotate == "cw":        # raw (u, v) -> rotated (raw_h - 1 - v, u)
        return v, raw_h - 1 - u
    if rotate == "ccw":       # raw (u, v) -> rotated (v, raw_w - 1 - u)
        return raw_w - 1 - v, u
    if rotate == "180":
        return raw_w - 1 - u, raw_h - 1 - v
    return u, v


def box_rotated_to_raw(box, raw_w, raw_h, rotate):
    x1, y1, x2, y2 = box
    a = rotated_to_raw(x1, y1, raw_w, raw_h, rotate)
    b = rotated_to_raw(x2, y2, raw_w, raw_h, rotate)
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))


# ---------- depth -> 3D ----------

def mask_points(depth_m, mask, K, band=0.06, step=2):
    """Like box_points, but only the pixels in a SAM 3 mask (bool HxW): no table/wall/other objects in it."""
    h, w = depth_m.shape
    if mask is None or mask.shape != (h, w):
        return np.zeros((0, 3))
    vs, us = np.nonzero(mask[::step, ::step])
    vs, us = vs * step, us * step
    z = depth_m[vs, us]
    ok = np.isfinite(z) & (z > 0.1) & (z < 6.0)
    if ok.sum() < 10:
        return np.zeros((0, 3))
    med = np.median(z[ok])
    ok &= np.abs(z - med) < band
    us, vs, z = us[ok].astype(float), vs[ok].astype(float), z[ok]
    fx, fy, cx, cy = K[0], K[4], K[2], K[5]
    return np.column_stack([(us - cx) * z / fx, (vs - cy) * z / fy, z])


def box_points(depth_m, box, K, band=0.06, step=2):
    """3D points (camera optical frame) for the depth pixels inside a box that belong to the bottle.

    Keeps pixels within `band` meters of the box's median depth, which drops the table/wall behind it.
    """
    h, w = depth_m.shape
    x1, y1, x2, y2 = [int(round(c)) for c in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return np.zeros((0, 3))
    vs, us = np.mgrid[y1:y2 + 1:step, x1:x2 + 1:step]
    z = depth_m[vs, us]
    ok = np.isfinite(z) & (z > 0.1) & (z < 6.0)
    if ok.sum() < 10:
        return np.zeros((0, 3))
    med = np.median(z[ok])
    ok &= np.abs(z - med) < band
    us, vs, z = us[ok].astype(float), vs[ok].astype(float), z[ok]
    fx, fy, cx, cy = K[0], K[4], K[2], K[5]
    return np.column_stack([(us - cx) * z / fx, (vs - cy) * z / fy, z])


def transform_points(T, pts):
    """Apply a 4x4 transform to Nx3 points."""
    return pts @ T[:3, :3].T + T[:3, 3]


def quat_to_matrix(tx, ty, tz, qx, qy, qz, qw):
    x, y, z, w = qx, qy, qz, qw
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [tx, ty, tz]
    return T


# ---------- orientation from the point cloud ----------

def surface_strip_points(depth_m, box, K, near_m, band=0.20, step=2):
    """Camera-frame points in a thin strip just BELOW a box in the picture: the table (or floor) the object stands on.
    near_m: the object's median depth; only pixels within `band` of it count (not the far floor past a table edge)."""
    h, w = depth_m.shape
    x1, y1, x2, y2 = [int(round(c)) for c in box]
    tall = max(4, y2 - y1)
    top, bot = min(h - 1, y2 + 2), min(h - 1, y2 + 2 + max(6, int(0.35 * tall)))
    x1, x2 = max(0, x1), min(w - 1, x2)
    if bot <= top or x2 <= x1:
        return np.zeros((0, 3))
    vs, us = np.mgrid[top:bot + 1:step, x1:x2 + 1:step]
    z = depth_m[vs, us]
    ok = np.isfinite(z) & (z > 0.1) & (np.abs(z - near_m) < band)
    us, vs, z = us[ok].astype(float), vs[ok].astype(float), z[ok]
    fx, fy, cx, cy = K[0], K[4], K[2], K[5]
    return np.column_stack([(us - cx) * z / fx, (vs - cy) * z / fy, z])


def classify_bottle(pts_base, radius=0.02, upright_max_deg=30.0, lying_min_deg=60.0, length=0.08, surface_z=None,
                    upright_top_min=0.057, lying_top_max=0.050):
    """Classify a bottle from its visible points in base_link (z up).

    Returns dict: center (x, y, z), orientation, tilt_deg, axis_yaw, surface_z.
    First the plain HEIGHT of the points: an upright bottle stands about its length tall, a lying one only about its
    diameter. Only when that's in between does the shape (principal axis) decide. On a short bottle the depth noise
    can swamp the shape, which is how an upright bottle got called knocked over (Dec 9).
    """
    c = pts_base.mean(axis=0)
    cov = np.cov((pts_base - c).T)
    evals, evecs = np.linalg.eigh(cov)          # ascending
    axis = evecs[:, 2]
    tilt = math.degrees(math.acos(min(1.0, abs(axis[2]))))
    height = float(np.percentile(pts_base[:, 2], 92) - np.percentile(pts_base[:, 2], 8))
    ray = np.array([c[0], c[1]]) / max(1e-6, math.hypot(c[0], c[1]))      # roughly the camera's line of sight
    across = (pts_base[:, :2] - c[:2]) @ np.array([-ray[1], ray[0]])       # sideways in the picture (little depth noise)
    width = float(np.percentile(across, 95) - np.percentile(across, 5))
    leaning = upright_max_deg <= tilt <= lying_min_deg                    # the shape clearly says "leaning": keep it
    # Best cue when the table under it is known (surface_z, from the pixels just below its box): how high the TOP of
    # the bottle is above the table. Upright ~8 cm, knocked over ~4 cm. This works even when the amber plastic gives
    # depth only on the white cap and the label (Dec 9: upright bottles were called knocked over that way).
    top = None
    if surface_z is not None:
        top = float(np.percentile(pts_base[:, 2], 95)) - float(surface_z)
        if not (0.0 < top < 2.0 * length):
            top = None                    # the strip hit something else (the floor past the table edge): ignore it
    if top is not None and top >= upright_top_min:          # top 5.7 cm+ over the table: standing up (~8 cm)
        return {"center": c, "orientation": "upright", "tilt_deg": min(tilt, upright_max_deg - 1.0),
                "axis_yaw": math.atan2(axis[1], axis[0]), "surface_z": float(surface_z), "top": top, "cue": "top"}
    if top is not None and top <= lying_top_max:            # top 5 cm or less: knocked over (~4 cm)
        return {"center": c, "orientation": "lying", "tilt_deg": max(tilt, lying_min_deg + 1.0),
                "axis_yaw": math.atan2(axis[1], axis[0]), "surface_z": float(surface_z), "top": top, "cue": "top"}
    # Upright stands ~length tall (8 cm); knocked over only ~its diameter (4 cm), whichever way it points. Dec 9: a
    # 4.8 cm cut-off called knocked-over bottles upright (noise); now 6.5 cm, and anything under 5.5 cm is lying.
    if height >= 0.8 * length and width <= 0.6 * length and not leaning:   # tall and narrow: standing up
        orientation = "upright"
        tilt = min(tilt, upright_max_deg - 1.0)
    elif height <= 2.0 * radius * 1.4 and not leaning:                      # low: knocked over, whatever the shape says
        orientation = "lying"
        tilt = max(tilt, lying_min_deg + 1.0)
    elif height <= 2.0 * radius * 0.9 and tilt > upright_max_deg:
        orientation = "lying"
    elif tilt < upright_max_deg:
        orientation = "upright"
    elif tilt > lying_min_deg:
        orientation = "lying"
    else:
        orientation = "tilted"
    axis_yaw = math.atan2(axis[1], axis[0])
    if orientation == "lying":
        surface_z = float(c[2] - radius)       # the camera sees the top of a lying bottle
    else:
        surface_z = float(np.percentile(pts_base[:, 2], 5))
    return {"center": c, "orientation": orientation, "tilt_deg": tilt,
            "axis_yaw": axis_yaw, "surface_z": surface_z, "top": top, "cue": "shape", "height": height, "width": width}


# ---------- grasp planning ----------

# Defaults for the grasp_planner node's parameters.
PLANNER_SETTINGS = {
    # arm and lift limits used for planning (m)
    "arm_max": 0.50, "arm_min_grasp": 0.05, "arm_mid": 0.25,
    "lift_min": 0.05, "lift_max": 1.05,
    # your bottle (measure it)
    "bottle_length": 0.08, "bottle_radius": 0.02,
    # grasp geometry (same meaning as in full_run.py)
    "safe_clearance": 0.12, "pregrasp_gap": 0.10, "min_table_clearance": 0.04,
    # min_table_clearance: claw center at least this far above the table (Dec 9: 0.035 scraped it; the bottle is
    # only 8 cm tall, so more than 0.04 would grab above its middle)
    "lying_min_clear": 0.02, "grasp_frac_upright": 0.50, "lying_align_deg": 35.0,
    # The yellow gripper-camera mount hangs below the claw. With the wrist level, its bottom is this far below the
    # grasp center (m); the claw never goes lower than that + table_gap over the surface (Dec 9: it hit the table).
    # Measure it: claw level, ruler from the middle of the fingers down to the bottom of the yellow mount.
    # Change live:  ros2 param set /grasp_planner claw_below_center 0.06
    "claw_below_center": 0.05, "table_gap": 0.015,
    # How far past the end caps (link_grasp_center) to push, so the bottle sits in the MIDDLE of the fingers
    # instead of being pinched by the caps. Measure on your claw: end caps -> middle of the finger pads.
    # Dec 9: 0.05 stopped short of the bottle; 0.07. Change live: ros2 param set /grasp_planner grasp_depth 0.09
    "grasp_depth": 0.07,
    # base moves
    "front_band": 0.15, "drive_tol": 0.02, "max_drive": 0.5,
    # lying bottles that need lining up: drive to the spot beside them instead of turning in place (T19)
    "lying_spot_tol": 0.08, "face_tol_deg": 5.0,
    # Two grabs only. NORMAL: upright bottle, wrist straight, side grab low on the bottle. DROP THE CLAW: the wrist
    # tilts down onto the bottle, for a knocked-over (or tilted) bottle, and for an upright one too low for the
    # normal grab (on the floor). Same numbers as the T1/T3 floor grab (bottle_tracking ArmConfig).
    "normal_pitch": -0.20,         # normal grab (upright, table): claw tilted down slightly (~11 deg), open, sliding
                                   # in to the middle of the claw (Dec 10). 0 = level.
    "drop_pitch": -0.9,            # wrist pitch for the drop-claw grab (rad, negative = down, about -52 deg)
    "wrist_pitch_length": 0.16,    # wrist pitch joint to the grasp center (m), measured by calibrate_arm
    "drop_min_z": 0.06,            # keep the grasp center at least this high off the surface (m)
    # Which base moves the planner may ask for: "all" (turn and drive), "rotate" (turn in place only: the Friday
    # demo) or "none". With "rotate", a bottle the arm can't reach after turning is reported as "would move up
    # X m" / "would back up X m" instead of a drive (plan_turn_only).
    "base_moves": "all",
    "turn_line_tol": 0.03,         # turn-only: bottle within this of the arm line (along the base) = lined up (m)
    # FLOOR bottles (Dec 10): grab by the CAP, claw pointing straight down, coming down from above.
    "floor_z": 0.10,               # a bottle whose surface is below this (m) is on the floor
    "cap_pitch": -1.57,            # wrist pitch for the cap grab (rad): claw straight down
    "cap_grip_down": 0.025,        # fingertips go this far below the bottle's top, so the pads close on the cap (m)
    "cap_min_z": 0.015,            # fingertips never closer than this to the floor (m)
}

GRAB_NAMES = {"normal": "normal grab (wrist straight, side grab low on the bottle)",
              "drop_claw": "drop the claw (wrist tilted down onto the bottle)",
              "cap": "cap grab (floor: claw straight down onto the cap)"}


GRAB_LEAD = {"normal": "Normal grab (middle of the claw, from above): ",
             "drop_claw": "Drop the claw (raise it over the bottle, wrist tilted down): ",
             "cap": "Cap grab (floor: claw straight down onto the cap): "}


def held_height(p):
    """How far above the surface the claw's center closes on an upright bottle (normal grab): the middle of the
    bottle, but never so low that the yellow camera mount under the claw touches the table."""
    return max(p["grasp_frac_upright"] * p["bottle_length"], p["min_table_clearance"],
               p.get("claw_below_center", 0.0) + p.get("table_gap", 0.0))


def choose_grab(orientation, surface_z, lift, g0, p):
    """-> (grab, wrist_pitch, grasp center height gz, lift for the grasp, extra arm reach).

    Upright: the normal grab, unless the lift can't get that low (a bottle on the floor) -> drop the claw.
    Anything else (lying / knocked over, tilted): drop the claw; if that needs more lift than the robot has (a
    knocked-over bottle up high), the normal straight-wrist grab across it. Tilting the wrist lowers the grasp center by
    L*sin(-pitch) and pulls it back toward the wrist by L*(1-cos(pitch)), so the lift goes up and the arm reaches
    further by those amounts."""
    if surface_z < p.get("floor_z", 0.10):
        # On the floor: claw straight down from above. Upright: by the cap. Knocked over: across it (the claw
        # can't tell which end the cap is on).
        pitch, L = p.get("cap_pitch", -1.57), p["wrist_pitch_length"]
        top = surface_z + (p["bottle_length"] if orientation == "upright" else 2 * p["bottle_radius"])
        gz = max(top - p.get("cap_grip_down", 0.025), surface_z + p.get("cap_min_z", 0.015))
        lift_grasp = lift + (gz - g0[2]) + L * math.sin(-pitch)
        return "cap", pitch, gz, lift_grasp, L * (1 - math.cos(pitch))
    if orientation == "upright":
        gz = surface_z + held_height(p)
        np_, L = p.get("normal_pitch", 0.0), p["wrist_pitch_length"]
        lift_grasp = lift + (gz - g0[2]) + L * math.sin(-np_)
        if lift_grasp > p["lift_max"]:            # up high: the tilt needs more lift than it has -> claw level
            np_, lift_grasp = 0.0, lift + (gz - g0[2])
        if lift_grasp >= p["lift_min"]:
            return "normal", np_, gz, lift_grasp, L * (1 - math.cos(np_))
        center = surface_z + p["bottle_length"] / 2
    else:
        center = surface_z + p["bottle_radius"]
    pitch, L = p["drop_pitch"], p["wrist_pitch_length"]
    gz = max(center, surface_z + p["drop_min_z"])
    lift_grasp = lift + (gz - g0[2]) + L * math.sin(-pitch)
    if orientation != "upright" and lift_grasp > p["lift_max"]:
        gz = surface_z + max(p["bottle_radius"], p["lying_min_clear"], p["claw_below_center"] + p["table_gap"])
        return "normal", 0.0, gz, lift + (gz - g0[2]), 0.0
    return "drop_claw", pitch, gz, lift_grasp, L * (1 - math.cos(pitch))


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def grasp_center_at_yaw0(wrist, grasp):
    """Where the grasp center would be with the wrist straight out (yaw 0, pointing along -y).

    wrist, grasp: (x, y, z) of link_wrist_yaw and link_grasp_center in base_link right now.
    The grasp center swings around the vertical wrist axis, so only its horizontal reach matters.
    """
    reach = math.hypot(grasp[0] - wrist[0], grasp[1] - wrist[1])
    return (wrist[0], wrist[1] - reach, grasp[2])


def _axis_off_arm(axis_yaw):
    """Angle between a lying bottle's axis and the arm line (base y), 0 to pi/2 (an axis has no front/back)."""
    off = abs(wrap(axis_yaw - math.pi / 2)) % math.pi
    return min(off, math.pi - off)


def _real_surface(bz, orientation, surface_z, p):
    """Safety: a bottle whose center is up at table height is never treated as a floor bottle, even if its surface
    height came out wrong (a floor-style cap grab at table height would drive the claw into the table)."""
    if surface_z < p.get("floor_z", 0.10) and bz > 0.30:
        return bz - (p["bottle_length"] / 2 if orientation == "upright" else p["bottle_radius"])
    return surface_z


def plan_grasp(bottle, orientation, surface_z, axis_yaw, ext, lift, g0, p):
    """Decide the next move toward the bottle.

    bottle: (x, y, z) in base_link. ext/lift: current wrist_extension and joint_lift (m).
    g0: grasp center at yaw 0 (grasp_center_at_yaw0). p: dict of settings (see grasp_planner node).
    Returns a dict matching PlanGrasp.Response fields.
    """
    if str(p.get("base_moves", "all")).lower() in ("rotate", "none", "false"):
        return plan_turn_only(bottle, orientation, surface_z, axis_yaw, ext, lift, g0, p)
    bx, by, bz = bottle
    if orientation != "upright":
        orientation = "lying"                  # two grabs only: tilted bottles are handled like knocked-over ones
    surface_z = _real_surface(bz, orientation, surface_z, p)
    grab, pitch, gz, lift_grasp, extra = choose_grab(orientation, surface_z, lift, g0, p)
    out = dict(success=True, next_step="reach", base_rotate=0.0, base_translate=0.0, lift_clear=0.0,
               lift=0.0, arm_pregrasp=0.0, arm_grasp=0.0, wrist_yaw=0.0, wrist_pitch=0.0, grab=grab,
               grasp_depth=0.0, message="")
    side_dist = abs(g0[1]) + p["arm_mid"]      # how far to the side a bottle should be for a mid-length reach

    # 0) Lying bottle not ready to grab (not lined up with the arm, or not on the arm's side within reach): the
    #    claw must close across it, so the bottle's axis has to run along the arm. Turning in place to line it up swings the bottle off the arm line (the arm is to the side
    #    of the base), so instead go to the spot beside the bottle where both are true: turn toward that spot,
    #    drive there, then turn so the arm faces the bottle.
    depth = 0.0 if grab == "cap" else p["grasp_depth"]
    arm_now = ext + (g0[1] - by) + depth + extra
    lying_ready = (_axis_off_arm(axis_yaw) <= math.radians(p["lying_align_deg"]) and by < -p["front_band"]
                   and p["arm_min_grasp"] <= arm_now - depth and arm_now <= p["arm_max"])
    if orientation == "lying" and not lying_ready:
        best = None
        for a in (axis_yaw, axis_yaw + math.pi):           # the arm can point along the bottle either way
            ux, uy = math.cos(a), math.sin(a)
            spot = (bx - ux * side_dist, by - uy * side_dist)
            heading = wrap(a + math.pi / 2)                # base +x when the arm (-y) points along u
            cost = math.hypot(*spot)                       # distance only: the same choice after every turn
            if best is None or cost < best[0]:
                best = (cost, spot, heading)
        _, spot, heading = best
        dist = math.hypot(*spot)
        if dist > p.get("lying_spot_tol", 0.08):
            face = math.atan2(spot[1], spot[0])
            if abs(face) > math.radians(p.get("face_tol_deg", 5.0)):
                out.update(next_step="rotate_base", base_rotate=face,
                           message=(f"Lying bottle isn't lined up with the arm; turning {math.degrees(face):+.0f} deg "
                                    f"toward the spot beside it ({dist:.2f} m away)."))
                return out
            d = min(dist, p["max_drive"])
            out.update(next_step="drive_base", base_translate=d,
                       message=f"Driving {d:+.2f} m to the spot beside the lying bottle.")
            return out
        out.update(next_step="rotate_base", base_rotate=heading,
                   message=f"Beside the lying bottle; turning {math.degrees(heading):+.0f} deg so it runs along the arm.")
        return out

    # 1) In front of the robot: drive until it's at the right distance, then turn so the arm faces it.
    if bx > 0 and abs(by) < p["front_band"]:
        d = bx - side_dist
        if abs(d) > p["drive_tol"]:
            d = max(-p["max_drive"], min(p["max_drive"], d))
            out.update(next_step="drive_base", base_translate=d,
                       message=f"Bottle is {bx:.2f} m ahead; driving {d:+.2f} m.")
            return out
        out.update(next_step="rotate_base", base_rotate=wrap(math.atan2(by, bx) + math.pi / 2),
                   message="Bottle is ahead at the right distance; turning so the arm faces it.")
        return out

    # 2) Not on the arm's side (-y): turn so it is.
    if by > -p["front_band"]:
        out.update(next_step="rotate_base", base_rotate=wrap(math.atan2(by, bx) + math.pi / 2),
                   message="Bottle isn't on the arm's side; turning toward it.")
        return out

    # 3) On the arm's side: how far must the arm reach? (a tilted wrist needs `extra` more)
    arm_tips = ext + (g0[1] - by) + extra      # end caps at the bottle's center
    arm_grasp = arm_tips + depth               # bottle in the middle of the fingers
    if arm_grasp > p["arm_max"] or arm_tips < p["arm_min_grasp"]:
        out.update(next_step="rotate_base", base_rotate=wrap(math.atan2(by, bx)),
                   message=(f"Arm would need {arm_grasp:.2f} m (range {p['arm_min_grasp']:.2f}-{p['arm_max']:.2f}); "
                            "turning to face the bottle so the base can drive."))
        return out

    # 4) (lying bottles are lined up in step 0)

    # 5) Grasp height (choose_grab above: normal or drop the claw).
    lift_clear = lift_grasp + p["safe_clearance"]
    if not (p["lift_min"] <= lift_grasp <= p["lift_max"]):
        out.update(success=False, message=f"Grasp needs lift {lift_grasp:.2f} m, outside {p['lift_min']}-{p['lift_max']} m.")
        return out
    lift_clear = min(lift_clear, p["lift_max"])

    dx = bx - g0[0]
    if abs(dx) > p["max_drive"]:
        dx = max(-p["max_drive"], min(p["max_drive"], dx))
        out.update(next_step="drive_base", base_translate=dx,
                   message=f"Bottle is {bx - g0[0]:+.2f} m along the base; driving {dx:+.2f} m first.")
        return out

    out.update(base_translate=dx if abs(dx) > p["drive_tol"] else 0.0,
               lift_clear=lift_clear, lift=lift_grasp,
               arm_pregrasp=max(0.0, arm_tips - p["pregrasp_gap"]), arm_grasp=arm_grasp,
               grasp_depth=depth,
               wrist_yaw=0.0, wrist_pitch=pitch,
               message=(GRAB_LEAD[grab] + f"lift {lift_grasp:.3f} m, arm {arm_grasp:.3f} m "
                        f"({depth * 100:.0f} cm past the end caps), base {dx:+.3f} m."))
    return out


def plan_turn_only(bottle, orientation, surface_z, axis_yaw, ext, lift, g0, p):
    """Like plan_grasp, but the base may only TURN IN PLACE (p["base_moves"] == "rotate"), or not move at all
    ("none"). The arm reaches out along -y from x = g0[0]; turning swings the bottle around the base center, so the
    turn puts it at (g0[0], -sqrt(r^2 - g0[0]^2)). If the arm can't reach it there, the plan fails and says how far
    the base WOULD have to move up (or back up), so T1a can report it and the demo skips that bottle."""
    bx, by, bz = bottle
    orient = "upright" if orientation == "upright" else "lying"
    surface_z = _real_surface(bz, orient, surface_z, p)
    grab, pitch, gz, lift_grasp, extra = choose_grab(orient, surface_z, lift, g0, p)
    out = dict(success=True, next_step="reach", base_rotate=0.0, base_translate=0.0, lift_clear=0.0,
               lift=0.0, arm_pregrasp=0.0, arm_grasp=0.0, wrist_yaw=0.0, wrist_pitch=0.0, grab=grab,
               grasp_depth=0.0, message="")
    can_turn = str(p.get("base_moves", "rotate")).lower() == "rotate"
    ax = g0[0]
    r = math.hypot(bx, by)
    if r <= abs(ax) + 0.02:
        back = abs(ax) + p["arm_min_grasp"] + abs(g0[1]) - r
        out.update(success=False, next_step="drive_base", base_translate=-back,
                   message=f"Too close (it's under/next to the base): would back up about {back:.2f} m to grab it.")
        return out
    y_line = -math.sqrt(r * r - ax * ax)             # where the turn puts it: on the arm line, arm side
    turn = wrap(math.atan2(by, bx) - math.atan2(y_line, ax))

    depth = 0.0 if grab == "cap" else p["grasp_depth"]   # cap grab comes straight down: no push past the caps
    arm_tips = ext + (g0[1] - y_line) + extra        # end caps at the bottle's center, after the turn
    arm_grasp = arm_tips + depth                     # bottle in the middle of the fingers
    if arm_grasp > p["arm_max"]:
        d = arm_grasp - p["arm_max"]
        out.update(success=False, next_step="drive_base", base_translate=d,
                   message=(f"Out of reach: the arm would need {arm_grasp:.2f} m (max {p['arm_max']:.2f}). "
                            f"It would have moved up about {d:.2f} m toward it to grab it (base driving is off)."))
        return out
    if arm_tips < p["arm_min_grasp"] - 0.02:                # a centimetre or two inside the minimum is fine
        d = p["arm_min_grasp"] - arm_tips
        out.update(success=False, next_step="drive_base", base_translate=-d,
                   message=f"Too close for the arm: would back up about {d:.2f} m to grab it (base driving is off).")
        return out
    arm_tips = max(arm_tips, p["arm_min_grasp"])
    arm_grasp = arm_tips + depth
    if orient == "lying":
        off = _axis_off_arm(wrap(axis_yaw - turn))
        if off > math.radians(p["lying_align_deg"]):
            out.update(success=False, next_step="drive_base", base_translate=0.0,
                       message=(f"Knocked over with its axis {math.degrees(off):.0f} deg off the arm line (limit "
                                f"{p['lying_align_deg']:.0f}); turning can't line it up, it would drive to the spot "
                                "beside it. Turn the bottle to run along the arm."))
            return out
    if not (p["lift_min"] <= lift_grasp <= p["lift_max"]):
        out.update(success=False, message=f"Grasp needs lift {lift_grasp:.2f} m, outside {p['lift_min']}-{p['lift_max']} m.")
        return out
    if abs(bx - ax) > p.get("turn_line_tol", 0.03) or by > 0:
        if not can_turn:
            out.update(success=False, next_step="rotate_base", base_rotate=turn,
                       message=f"Needs a {math.degrees(turn):+.0f} deg turn and base moves are off.")
            return out
        out.update(next_step="rotate_base", base_rotate=turn,
                   message=f"Turning the base {math.degrees(turn):+.0f} deg so the arm faces the bottle.")
        return out
    out.update(lift_clear=min(lift_grasp + p["safe_clearance"], p["lift_max"]), lift=lift_grasp,
               arm_pregrasp=max(0.0, arm_tips - p["pregrasp_gap"]), arm_grasp=arm_grasp,
               grasp_depth=depth, wrist_yaw=0.0, wrist_pitch=pitch,
               message=(GRAB_LEAD[grab] + f"lift {lift_grasp:.3f} m, arm {arm_grasp:.3f} m "
                        f"({depth * 100:.0f} cm past the end caps)."))
    return out


def look_at(head_xyz, target_xyz):
    """Head pan/tilt (rad) that point the head camera at a target, both in base_link."""
    dx, dy, dz = (target_xyz[i] - head_xyz[i] for i in range(3))
    pan = math.atan2(dy, dx)
    tilt = math.atan2(dz, math.hypot(dx, dy))   # negative = look down
    return pan, tilt


# Hard joint limits motion_node checks before anything is sent (driver limits are wider; these keep tests safe).
MOTION_LIMITS = {
    "joint_lift": (0.0, 1.1),
    "wrist_extension": (0.0, 0.52),
    "joint_wrist_yaw": (-1.75, 4.0),
    "joint_wrist_pitch": (-1.57, 0.56),
    "joint_head_pan": (-4.0, 1.7),
    "joint_head_tilt": (-1.5, 0.5),
    "gripper_aperture": (-0.03, 0.10),
    "translate_mobile_base": (-0.5, 0.5),
    "rotate_mobile_base": (-3.15, 3.15),
}


def safe_moves(joints, limits=MOTION_LIMITS, step_m=0.45):
    """Make one move request fit motion_node's safe range instead of being refused.
    A base drive longer than step_m is split into equal steps; a turn is wrapped to +-pi; any other joint
    outside its range is clamped to the edge. -> (list of move dicts, list of notes about what was clamped)."""
    notes = []
    if "translate_mobile_base" in joints and len(joints) == 1:
        d = float(joints["translate_mobile_base"])
        n = max(1, int(math.ceil(abs(d) / step_m - 1e-9)))
        return [{"translate_mobile_base": d / n} for _ in range(n)], notes
    out = {}
    for k, v in joints.items():
        v = float(v)
        if k == "rotate_mobile_base":
            v = math.atan2(math.sin(v), math.cos(v))
        if k in limits:
            lo, hi = limits[k]
            c = min(hi, max(lo, v))
            if abs(c - v) > 1e-6:
                notes.append(f"{k} {v:.3f} is past its safe limit; using {c:.3f}")
            v = c
        out[k] = v
    return [out], notes
