from pill_bottle_nodes.geometry import held_height
# T19 offline integration test (no robot or ROS): python3 -m pytest test/test_orientation_grasp.py -v
#
# Fake depth points for upright / lying / tilted bottles at different spots and heights go through the same code
# the robot uses: geometry.classify_bottle (depth fit) -> orientation.fuse_orientation -> geometry.plan_grasp,
# with the base moves simulated until the planner says "reach". Then check_plan checks the grip fits the orientation.
import math

import numpy as np
import pytest

from pill_bottle_nodes.geometry import PLANNER_SETTINGS as P
from pill_bottle_nodes.geometry import classify_bottle
from pill_bottle_nodes.orientation import ORIENTATION_SETTINGS, fuse_orientation
from pill_bottle_nodes.orientation_grasp import grip_height, check_plan, describe, move_base, plan_sequence

LIFT, EXT = 0.6, 0.0
G0 = (0.0, -0.30, LIFT - 0.05)          # grasp center with the arm in and the wrist straight out


def bottle_points(center, axis, length=0.08, radius=0.02, n=700, seed=0, camera=(0.0, 0.0, 1.3)):
    """Points on the half of a cylinder that faces the head camera (what the depth camera sees)."""
    rng = np.random.default_rng(seed)
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    ref = np.array([0, 0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0, 0])
    a = np.cross(axis, ref)
    a /= np.linalg.norm(a)
    b = np.cross(axis, a)
    t = rng.uniform(-length / 2, length / 2, n)
    th = rng.uniform(0, 2 * math.pi, n)
    normals = np.outer(np.cos(th), a) + np.outer(np.sin(th), b)
    pts = np.asarray(center) + np.outer(t, axis) + radius * normals
    to_cam = np.asarray(camera) - pts
    return pts[(normals * to_cam).sum(axis=1) > 0]


def bottle(orientation, x, y, surface, yaw=0.0):
    """center, axis and the true surface height for a bottle sitting on a surface at height `surface`."""
    if orientation == "upright":
        return (x, y, surface + 0.04), (0, 0, 1), surface
    if orientation == "lying":
        return (x, y, surface + 0.02), (math.cos(yaw), math.sin(yaw), 0), surface
    tilt = math.radians(45)                    # leaning
    return (x, y, surface + 0.04 * math.cos(tilt) + 0.02), (math.sin(tilt) * math.cos(yaw),
                                                           math.sin(tilt) * math.sin(yaw), math.cos(tilt)), surface


def pipeline(orientation, x, y, surface, yaw=0.0, seed=0):
    center, axis, true_surface = bottle(orientation, x, y, surface, yaw)
    pts = bottle_points(center, axis, seed=seed)
    info = classify_bottle(pts, radius=P["bottle_radius"])
    seen, _, _ = fuse_orientation(info["tilt_deg"], len(pts), None, ORIENTATION_SETTINGS)
    seq = plan_sequence(tuple(info["center"]), seen, info["surface_z"], info["axis_yaw"], EXT, LIFT, G0, P)
    ok, kind, reasons = check_plan(seen, seq, info["surface_z"], LIFT, G0, P, tol=0.015)
    return seen, seq, ok, kind, reasons, info


SPOTS = [(0.05, -0.75), (0.9, -0.1), (0.3, 0.8), (-0.6, -0.4), (1.6, 0.6)]   # arm side, ahead, left, behind, far
HEIGHTS = [0.0, 0.75, 0.9]                                                   # floor, table, raised


@pytest.mark.parametrize("orientation", ["upright", "lying", "tilted"])
@pytest.mark.parametrize("surface", HEIGHTS)
@pytest.mark.parametrize("spot", SPOTS)
def test_every_orientation_gets_a_plan_that_fits(orientation, surface, spot):
    seen, seq, ok, kind, reasons, _ = pipeline(orientation, *spot, surface, yaw=0.7)
    assert seen == orientation, f"depth fit saw {seen}"
    assert seq["ok"], seq["reason"]
    assert ok, f"{kind}: {reasons}\n" + "\n".join(describe(seq, LIFT, G0))
    assert seq["base_moves"] <= 10


@pytest.mark.parametrize("yaw_deg", [0, 30, 60, 90, 135])
def test_lying_bottle_ends_up_along_the_arm(yaw_deg):
    seen, seq, ok, kind, reasons, _ = pipeline("lying", 0.05, -0.75, 0.0, yaw=math.radians(yaw_deg))
    assert seen == "lying" and ok, reasons
    off = abs(((seq["axis_yaw"] - math.pi / 2) + math.pi / 2) % math.pi - math.pi / 2)
    assert math.degrees(off) <= P["lying_align_deg"] + 0.5


def test_upright_grip_is_low_on_the_bottle():
    _, seq, ok, _, _, info = pipeline("upright", 0.05, -0.75, 0.75)
    gz = grip_height(seq["final"], LIFT, G0, P)            # the claw is tilted down slightly (Dec 10)
    assert ok and abs(gz - info["surface_z"] - held_height(P)) < 0.015   # the middle, or just high enough for the camera mount


@pytest.mark.parametrize("orientation", ["upright", "lying"])
def test_too_high_is_out_of_range_not_a_bad_grab(orientation):
    seen, seq, ok, kind, reasons, _ = pipeline(orientation, 0.05, -0.75, 1.15)
    assert not seq["ok"] and kind == "no plan"
    assert "outside" in reasons[0]


def test_wrong_orientation_is_caught():
    """If the robot thought a lying bottle was upright, the check flags the plan."""
    p = dict(P, floor_z=-1.0)
    center, axis, surface = bottle("lying", 0.05, -0.75, 0.0, yaw=math.pi / 2)
    seq = plan_sequence(center, "upright", surface, math.pi / 2, EXT, LIFT, G0, p)
    ok, _, reasons = check_plan("lying", seq, surface, LIFT, G0, p)
    assert not ok and any("expected 'drop_claw'" in r for r in reasons)


def test_move_base_matches_the_planner_convention():
    # a bottle straight ahead ends up on the arm's side (-y) after a +90 deg (left) turn
    p, yaw = move_base((1.0, 0.0, 0.1), 0.0, "rotate_base", math.pi / 2)
    assert p[0] == pytest.approx(0.0, abs=1e-9) and p[1] == pytest.approx(-1.0) and yaw == pytest.approx(-math.pi / 2)
    p, _ = move_base((1.0, -0.5, 0.1), 0.0, "drive_base", 0.3)
    assert p[0] == pytest.approx(0.7)


def test_describe_lists_every_step():
    _, seq, _, _, _, _ = pipeline("upright", 1.6, 0.6, 0.0)
    lines = describe(seq, LIFT, G0)
    assert len(lines) == len(seq["steps"]) and lines[-1].split(". ")[1].startswith("cap grab")   # floor


def test_random_spots_never_loop():
    """200 random bottles (any orientation, spot up to 2.5 m, heading, height): the plan always finishes within
    task_manager's max_base_moves (10). A 2.5 m bottle can take 7 moves, so 6 wasn't enough."""
    rng = np.random.default_rng(7)
    for i in range(200):
        orientation = ["upright", "lying", "tilted"][i % 3]
        r, a = rng.uniform(0.45, 2.5), rng.uniform(-math.pi, math.pi)
        seen, seq, ok, kind, reasons, _ = pipeline(orientation, r * math.cos(a), r * math.sin(a),
                                                   rng.choice(HEIGHTS), yaw=rng.uniform(0, math.pi), seed=i)
        assert seq["ok"], f"{orientation} at {r:.2f} m, {math.degrees(a):.0f} deg: {seq['reason']}"
        assert ok, reasons


# ---------------- two grabs only: normal (upright) and drop the claw (knocked over, or upright but too low) -------

def test_upright_on_a_table_is_a_normal_grab():
    _, seq, ok, kind, reasons, _ = pipeline("upright", 0.05, -0.75, 0.75)
    assert ok, reasons
    assert seq["final"]["grab"] == "normal" and seq["final"]["wrist_pitch"] == P["normal_pitch"]


def test_knocked_over_up_high_falls_back_to_the_normal_grab():
    """0.9 m up, the tilted claw would need more lift than the robot has: straight wrist across the bottle instead."""
    _, seq, ok, kind, reasons, _ = pipeline("lying", 0.05, -0.75, 0.9, yaw=0.7)
    assert ok, reasons
    assert seq["final"]["grab"] == "normal" and seq["final"]["wrist_pitch"] == 0.0


@pytest.mark.parametrize("orientation", ["lying", "tilted"])
@pytest.mark.parametrize("surface", [0.0, 0.75])
def test_knocked_over_or_tilted_drops_the_claw(orientation, surface):
    _, seq, ok, kind, reasons, _ = pipeline(orientation, 0.05, -0.75, surface, yaw=0.7)
    assert ok, reasons
    if surface < P["floor_z"]:              # floor: claw straight down (Dec 10)
        assert seq["final"]["grab"] == "cap" and seq["final"]["wrist_pitch"] == P["cap_pitch"]
    else:
        assert seq["final"]["grab"] == "drop_claw" and seq["final"]["wrist_pitch"] == P["drop_pitch"]


def test_upright_on_the_floor_is_grabbed_by_the_cap_from_above():
    p = dict(P)
    center, axis, surface = bottle("upright", 0.05, -0.75, 0.0)
    seq = plan_sequence(center, "upright", surface, 0.0, EXT, LIFT, G0, p)
    assert seq["ok"], seq["reason"]
    f = seq["final"]
    assert f["grab"] == "cap" and f["wrist_pitch"] == p["cap_pitch"] and f["grasp_depth"] == 0.0
    ok, kind, reasons = check_plan("upright", seq, surface, LIFT, G0, p)
    assert ok, reasons
    gz = grip_height(f, LIFT, G0, p)        # fingertips just below the bottle's top: on the cap
    assert gz == pytest.approx(surface + p["bottle_length"] - p["cap_grip_down"], abs=0.01)
    # the same bottle on a table stays a normal grab
    center, axis, surface = bottle("upright", 0.05, -0.75, 0.75)
    assert plan_sequence(center, "upright", surface, 0.0, EXT, LIFT, G0, p)["final"]["grab"] == "normal"


def test_drop_claw_reaches_further_and_lifts_higher_for_the_tilted_wrist():
    from pill_bottle_nodes.geometry import choose_grab
    grab, pitch, gz, lift_grasp, extra = choose_grab("lying", 0.75, LIFT, G0, P)    # on a table
    L = P["wrist_pitch_length"]
    assert grab == "drop_claw" and extra == pytest.approx(L * (1 - math.cos(pitch)))
    assert lift_grasp == pytest.approx(LIFT + (gz - G0[2]) + L * math.sin(-pitch))
    assert gz == pytest.approx(0.75 + P["drop_min_z"])


def test_noisy_upright_bottle_is_still_upright():
    # Dec 9: an upright bottle was called knocked over. Depth noise along the line of sight swamps the shape of
    # a short bottle; its height (tall and narrow) still says upright.
    from pill_bottle_nodes.geometry import classify_bottle
    rng = np.random.default_rng(3)
    c, ax, _ = bottle("upright", 0.05, -0.75, 0.75)
    pts = bottle_points(c, ax)
    ray = np.array([0.05, -0.75, 0.0]) / np.hypot(0.05, 0.75)
    pts = pts + np.outer(rng.normal(0, 0.03, len(pts)), ray)        # 3 cm depth noise along the view
    assert classify_bottle(pts)["orientation"] == "upright"


@pytest.mark.parametrize("yaw", [0.0, 0.4, 0.8, 1.2, 1.57, 2.0, 2.4, 2.8])   # every way it can point
@pytest.mark.parametrize("noise", [0.0, 0.01, 0.02])         # D435 at ~0.8 m: about 1 cm
def test_knocked_over_bottle_is_never_called_upright(yaw, noise):
    # Dec 9: knocked-over bottles were called upright
    from pill_bottle_nodes.geometry import classify_bottle
    rng = np.random.default_rng(int(yaw * 10 + noise * 1000))
    c, ax, _ = bottle("lying", 0.05, -0.75, 0.75, yaw=yaw)
    pts = bottle_points(c, ax)
    ray = np.array([0.05, -0.75, -0.55]) / np.linalg.norm([0.05, -0.75, -0.55])
    pts = pts + np.outer(rng.normal(0, noise, len(pts)), ray)
    assert classify_bottle(pts)["orientation"] == "lying"


@pytest.mark.parametrize("noise", [0.0, 0.01, 0.02])
def test_upright_bottle_is_upright_with_noise(noise):
    from pill_bottle_nodes.geometry import classify_bottle
    rng = np.random.default_rng(7)
    c, ax, _ = bottle("upright", 0.05, -0.75, 0.75)
    pts = bottle_points(c, ax)
    ray = np.array([0.05, -0.75, -0.55]) / np.linalg.norm([0.05, -0.75, -0.55])
    pts = pts + np.outer(rng.normal(0, noise, len(pts)), ray)
    assert classify_bottle(pts)["orientation"] == "upright"


# ---- Dec 9 (robot run): upright amber bottles called "knocked over" -------------------------------------------------
def _cloud(zs, rng, n=300, r=0.02):
    """Points on the front half of a bottle at the given heights (base_link), 0.7 m out."""
    z = rng.choice(zs, n)
    a = rng.uniform(-1.4, 1.4, n)
    return np.column_stack([0.7 - r * np.cos(a), r * np.sin(a), z]) + rng.normal(0, 0.004, (n, 3))


def test_upright_with_depth_only_on_cap_and_label_is_upright():
    """Amber plastic: depth comes back only from the label (2-6 cm) and the cap (7-8 cm). Height spread alone looks
    'low', but its top is 8 cm over the table seen just below it."""
    rng = np.random.default_rng(1)
    table = 0.70
    for seed in range(20):
        rng = np.random.default_rng(seed)
        zs = np.concatenate([rng.uniform(table + 0.03, table + 0.055, 50), rng.uniform(table + 0.07, table + 0.08, 50)])
        info = classify_bottle(_cloud(zs, rng), surface_z=table + rng.normal(0, 0.004))
        assert info["orientation"] == "upright", seed


def test_knocked_over_with_table_below_is_lying():
    for seed in range(20):
        rng = np.random.default_rng(seed)
        table = 0.70
        zs = rng.uniform(table + 0.005, table + 0.04, 100)
        pts = _cloud(zs, rng)
        pts[:, 1] *= 2.0                                  # lying sideways: wider than tall
        info = classify_bottle(pts, surface_z=table + rng.normal(0, 0.004))
        assert info["orientation"] == "lying", seed


def test_bad_surface_is_ignored():
    """The strip under the box hit the floor past the table edge: fall back to the shape rules."""
    rng = np.random.default_rng(3)
    table = 0.70
    zs = rng.uniform(table, table + 0.08, 200)
    assert classify_bottle(_cloud(zs, rng), surface_z=0.0)["orientation"] == "upright"


def test_surface_strip_points_reads_the_table_under_the_box():
    from pill_bottle_nodes.geometry import surface_strip_points
    depth = np.full((480, 640), 0.0)
    depth[300:400, 300:340] = 0.80              # bottle
    depth[400:480, 280:360] = 0.78              # table just below it (a bit closer)
    depth[440:480, 0:640] = np.where(depth[440:480, 0:640] > 0, depth[440:480, 0:640], 3.0)   # far floor elsewhere
    K = [600, 0, 320, 0, 600, 240, 0, 0, 1]
    pts = surface_strip_points(depth, (300, 300, 340, 400), K, near_m=0.80)
    assert len(pts) > 10 and np.allclose(pts[:, 2], 0.78)


def test_long_base_moves_are_split_not_refused():
    """Robot run Dec 9: 'translate_mobile_base = 0.509 is outside the safe range'. Now it goes in steps."""
    from pill_bottle_nodes.geometry import MOTION_LIMITS, safe_moves
    moves, notes = safe_moves({"translate_mobile_base": 0.509})
    assert len(moves) == 2 and abs(sum(m["translate_mobile_base"] for m in moves) - 0.509) < 1e-9
    assert all(abs(m["translate_mobile_base"]) <= MOTION_LIMITS["translate_mobile_base"][1] for m in moves)
    moves, _ = safe_moves({"translate_mobile_base": -0.8})
    assert len(moves) == 2 and all(-0.5 <= m["translate_mobile_base"] < 0 for m in moves)
    moves, notes = safe_moves({"joint_lift": 1.13, "wrist_extension": 0.3})
    assert moves == [{"joint_lift": 1.1, "wrist_extension": 0.3}] and notes
    moves, notes = safe_moves({"rotate_mobile_base": 3.2})
    assert -3.15 <= moves[0]["rotate_mobile_base"] <= 3.15


@pytest.mark.parametrize("length", [0.065, 0.07, 0.08, 0.09])
def test_top_height_works_for_shorter_and_taller_bottles(length):
    """Bottles 6.5-9 cm tall: upright top clears 5.7 cm, knocked over (about 4 cm across) stays under 5 cm."""
    for seed in range(10):
        rng = np.random.default_rng(seed)
        t = 0.70
        up = np.column_stack([0.7 + rng.normal(0, .01, 200), rng.normal(0, .01, 200),
                              np.concatenate([rng.uniform(t + 0.03, t + length - 0.02, 100),
                                              rng.uniform(t + length - 0.01, t + length, 100)])])
        ly = np.column_stack([0.7 + rng.uniform(-length / 2, length / 2, 200), rng.normal(0, .01, 200),
                              rng.uniform(t + 0.005, t + 0.038, 200)])
        s = t + rng.normal(0, 0.004)
        assert classify_bottle(up, surface_z=s)["orientation"] == "upright"
        assert classify_bottle(ly, surface_z=s)["orientation"] == "lying"
        assert classify_bottle(up, surface_z=s)["cue"] == "top"
