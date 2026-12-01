# orientation.py: combine the two ways of telling how the bottle is sitting (ticket T17). No ROS, unit tested.
#
#   depth   bottle_localizer fits the bottle's depth points (geometry.classify_bottle): exact tilt angle, but it
#           needs enough points. Few points (far away, shiny, small in the image, on a high shelf) -> noisy.
#   vision  orientation_classifier runs a YOLOv8 classification model on the bottle crop: works with any number
#           of depth points, but only gives a class and a confidence.
#
# Rule: depth wins when it has enough points AND a clear angle; otherwise a confident vision answer wins;
# otherwise depth (it's what the grasp planner always used).
import math

ORIENTATION_SETTINGS = {
    "use_vision_orientation": True,
    "vision_max_age_s": 1.5,          # ignore a vision answer older than this
    "vision_min_conf": 0.6,           # vision answers below this are ignored
    "depth_trust_points": 150,        # depth needs at least this many points to overrule vision...
    "depth_clear_margin_deg": 10.0,   # ...and a tilt this far from the upright/lying thresholds
}


def label_from_class(name):
    """Map a model's class name to upright | lying | tilted (names like 'upright', 'on_side', 'knocked_over')."""
    n = str(name).lower()
    if "tilt" in n or "lean" in n:
        return "tilted"
    if "up" in n or "stand" in n or "straight" in n:
        return "upright"
    if any(k in n for k in ("ly", "side", "knock", "down", "flat", "over")):
        return "lying"
    return None


def depth_label(tilt_deg, upright_max_deg=30.0, lying_min_deg=60.0):
    if tilt_deg < upright_max_deg:
        return "upright"
    if tilt_deg > lying_min_deg:
        return "lying"
    return "tilted"


def depth_is_clear(tilt_deg, num_points, s, upright_max_deg=30.0, lying_min_deg=60.0):
    m = s["depth_clear_margin_deg"]
    return num_points >= s["depth_trust_points"] and (tilt_deg <= upright_max_deg - m or tilt_deg >= lying_min_deg + m)


def fuse_orientation(tilt_deg, num_points, vision, s, upright_max_deg=30.0, lying_min_deg=60.0):
    """-> (orientation, source, agree).

    tilt_deg, num_points: from the depth fit. vision: None or dict(label, conf, age_s).
    source: depth | vision | both.  agree: None if there was no usable vision answer.
    """
    d = depth_label(tilt_deg, upright_max_deg, lying_min_deg)
    usable = (s["use_vision_orientation"] and vision is not None and vision.get("label") in ("upright", "lying", "tilted")
              and vision.get("age_s", math.inf) <= s["vision_max_age_s"] and vision.get("conf", 0.0) >= s["vision_min_conf"])
    if not usable:
        return d, "depth", None
    v = vision["label"]
    if v == d:
        return d, "both", True
    if depth_is_clear(tilt_deg, num_points, s, upright_max_deg, lying_min_deg):
        return d, "depth", False
    return v, "vision", False


# ---------------- bottles in the bin (T17 bin trials) ----------------
# The bin is clear, so the camera sees bottles inside it, but depth through the plastic is unreliable: in the bin
# the vision model's answer is the one used. A bottle is in the bin when its box center is inside the bin's box.

def center_in(box, other):
    """box, other: (x1, y1, x2, y2). Is box's center inside other?"""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return other[0] <= cx <= other[2] and other[1] <= cy <= other[3]


BIN_TRUTH_LETTERS = {"u": "upright", "l": "lying", "t": "tilted"}


def parse_bin_truth(answer):
    """'bul' -> ['lying', 'upright'] (b = in the bin, then one letter per bottle in it). None if not a bin answer."""
    a = answer.strip().lower()
    if not a.startswith("b") or len(a) < 2 or any(ch not in BIN_TRUTH_LETTERS for ch in a[1:]):
        return None
    return sorted(BIN_TRUTH_LETTERS[ch] for ch in a[1:])


def score_bin_frames(truth, frames):
    """truth: sorted labels of the bottles really in the bin. frames: per frame, the labels the model gave the
    bottles it saw in the bin. -> (outcome, seen, right): seen = the most common answer over the frames (sorted
    labels), right = how many bottles it got right (count and orientation). SUCCESS only when seen == truth."""
    from collections import Counter
    answers = [tuple(sorted(f)) for f in frames]
    if not answers:
        return "NOT_FOUND", [], 0
    seen = list(Counter(answers).most_common(1)[0][0])
    right = sum((Counter(seen) & Counter(truth)).values())
    if seen == truth:
        return "SUCCESS", seen, right
    if not seen:
        return "NOT_FOUND", seen, right
    return ("MISCOUNT" if len(seen) != len(truth) else "MISS"), seen, right
