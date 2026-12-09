# actions.py: the action names, types and goal builders the mission, task manager and testers use.
# Each action is served by one node; the comment says which.
from geometry_msgs.msg import Point

from pill_bottle_interfaces.action import CountBin, DriveTo, DropInBin, Look, MoveBase, PickBottle
from pill_bottle_interfaces.msg import Circle

TYPES = {"look": Look, "count_bin": CountBin,            # look_server
         "pick": PickBottle, "drop": DropInBin,          # grasp_server
         "drive_to": DriveTo, "move_base": MoveBase}     # navigator
WHERE = {"look": "start look_server: robot.launch.py", "count_bin": "start look_server: robot.launch.py",
         "pick": "start grasp_server: robot.launch.py", "drop": "start grasp_server: robot.launch.py",
         "drive_to": "start navigator: robot.launch.py (lidar on)", "move_base": "start navigator: robot.launch.py"}


def point(xyz):
    p = Point()
    p.x, p.y = float(xyz[0]), float(xyz[1])
    p.z = float(xyz[2]) if len(xyz) > 2 else 0.0
    return p


def xyz(p):
    return float(p.x), float(p.y), float(p.z)


def circles(items):
    """[(x, y, r[, id])] -> [Circle]"""
    out = []
    for it in items:
        c = Circle()
        c.x, c.y, c.r = float(it[0]), float(it[1]), float(it[2])
        c.id = str(it[3]) if len(it) > 3 and it[3] is not None else ""
        out.append(c)
    return out


def from_circles(msgs):
    return [(c.x, c.y, c.r, c.id or None) for c in msgs]


def seen_to_tuple(o):
    """SeenObject -> (kind, xyz_odom, xyz_base, extra) like world_robot.RosIO.locate."""
    extra = {"confidence": round(float(o.confidence), 2)}
    if o.kind == "bottle":
        extra.update(orientation=o.orientation, tilt_deg=round(o.tilt_deg), surface_z=round(o.surface_z, 3),
                     axis_yaw=round(o.axis_yaw, 3), num_points=int(o.num_points), in_bin=bool(o.in_bin))
    else:
        extra.update(rim_z=round(o.rim_z, 3))
    return o.kind, xyz(o.position), xyz(o.position_base), extra
