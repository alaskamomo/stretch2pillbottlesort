# grasp_server node (skill, runs on the ROBOT): picking up and dropping off.
#   action /pill_bottle/pick  PickBottle: find the bottle again, line up, grab (retries), verify, read the label
#   action /pill_bottle/drop  DropInBin: with a bottle in the claw, line up beside the bin and let go over it
# Uses grasp_planner (service), motion_node (service), gripper_vision, the head detections + depth, and
# label_reader (service, on the laptop) for the label.
# Grasp settings are this node's parameters, e.g.  ros2 param set /grasp_server gripper_squeeze -0.03
#   ros2 run pill_bottle_nodes grasp_server
import json

from pill_bottle_interfaces.action import DropInBin, PickBottle

from .actions import point, xyz
from .grasp_skill import pick
from .skill_base import SkillServer


class GraspServer(SkillServer):
    def __init__(self):
        super().__init__("grasp_server")
        self.serve("pick", PickBottle, self.pick)
        self.serve("drop", DropInBin, self.drop)

    def pick(self, g):
        # item_id may carry the OTHER bottles' spots: "bottle_1|[[x, y], ...]" (odom), so it never grabs one of those
        item_id, _, avoid = (g.item_id or "bottle").partition("|")
        try:
            self.io.avoid = [tuple(a) for a in json.loads(avoid)] if avoid else []
        except ValueError:
            self.io.avoid = []
        try:
            return self._pick(g, item_id)
        finally:
            self.io.avoid = []

    def _pick(self, g, item_id):
        if g.use_target:
            item = {"id": item_id, "xyz": xyz(g.target)}
        else:
            st = self.tm.c.wait_for("state", 8.0)
            if st is None:
                raise RuntimeError("no /pill_bottle/state: no bottle in view (or bottle_localizer isn't running)")
            item = {"id": item_id, "state": st}
        r = pick(self.io, self.tm, item, stop_after=g.stop_after, read_label=g.read_label,
                 place_back=g.place_back, attempts=g.attempts, hold_test_s=g.hold_test_s)
        res = PickBottle.Result()
        res.status, res.why, res.orientation, res.outcome = r["status"], r["why"], r["orientation"], r["outcome"]
        if r.get("hits"):
            res.why = (res.why + " " if res.why else "") + f"[hit the table {r['hits']}x]"
        res.attempts_used, res.verified = int(r["attempts_used"]), bool(r["verified"])
        res.still_holding, res.grip_effort = bool(r["still_holding"]), float(r["grip_effort"])
        if r["xyz"] is not None:
            res.position = point(r["xyz"])
        res.label_json = json.dumps(r["label"], default=str) if r["label"] else ""
        self.say(f"pick {item['id']}: {r['status']} {r['why']}")
        return res

    def drop(self, g):
        item = {"xyz": xyz(g.bin)}
        if g.rim_z > 0:
            item["rim_z"] = float(g.rim_z)
        ok = self.io.drop(item)
        res = DropInBin.Result()
        res.success = bool(ok)
        res.why = "" if ok else "couldn't line up with the bin or see it"
        return res


def main():
    GraspServer().spin()
