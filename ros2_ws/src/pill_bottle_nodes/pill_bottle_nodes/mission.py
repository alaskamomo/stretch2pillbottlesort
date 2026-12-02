# mission.py: the full-run logic (T15), and the look-around / drive-around-obstacles pieces T18, T13 and T12 use.
# No ROS here: it talks to the robot through an `io` object, so the SAME code runs on the robot (world_robot.RosIO)
# and in the simulated room in test/test_world.py.
#
# io must provide:
#   pose()                 -> (x, y, yaw) in odom
#   look(pan)              -> [(kind, (x, y, z) odom, extra dict)] seen with the head at that pan (kind: bottle | bin)
#   scan_circles()         -> [(x, y, r)] lidar obstacles in odom
#   scan_robot()           -> [(x, y)] lidar points in the robot frame (x forward), for the live check before a drive
#   rotate(rad), translate(m)
#   pick(item)             -> dict(status = picked | missing | out_of_range | missed, plus orientation, label, xyz)
#   drop(bin_item)         -> True if the bottle was let go over the bin
#   count_in_bin(bin_item) -> bottles the head camera sees in the bin, or None
#
# On the robot the io is action_io.ActionIO: look/pick/drop/count are actions on look_server and grasp_server, and
# when the io has drive_to / move_base / back_up the driving is handed to the navigator node (its DriveTo and
# MoveBase actions run this same drive_to logic there, next to the lidar).
#
# End of the run (demo bin check): drive as close as it can to the bin and count the bottles in it with the head
# camera. All of them there -> back up a little and stop. Fewer -> look around for the missing one(s), bring each
# to the bin, and check again (max_bin_checks times). Bottles seen INSIDE the bin are never picked up again.
import math
import time

from .world import (WORLD_SETTINGS, corridor_blocked, lookout_spots, path_to_moves, plan_path, rear_blocked,
                    report_lines, stand_spot)

MISSION_SETTINGS = {
    # head pans for a look-around: Stretch's head turns from -231 to +99 deg, so -225..95 in 30 deg steps covers
    # almost the whole circle (the D435 sees about 42 deg across in the upright image)
    "look_pans_deg": [-225.0, -195.0, -165.0, -135.0, -105.0, -75.0, -45.0, -15.0, 15.0, 45.0, 75.0, 95.0],
    "max_replans": 6,
    "retry_blocked": 1,            # try a blocked bottle again this many times (from wherever the robot is then)
    "arrive_tol_m": 0.06,
    # demo bin check at the end
    "bin_check_stand_off_m": 0.55, # stop this far from the bin's center to count (as close as the base safely gets)
    "bin_backup_m": 0.30,          # back up this much when every bottle is in the bin, then stop
    "max_bin_checks": 3,           # count, fetch the missing ones, count again: at most this many counts
    "in_bin_margin_m": 0.10,       # a bottle seen within bin_radius_m + this of the bin's center is IN the bin
}


class Mission:
    def __init__(self, io, memory, s=None, say=print):
        self.io, self.mem, self.say = io, memory, say
        self.s = dict(WORLD_SETTINGS, **MISSION_SETTINGS, **(s or {}))
        self.visited = set()
        self.start = tuple(io.pose()[:2])
        self.log = []                          # what happened, for the report / test logs
        self.stats = {"replans": 0, "detours": 0, "stopped_by_lidar": 0, "drives": 0, "bin_checks": 0}

    def note(self, text):
        self.log.append((round(time.time(), 1), text))
        self.say(text)

    # ---------- seeing ----------
    def in_bin(self, xyz):
        """Is this spot inside the bin (a bottle already dropped in, seen through the clear bin)?"""
        b = self.mem.bin()
        return b is not None and math.hypot(xyz[0] - b["xyz"][0], xyz[1] - b["xyz"][1]) <= \
            self.s["bin_radius_m"] + self.s["in_bin_margin_m"]

    def look_around(self, pans=None, revive=False):
        """Head sweep + lidar. Returns the number of new bottles. Bottles seen inside the bin are skipped.
        revive: a bottle re-seen that had been given up on (dropped beside the bin / missing) is worth another try."""
        before = len(self.mem.of_type("bottle"))
        for pan in (pans if pans is not None else [math.radians(p) for p in self.s["look_pans_deg"]]):
            seen = sorted(self.io.look(pan), key=lambda o: o[0] != "bin")      # the bin first, then the bottles
            for kind, xyz, extra in seen:
                if kind == "bottle" and self.in_bin(xyz):
                    continue
                it = self.mem.observe(kind, xyz, **(extra or {}))
                if revive and kind == "bottle" and it.get("status") in ("dropped", "missing"):
                    self.mem.set_status(it["id"], "seen")
        self.mem.add_obstacles(self.io.scan_circles())
        new = len(self.mem.of_type("bottle")) - before
        b = self.mem.bin()
        self.note(f"Looked around: {len(self.mem.of_type('bottle'))} bottle(s) ({new} new), "
                  f"bin {'at ({:+.2f}, {:+.2f})'.format(*b['xyz'][:2]) if b else 'not seen'}, "
                  f"{len(self.mem.of_type('obstacle'))} obstacle(s)")
        return new

    # ---------- driving ----------
    def drive_to(self, xy, stand=True, what="target", stand_off=None):
        """Drive near xy (stand_off_m away when stand, or stand_off) around obstacles. Returns (ok, why)."""
        if hasattr(self.io, "drive_to"):                     # the navigator node does it (action_io.ActionIO)
            ok, why, stats, found = self.io.drive_to(xy, stand, what, stand_off, self.mem.obstacles())
            for k in self.stats:
                self.stats[k] += stats.get(k, 0)
            if stats.get("detours"):
                self.note(f"  detour around obstacles on the way to the {what}")
            self.mem.add_obstacles(found)
            return ok, why
        s_spot = self.s if stand_off is None else dict(self.s, stand_off_m=stand_off)
        for _ in range(self.s["max_replans"]):
            pose = self.io.pose()
            obs = self.mem.obstacles()
            spot = stand_spot(xy, pose[:2], obs, s_spot) if stand else tuple(xy)
            if spot is None:
                return False, f"every spot around the {what} is blocked"
            if math.hypot(pose[0] - spot[0], pose[1] - spot[1]) < self.s["arrive_tol_m"]:
                return True, ""
            plan = plan_path(pose[:2], spot, obs, self.s)
            if not plan["ok"]:
                return False, f"no way around {plan['blocked_by']}"
            if plan["detour"]:
                self.stats["detours"] += 1
                self.note(f"  detour around {plan['blocked_by']} ({len(plan['waypoints']) - 1} point(s))")
            if self._execute(path_to_moves(pose, plan["waypoints"], self.s)):
                self.mem.add_obstacles(self.io.scan_circles())
                return True, ""
            self.stats["replans"] += 1
        return False, "too many replans"

    def _execute(self, moves):
        if hasattr(self.io, "move_base"):                    # the navigator node checks the lidar and moves
            for kind, amount in moves:
                ok, why = self.io.move_base(kind, amount)
                if not ok:
                    self.stats["stopped_by_lidar"] += 1
                    self.note(f"  {why}; stopping to replan")
                    self.mem.add_obstacles(self.io.scan_circles())
                    return False
                if kind == "translate":
                    self.stats["drives"] += 1
            return True
        for kind, amount in moves:
            if kind == "translate":
                hit = corridor_blocked(self.io.scan_robot(), amount, self.s)
                if hit is not None:
                    self.stats["stopped_by_lidar"] += 1
                    self.note(f"  something {hit:.2f} m ahead; stopping to replan")
                    self.mem.add_obstacles(self.io.scan_circles())
                    return False
                self.stats["drives"] += 1
                self.io.translate(amount)
            else:
                self.io.rotate(amount)
        return True

    def go_look(self):
        """Drive to the next lookout spot and look around. False = no lookout spots left."""
        for spot in lookout_spots(self.start, self.mem.obstacles(), self.s):
            key = (round(spot[0], 2), round(spot[1], 2))
            if key in self.visited:
                continue
            self.visited.add(key)
            ok, _ = self.drive_to(spot, stand=False, what="lookout spot")
            if not ok:
                continue
            self.look_around()
            return True
        return False

    def find_bin(self):
        while self.mem.bin() is None:
            if not self.go_look():
                return False
        return True

    # ---------- the run ----------
    def next_bottle(self):
        b = self.mem.nearest("bottle", tuple(self.io.pose()[:2]))
        if b is None:
            b = next((x for x in self.mem.of_type("bottle", ("blocked",))
                      if x.get("tries", 0) <= self.s["retry_blocked"]), None)
        return b

    def run(self):
        """Look around, find the bin, then fetch bottles until all expected are in (or none left to try)."""
        self.look_around()
        if not self.find_bin():
            self.note("Couldn't find the bin anywhere; stopping before picking anything up.")
            return self.mem
        while True:
            b = self.next_bottle()
            if b is None:
                if self.mem.expected and self.mem.summary()["in_bin"] < self.mem.expected and self.go_look():
                    continue
                break
            self.fetch(b)
        self.check_bin()
        for line in report_lines(self.mem):
            self.say(line)
        return self.mem

    def fetch(self, b):
        self.note(f"Going for {b['id']} at ({b['xyz'][0]:+.2f}, {b['xyz'][1]:+.2f})")
        ok, why = self.drive_to(b["xyz"][:2], what=b["id"])
        if not ok:
            self.mem.set_status(b["id"], "blocked", why=why, tries=b.get("tries", 0) + 1)
            self.note(f"  {b['id']} blocked: {why}")
            return
        got = self.io.pick(b) or {}
        status = got.get("status", "missed")
        extra = {k: v for k, v in got.items() if k in ("orientation", "label", "why")}
        if got.get("xyz") is not None:
            self.mem.correct(b["id"], got["xyz"])
        if status != "picked":
            self.mem.set_status(b["id"], status, tries=b.get("tries", 0) + 1, **extra)
            self.note(f"  {b['id']}: {status} {got.get('why', '')}")
            return
        self.mem.set_status(b["id"], "picked", **extra)
        binn = self.mem.bin()
        ok, why = self.drive_to(binn["xyz"][:2], what="bin")
        if not ok or not self.io.drop(binn):
            self.mem.set_status(b["id"], "dropped", why=why or "drop failed")
            self.note(f"  {b['id']}: couldn't get it to the bin ({why or 'drop failed'})")
            return
        self.mem.set_status(b["id"], "in_bin")
        self.note(f"  {b['id']} is in the bin ({self.mem.summary()['in_bin']} so far)")
        self.look_around()                    # new spot: may see bottles that were hidden before

    # ---------- the demo bin check ----------
    def check_bin(self):
        """Drive as close as it can to the bin and count the bottles in it with the head camera. All there (or no
        count was given) -> back up a little and stop. Some missing -> look around, bring them, count again."""
        want = self.mem.expected
        for attempt in range(1, self.s["max_bin_checks"] + 1):
            binn = self.mem.bin()
            if binn is None:
                return
            ok, why = self.drive_to(binn["xyz"][:2], what="bin", stand_off=self.s["bin_check_stand_off_m"])
            if not ok:
                self.note(f"Bin check: can't get close to the bin ({why}); not counting")
                return
            self.stats["bin_checks"] += 1
            n = self.io.count_in_bin(binn)
            self.mem.bin_camera_count = n
            dropped = self.mem.summary()["in_bin"]
            have = dropped if n is None else n
            self.note(f"Bin check {attempt}: the camera sees "
                      + (f"{n} bottle{'s' if n != 1 else ''} in the bin" if n is not None else "into the bin: no "
                         f"(going by the {dropped} drop{'s' if dropped != 1 else ''})")
                      + (f", want {want}" if want else ""))
            if not want or have >= want:
                self.note("All the bottles are in the bin." if want else "Counted the bin.")
                self.back_up()
                return
            missing = want - have
            self.note(f"  {missing} missing; looking for {'it' if missing == 1 else 'them'}")
            if not self.find_missing():
                self.note("  no more bottles found anywhere; stopping")
                self.back_up()
                return
        self.note(f"Bin check: still not all {want} after {self.s['max_bin_checks']} counts; stopping")
        self.back_up()

    def find_missing(self):
        """Look from here (and the lookout spots if needed) for bottles not in the bin, and bring them. False if
        nothing was found to bring."""
        self.look_around(revive=True)
        b = self.next_bottle()
        while b is None and self.go_look():
            b = self.next_bottle()
        if b is None:
            return False
        while b is not None:
            self.fetch(b)
            b = self.next_bottle()
        return True

    def back_up(self):
        d = self.s["bin_backup_m"]
        if d <= 0:
            return
        if hasattr(self.io, "move_base"):
            ok, why = self.io.move_base("translate", -d)
            self.note(f"Backed up {d:.2f} m. Stopped." if ok else f"  {why}; not backing up")
            return
        hit = rear_blocked(self.io.scan_robot(), d, self.s)
        if hit is not None:
            self.note(f"  something {hit:.2f} m behind; not backing up")
            return
        self.io.translate(-d)
        self.note(f"Backed up {d:.2f} m. Stopped.")
