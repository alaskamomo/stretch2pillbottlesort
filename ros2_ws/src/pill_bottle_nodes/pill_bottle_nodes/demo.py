# demo.py: the Friday demo (T1a / T1b / T2 and the full turn-only run). No ROS here: it talks to the robot through
# an `io` (action_io.ActionIO on the robot, a fake in test/test_demo.py), the same way mission.py does.
#
#   1. You say how many bottles are out (and whether the bin is out: 1 unless you say 0).
#   2. survey(): head sweep, pan by pan. Each NEW bottle is noted with its spot ("bottle 1 at ..."), then it keeps
#      looking for the rest. Once it has all of them (or did the whole sweep), it looks for the bin.
#   3. plan_all(): a plan for every bottle, farthest from the bin first, WITHOUT moving (T1a): the turn, the grab
#      (normal for upright / drop the claw for knocked over), or "out of reach: would move up X m", "would back up".
#   4. act(): for each bottle (farthest from the bin first): pick it (max 3 grabs; grasp_server checks it's in the
#      claw at the head camera), drop it in the bin, then look into the bin to check it's there. A bottle that isn't
#      where it was -> look around again, find where it went, replan.
#   5. final_check(): count the bottles in the bin with the head camera, compare with how many there should be,
#      and report every bottle that was missed (never seen / out of reach / couldn't grab).
# Only the base TURNS (base_moves:=rotate); it never drives.
#
# io must provide: pose(), look(pan) -> [(kind, xyz_odom, extra)], pick(item, attempts) -> dict, drop(bin) -> bool,
# count_in_bin(bin) -> int | None, and (for plan_all) plan_for(item) -> plan dict from orientation_grasp.
import math
import time

from .world import WORLD_SETTINGS, WorldMemory

DEMO_SETTINGS = {
    # head pans for the sweep (deg). Stretch's head turns -231..+99; 30 deg steps cover almost all the way round.
    "look_pans_deg": [0.0, -30.0, -60.0, -90.0, -120.0, -150.0, -180.0, -210.0, 30.0, 60.0, 90.0],
    "pick_tries": 3,               # grabs per bottle (grasp_server retries inside one PickBottle goal)
    "replans": 1,                  # bottle not where it was -> look around and try again this many times
    "in_bin_margin_m": 0.10,       # a bottle seen within bin_radius_m + this of the bin's center is IN the bin
    "floor_z": 0.10,               # a bottle whose surface is below this (m) is on the floor
    "check_each_drop": True,       # look into the bin after every drop
    "full_sweep": False,           # keep looking after all the bottles are found (T2 does, to catch extra / false ones)
}

GRAB_TEXT = {
    "normal": "normal grab: claw level, bottle in the middle of the claw",
    "drop_claw": "drop the claw: raise the claw a little above the bottle, tilt the wrist down and drop onto it",
}


def xyz_text(p):
    return f"({p[0]:+.2f}, {p[1]:+.2f}, {p[2]:+.2f}) m"


def orientation_word(o):
    return "upright" if (o or "upright") == "upright" else "knocked over"


class Demo:
    def __init__(self, io, bottles, bins=1, s=None, say=print, memory=None):
        self.io, self.say = io, say
        self.want_bottles, self.want_bins = int(bottles), int(bins)
        self.s = {**WORLD_SETTINGS, **DEMO_SETTINGS, **(s or {})}
        self.mem = memory or WorldMemory(self.s, expected=self.want_bottles)
        self.order = []            # bottle ids in the order they will be picked
        self.plans = {}            # bottle id -> plan summary (plan_all)
        self.events = []           # (time, text) for the report / recorder
        self.dropped = 0
        self.done = set()          # bottle ids already tried
        self.extra_bottles = 0     # seen beyond the number asked for (left alone)

    def note(self, text):
        self.events.append((round(time.time(), 1), text))
        self.say(text)

    # ---------- 2. looking ----------
    def in_bin(self, xyz):
        b = self.mem.bin()
        return b is not None and math.hypot(xyz[0] - b["xyz"][0], xyz[1] - b["xyz"][1]) <= \
            self.s["bin_radius_m"] + self.s["in_bin_margin_m"]

    def bottles(self, statuses=None):
        return self.mem.of_type("bottle", statuses)

    def _take(self, kind, xyz, extra, quiet=False):
        """Note one thing seen. Returns the memory entry if it's a NEW bottle (or the bin seen for the first time)."""
        if kind == "bin":
            new = self.mem.bin() is None
            it = self.mem.observe("bin", xyz, **(extra or {}))
            # bottles noted before the bin was seen may really be inside it
            for b in self.bottles(("seen",)):
                if self.in_bin(b["xyz"]):
                    self.mem.set_status(b["id"], "already_in_bin")
            return it if new else None
        if self.in_bin(xyz):
            return None
        before = {b["id"] for b in self.bottles()}
        it = self.mem.observe("bottle", xyz, **(extra or {}))
        if it["id"] in before:
            return None
        if len(self.bottles(("seen",))) > self.want_bottles:
            self.mem.set_status(it["id"], "extra")
            self.extra_bottles += 1
            if not quiet:
                self.note(f"  (another bottle at {xyz_text(it['xyz'])}: more than the {self.want_bottles} expected; "
                          "leaving it)")
            return None
        return it

    def survey(self, pans=None):
        """Sequential head sweep: bottles first (each one noted as it's found), then the bin."""
        pans = [math.radians(p) for p in (pans or self.s["look_pans_deg"])]
        self.note(f"Looking for {self.want_bottles} pill bottle(s)...")
        bin_seen_at = None
        for i, pan in enumerate(pans):
            for kind, xyz, extra in sorted(self.io.look(pan), key=lambda o: o[0] != "bin"):
                it = self._take(kind, xyz, extra)
                if it is None:
                    continue
                if kind == "bin":
                    bin_seen_at = i
                    continue
                n = len(self.bottles(("seen",)))
                self.note(f"Bottle {n} of {self.want_bottles}: {it['id']} at {xyz_text(it['xyz'])}, "
                          f"{orientation_word(it.get('orientation'))}"
                          + (", on the floor" if self.on_floor(it) else ""))
            if len(self.bottles(("seen",))) >= self.want_bottles and not self.s["full_sweep"]:
                self.note(f"Found all {self.want_bottles} bottle(s).")
                break
        else:
            n = len(self.bottles(("seen",)))
            if n >= self.want_bottles:
                self.note(f"Found {n} of {self.want_bottles} bottle(s) after looking all the way around.")
            else:
                self.note(f"Only found {n} of {self.want_bottles} bottle(s) after looking all the way around.")
        # the bin (it never moves, so once is enough)
        if self.mem.bin() is None:
            self.note("Looking for the bin...")
            for pan in pans:
                for kind, xyz, extra in self.io.look(pan):
                    if kind == "bin":
                        self._take(kind, xyz, extra)
                    elif kind == "bottle":
                        it = self._take(kind, xyz, extra, quiet=True)
                        if it is not None:
                            self.note(f"  (also found {it['id']} at {xyz_text(it['xyz'])})")
                if self.mem.bin() is not None:
                    break
        b = self.mem.bin()
        if b is not None:
            self.note(f"Bin at {xyz_text(b['xyz'])}" + ("" if bin_seen_at is None else " (seen while looking for "
                                                         "the bottles)"))
            if self.want_bins == 0:
                self.note("  but you said there's no bin out: a FALSE bin")
        else:
            self.note("No bin found." + (" (You said there's no bin out: that's right.)" if self.want_bins == 0
                                         else " The bottles can't be put away."))
        self.order = self.sort_far_first()
        return self.counts()

    def on_floor(self, it):
        return float(it.get("surface_z", 1.0) or 0.0) < self.s["floor_z"]

    def sort_far_first(self):
        """Bottle ids, farthest from the bin first (the order they're picked in)."""
        b = self.mem.bin()
        todo = self.bottles(("seen",))
        if b is None:
            return [x["id"] for x in todo]
        d = lambda it: math.hypot(it["xyz"][0] - b["xyz"][0], it["xyz"][1] - b["xyz"][1])
        return [x["id"] for x in sorted(todo, key=d, reverse=True)]

    def counts(self):
        seen = len(self.bottles(("seen",)))
        return {"bottles_expected": self.want_bottles, "bottles_seen": seen, "extra_bottles": self.extra_bottles,
                "bottles_already_in_bin": len(self.bottles(("already_in_bin",))),
                "bins_expected": self.want_bins, "bin_seen": int(self.mem.bin() is not None),
                "bottles_ok": seen == self.want_bottles and self.extra_bottles == 0,
                "bin_ok": int(self.mem.bin() is not None) == min(self.want_bins, 1)}

    def coordinates(self):
        """Lines with the bin's and each bottle's coordinates (odom, m)."""
        b = self.mem.bin()
        lines = ["Coordinates (odom frame, m; the robot started at (0, 0) facing +x):",
                 f"  Bin: {xyz_text(b['xyz']) if b else 'not found'}"]
        for i, it in enumerate(self.bottles(), 1):
            lines.append(f"  Bottle {i} ({it['id']}): {xyz_text(it['xyz'])}  {orientation_word(it.get('orientation'))}"
                         f"{', floor' if self.on_floor(it) else ''}  [{it.get('status')}]")
        return lines

    # ---------- 3. planning (T1a: nothing moves) ----------
    def plan_all(self):
        self.order = self.sort_far_first()
        self.note(f"Plan ({len(self.order)} bottle(s), farthest from the bin first):")
        for k, bid in enumerate(self.order, 1):
            it = self.mem.get(bid)
            pl = self.io.plan_for(it)
            self.plans[bid] = summarize_plan(pl, it, self.s)
            self.note(f" {k}. {bid} at {xyz_text(it['xyz'])}: " + self.plans[bid]["text"])
        return self.plans

    # ---------- 4. acting (T1b / the demo) ----------
    def act(self):
        b = self.mem.bin()
        if b is None:
            self.note("No bin: not picking anything up.")
            return
        k = 0
        while True:
            # re-sorted every time: a bottle that moved (and was found again) takes its new place in the order
            todo = [x for x in self.sort_far_first() if x not in self.done]
            if not todo:
                break
            self.done.add(todo[0])
            k += 1
            self.fetch(self.mem.get(todo[0]), k)

    def fetch(self, it, k):
        self.note(f"[{k}] {it['id']} at {xyz_text(it['xyz'])} ({orientation_word(it.get('orientation'))}): picking it up")
        for round_ in range(self.s["replans"] + 1):
            r = self.io.pick(it, attempts=self.s["pick_tries"]) or {}
            status = r.get("status", "missed")
            if r.get("orientation"):
                it["orientation"] = r["orientation"]
            if status != "missing" or round_ == self.s["replans"]:
                break
            self.note(f"  {it['id']} isn't where it was; looking around for it")
            if not self.relocate(it):
                break
        grab = "drop_claw" if orientation_word(it.get("orientation")) == "knocked over" else "normal"
        if status != "picked":
            self.mem.set_status(it["id"], status if status != "error" else "missed", why=r.get("why", ""),
                                tries=r.get("attempts_used", 0))
            self.note(f"  {it['id']}: {status.upper()} {r.get('why', '')}".rstrip())
            return
        if r.get("xyz") is not None:
            self.mem.correct(it["id"], r["xyz"])
        self.note(f"  grabbed it ({GRAB_TEXT[grab].split(':')[0]}, {r.get('attempts_used', 1)} grab(s)); "
                  + ("the head camera sees it in the claw" if r.get("verified") else
                     "the head camera could NOT confirm it's in the claw"))
        self.mem.set_status(it["id"], "picked", grab=grab, verified_in_claw=bool(r.get("verified")),
                            tries=r.get("attempts_used", 1))
        if not self.io.drop(self.mem.bin()):
            self.mem.set_status(it["id"], "dropped", why="couldn't line up with the bin")
            self.note(f"  {it['id']}: couldn't drop it in the bin")
            return
        self.dropped += 1
        self.mem.set_status(it["id"], "in_bin")
        if self.s["check_each_drop"]:
            n = self.io.count_in_bin(self.mem.bin())
            ok = n is not None and n >= self.dropped
            it["seen_in_bin"] = ok
            self.note(f"  dropped in the bin; the head camera sees {'?' if n is None else n} in the bin "
                      f"(should be {self.dropped}){'' if ok else ' - NOT confirmed'}")
        else:
            self.note("  dropped in the bin")

    def relocate(self, it):
        """The bottle moved: look around again and take the nearest new bottle as this one. True if found."""
        known = {b["id"] for b in self.bottles()}
        for pan in [math.radians(p) for p in self.s["look_pans_deg"]]:
            for kind, xyz, extra in self.io.look(pan):
                if kind != "bottle" or self.in_bin(xyz):
                    continue
                other = self.mem.observe("bottle", xyz, **(extra or {}))
                if other["id"] in known and other["id"] != it["id"]:
                    continue                                   # one of the other bottles
                if other["id"] != it["id"]:                    # new spot: this is where it went
                    self.mem.items.remove(other)
                    self.mem.correct(it["id"], other["xyz"])
                    for key in ("orientation", "surface_z", "axis_yaw", "tilt_deg"):
                        if key in other:
                            it[key] = other[key]
                self.note(f"  found it at {xyz_text(it['xyz'])}; replanning")
                return True
        self.note("  couldn't find it anywhere")
        self.mem.set_status(it["id"], "missing")
        return False

    # ---------- 5. the end ----------
    def final_check(self):
        b = self.mem.bin()
        n = self.io.count_in_bin(b) if b is not None else None
        self.mem.bin_camera_count = n
        in_bin = len(self.bottles(("in_bin",)))
        self.note(f"Final check: the head camera sees {'?' if n is None else n} bottle(s) in the bin; "
                  f"{in_bin} dropped in; {self.want_bottles} expected.")
        return n

    def report(self):
        s = self.counts()
        in_bin = self.bottles(("in_bin",))
        lines = ["===== DEMO REPORT =====",
                 f"Bottles: expected {self.want_bottles}, found {len(self.bottles()) - self.extra_bottles - s['bottles_already_in_bin']}"
                 f", in the bin {len(in_bin)}; head camera count {self.mem.bin_camera_count}"]
        never = self.want_bottles - (len(self.bottles()) - self.extra_bottles - s["bottles_already_in_bin"])
        if never > 0:
            lines.append(f"  MISSED: {never} bottle(s) were never seen")
        for it in self.bottles():
            if it.get("status") in ("extra", "already_in_bin"):
                continue
            if it.get("status") != "in_bin":
                lines.append(f"  MISSED: {it['id']} at {xyz_text(it['xyz'])}: {it.get('status')} {it.get('why', '')}".rstrip())
        lines += self.coordinates()
        return lines

    def outcome(self):
        """SUCCESS when every expected bottle ended up in the bin (and the camera count agrees, if it counted)."""
        in_bin = len(self.bottles(("in_bin",)))
        cam = self.mem.bin_camera_count
        if self.want_bins == 0:
            return "SUCCESS" if self.mem.bin() is None else "FALSE_POSITIVE"
        if in_bin == self.want_bottles and (cam is None or cam >= in_bin):
            return "SUCCESS"
        if not self.bottles() and self.want_bottles:
            return "NOT_FOUND"
        return "MISS"

    def run(self, act=True):
        self.survey()
        self.plan_all()
        if act:
            self.act()
            self.final_check()
        for line in self.report():
            self.say(line)
        return self.outcome()


def summarize_plan(seq, it, s=None):
    """orientation_grasp.plan_sequence result for one bottle -> {ok, grab, turn_deg, move_up_m, back_up_m, text}."""
    s = {**DEMO_SETTINGS, **(s or {})}
    floor = float(it.get("surface_z", 1.0) or 0.0) < s["floor_z"]
    words = orientation_word(it.get("orientation"))
    where = words + (" on the floor" if floor else "")
    out = {"ok": bool(seq["ok"]), "grab": "", "turn_deg": 0.0, "move_up_m": 0.0, "back_up_m": 0.0,
           "orientation": words, "floor": floor}
    turns = sum(st["base_rotate"] for st in seq["steps"] if st["next_step"] == "rotate_base" and st["success"])
    out["turn_deg"] = round(math.degrees(turns), 1)
    final = seq["final"]
    if seq["ok"]:
        out["grab"] = final.get("grab", "normal")
        out["text"] = (f"{where}. Turn the base {out['turn_deg']:+.0f} deg, then {GRAB_TEXT[out['grab']]} "
                       f"(arm {final['arm_grasp']:.2f} m, lift {final['lift']:.2f} m)."
                       + (" No backing up needed." if floor else ""))
        return out
    out["grab"] = final.get("grab", "")
    how = f" When in reach: {GRAB_TEXT[out['grab']]}." if out["grab"] in GRAB_TEXT else ""
    if final.get("next_step") == "drive_base" and final.get("base_translate", 0.0) > 0:
        out["move_up_m"] = round(final["base_translate"], 2)
        out["text"] = f"{where}. OUT OF RANGE: it would have moved up about {out['move_up_m']:.2f} m to grab it.{how}"
    elif final.get("next_step") == "drive_base" and final.get("base_translate", 0.0) < 0:
        out["back_up_m"] = round(-final["base_translate"], 2)
        out["text"] = f"{where}. TOO CLOSE: it would back up about {out['back_up_m']:.2f} m first.{how}"
    else:
        out["text"] = f"{where}. NO PLAN: {seq['reason']}{how}"
    return out
