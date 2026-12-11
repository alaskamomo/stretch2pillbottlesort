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
import os
import time

from .world import WORLD_SETTINGS, WorldMemory

DEMO_SETTINGS = {
    # head pans for the sweep (deg): straight ahead round to the arm side (right) and a bit past it. Nothing behind.
    # Widen it (e.g. add 30, 60, -180) if the bottles can be anywhere.
    "look_pans_deg": [30.0, 0.0, -30.0, -60.0, -90.0, -120.0, -150.0],
    # bottles still missing after the table-height sweep: sweep again with the camera tilted down at the floor
    "floor_tilt": -0.85,           # T1b / demo floor looks (to the side, the base turns so the arm isn't in view)
    "floor_tilt_head_only": -0.60, # T1a / T2 floor looks: head only, the base never moves
    "bin_check_keep_m": 0.45,      # T1b / demo: drive up until the bin's center is this far from the base center (as
                                   # close as it safely gets), look down into it, count, then back up again
    "drive_up_max_m": 2.50,
    # Dec 11: looking DOWN into the bin was unreliable (few training pictures from that angle). In the demo the robot
    # doesn't look inside: bottles already in it come from your answer, and it counts its own drops. T2 still looks.
    "look_into_bin_demo": False,        # same as world_robot's: out of reach -> drive up (stops 0.45 m short). Big so
                                   # where the robot starts doesn't matter (Dec 9: "out of reach" after the back-up)
    "start_back_up_m": 0.20,       # T1b / demo: back up this much before searching, in case a bottle is on the
                                   # floor right next to the base (too close to see or grab)
    "bin_clear_m": 0.06,           # the claw's path to a bottle must pass at least this far outside the bin
    "around_bin_steps_deg": [30.0, -30.0, 60.0, -60.0, 90.0, -90.0],   # ...else try coming in from these angles
    "around_bin_max_move_m": 0.80, # ...driving at most this far to get there
    "close_look_deg": 15.0,        # after a new bottle: look this far either side of that pan, and right at it
    "close_look_radius_m": 0.6,    # ...and take everything within this of it
    "pick_tries": 3,               # grabs per bottle (grasp_server retries inside one PickBottle goal)
    "replans": 1,                  # bottle not where it was -> look around and try again this many times
    "relocate_radius_m": 0.45,     # a lost bottle is searched for within this of where it was last seen
    "floor_below_m": 0.30,         # a spot lower than this is on the floor
    "floor_see_min_m": 0.55,       # the head camera can't see the floor closer than this: back up first
    "bin_inside_m": 0.10,          # camera said "not in the bin" but it's this close to the bin's center: it IS in it
    "in_bin_margin_m": 0.0,        # no camera answer: a bottle within bin_radius_m + this of the bin's center is IN it
    "floor_z": 0.10,               # a bottle whose surface is below this (m) is on the floor
    "check_each_drop": True,       # look into the bin after every drop
    "full_sweep": False,           # keep looking after all the bottles are found (off: stop once it has them all)
    "check_floor": True,           # T1b / demo ask "Check the floor?": no = no back-up at the start, no floor looks
    "knocked_over": True,          # T1b / demo ask "Look for knocked-over bottles?": no = knocked-over ones are left
    "survey_drive_to_bin": False,  # survey() (T2, T1a): the base never moves; the head looks down into the bin
}

GRAB_TEXT = {
    "normal": "normal grab: claw level, bottle in the middle of the claw",
    "drop_claw": "drop the claw: raise the claw a little above the bottle, tilt the wrist down and drop onto it",
    "cap": "cap grab: claw straight down from above onto the cap (floor bottle)",
}


def xyz_text(p):
    return f"({p[0]:+.2f}, {p[1]:+.2f}, {p[2]:+.2f}) m"


SHOW_ORIENTATION = os.environ.get("PILL_ORIENTATION", "on").lower() != "off"   # Dec 11: off for the demo


def orient_text(it, pre="", post=""):
    """'upright' / 'knocked over' for printouts, or nothing when orientation is off."""
    return f"{pre}{orientation_word(it.get('orientation'))}{post}" if SHOW_ORIENTATION else ""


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
        self.hits = 0              # times the arm hit something (and backed off) while grabbing
        self.done = set()          # bottle ids already tried
        self.extra_bottles = 0     # seen beyond the number asked for (left alone)

    def note(self, text):
        self.events.append((round(time.time(), 1), text))
        self.say(text)

    # ---------- 2. looking ----------
    def in_bin(self, xyz, extra=None):
        if extra is not None and extra.get("in_bin"):    # the camera: box inside the bin, behind its wall
            return True
        b = self.mem.bin()
        if b is None:
            return False
        # The camera can miss it (the bin's box cut off up close, Dec 9): a bottle whose spot is well inside the bin's
        # footprint is in it. With a camera answer of "no" only the middle of the bin counts (a bottle right beside
        # the bin's wall stays a bottle to pick).
        r = self.s["bin_inside_m"] if extra is not None and "in_bin" in extra else \
            self.s["bin_radius_m"] + self.s["in_bin_margin_m"]
        return math.hypot(xyz[0] - b["xyz"][0], xyz[1] - b["xyz"][1]) <= r

    def bottles(self, statuses=None):
        return self.mem.of_type("bottle", statuses)

    def found(self):
        """Bottles accounted for: out on the floor/table + already in the bin (extras not counted)."""
        return len([b for b in self.bottles() if b.get("status") != "extra"])

    def _take(self, kind, xyz, extra, quiet=False, used=None):
        """Note one thing seen. Returns the memory entry if it's a NEW bottle (or the bin seen for the first time)."""
        if kind == "bin":
            new = self.mem.bin() is None
            it = self.mem.observe("bin", xyz, **(extra or {}))
            # bottles noted before the bin was seen may really be inside it
            for b in self.bottles(("seen",)):
                if self._out_mode() and not b.get("in_bin"):
                    continue                    # demo: only the camera's "it's in the bin" moves it there
                if self.in_bin(b["xyz"], {"in_bin": b.get("in_bin")} if "in_bin" in b else None):
                    self.mem.set_status(b["id"], "already_in_bin")
            return it if new else None
        before = {b["id"] for b in self.bottles()}
        if self.in_bin(xyz, extra):
            # a bottle already in the bin: counted (it's one of the bottles out), never picked up. Once the robot has
            # dropped some in itself, bottles seen in the bin are its own, so they aren't counted again.
            if self.dropped:
                return None
            if getattr(self, "bin_frozen", False) and \
                    0 < self.inside_count() <= len(self.bottles(("already_in_bin",))):
                return None        # all the bottles in the bin are counted (it looked into it): not a new one
            ex = set(used or ())
            if self._out_mode():
                # Dec 10: a bottle seen IN the bin was merged with a bottle OUTSIDE it next to the bin, so the robot
                # thought that one was already done. In-bin sightings only ever match bottles already in the bin.
                ex |= {b["id"] for b in self.bottles() if b.get("status") != "already_in_bin"}
            it = self.mem.observe("bottle", xyz, exclude=ex, **(extra or {}))
            if used is not None:
                used.add(it["id"])
            if it["id"] not in before:
                self.mem.set_status(it["id"], "already_in_bin")
                if not quiet:
                    k = len(self.bottles(("already_in_bin",)))
                    self.note(f"Pill bottle #{k} spotted in bin at: {xyz_text(it['xyz'])}")
            elif it.get("status") == "seen" and not self._out_mode():
                self.mem.set_status(it["id"], "already_in_bin")
            return None
        ex = set(used or ())
        if self._out_mode():                     # ...and a bottle OUTSIDE never matches one in the bin
            ex |= {b["id"] for b in self.bottles(("already_in_bin",))}
        it = self.mem.observe("bottle", xyz, exclude=ex, **(extra or {}))
        if used is not None:
            used.add(it["id"])
        o = (extra or {}).get("orientation")
        if o:                                   # every sighting votes; the bottle keeps the majority answer
            votes = it.setdefault("orient_votes", {})
            key = "upright" if o == "upright" else "lying"
            votes[key] = votes.get(key, 0) + 1
            it["orientation"] = max(votes, key=lambda k: (votes[k], k == "upright"))
        if it["id"] in before:
            return None
        if (self.out_found() > self.want_out()) if self._out_mode() else (self.found_total() > self.want_bottles):
            self.mem.set_status(it["id"], "extra")
            self.extra_bottles += 1
            if not quiet:
                self.note(f"  (another bottle at {xyz_text(it['xyz'])}: more than the {self.want_bottles} expected; "
                          "leaving it)")
            return None
        return it

    def _look_and_take(self, found_iter, quiet=False):
        """Note everything from one look. Returns the NEW bottles (outside the bin)."""
        new, used = [], set()                    # ids matched in THIS picture: never merge two of them
        for kind, xyz, extra in sorted(found_iter, key=lambda o: o[0] != "bin"):
            it = self._take(kind, xyz, extra, quiet=quiet, used=used)
            if it is not None and kind == "bottle":
                new.append(it)
                n, of = (self.out_found(), self.want_out()) if self._out_mode() else (self.found_total(), self.want_bottles)
                self.note(f"Bottle {n} of {of}" + (" outside the bin" if self._out_mode() else "")
                          + f": {it['id']} at {xyz_text(it['xyz'])}" + orient_text(it, ", ")
                          + (", on the floor" if self.on_floor(it) else ""))
        return new

    def _floor_pass(self, pans, on_new=None, world=False):
        """Camera tilted down at the floor near the robot. on_new(pan, new) is called for new bottles.
        world=True (T1b / demo): pans are room directions and the base may turn for them; otherwise (T1a / T2) head
        pans with the head-only tilt, the base never moves."""
        self.note("Checking the floor...")
        tilt = self.s["floor_tilt"] if world else self.s["floor_tilt_head_only"]
        for pan in pans:
            if self.have_all() and not self.s["full_sweep"]:
                return
            if world:
                pan = self._head_pan_for(pan)
            new = self._look_and_take(self.io.look(pan, tilt))
            if new:
                self._close_look(pan, new)
                if on_new:
                    on_new(pan, new)

    def _close_look(self, pan, new):
        """A bottle was just found at this pan: look either side of it and right at it (head tilted down to it),
        since bottles are usually set out near each other."""
        d = math.radians(self.s["close_look_deg"])
        for p in (pan - d, pan + d):
            if self.have_all() and not self.s["full_sweep"]:
                return
            self._look_and_take(self.io.look(p))
        if hasattr(self.io, "look_near"):
            for it in list(new):
                if self.have_all() and not self.s["full_sweep"]:
                    return
                self._look_and_take(self.io.look_near(it["xyz"], self.s["close_look_radius_m"]))

    def survey(self, pans=None, drive_to_bin=None):
        """T2 / T1a, in this order (Dec 9):
          1. the bin,
          2. the bottles IN the bin (drives up and looks down into it when it may drive: T2),
          3. the bottles out of the bin (table),
          4. the floor, ONLY if it hasn't found them all yet.
        T1a never drives (only the head moves)."""
        pans = [math.radians(p) for p in (pans or self.s["look_pans_deg"])]
        drive = self.s.get("survey_drive_to_bin", False) if drive_to_bin is None else drive_to_bin
        # 1. the bin (bottles in the same pictures are left for step 3, once it's known what's inside the bin).
        # Looked for even when you said there's none, to catch a false bin.
        self.note("Looking for the bin...")
        for pan in pans:
            self._look_and_take([o for o in self.io.look(pan) if o[0] == "bin"], quiet=True)
            if self.mem.bin() is not None:
                break
        b = self.mem.bin()
        if b is not None:
            self.note(f"Bin at {xyz_text(b['xyz'])}")
            # 2. what's in it
            self._check_bin(drive=drive, reach=False)
        else:
            self.note("No bin found." + (" (You said there's no bin out: that's right.)" if self.want_bins == 0
                                         else ""))
        # 3. bottles out of the bin
        inside = self.inside_count()
        if self.found_total() < self.want_bottles or self.s["full_sweep"]:
            self.note(f"Looking for the other {self.want_bottles - inside} pill bottle(s) (outside the bin)...")
            for pan in pans:
                new = self._look_and_take(self.io.look(pan))
                if new:
                    self._close_look(pan, new)
                if self.have_all() and not self.s["full_sweep"]:
                    break
        # 4. the floor, only if some are still missing
        if self.found_total() < self.want_bottles:
            self._floor_pass(pans)
        n = self.found_total()
        self.note(f"Found {n} of {self.want_bottles} bottle(s): {self.inside_count()} in the bin, "
                  f"{n - self.inside_count()} out.")
        if b is not None and self.want_bins == 0:
            self.note("  but you said there's no bin out: a FALSE bin")
        self.order = self.sort_far_first()
        return self.counts()

    def inside_count(self):
        """Bottles in the bin: the ones it located there, or the head camera's count if that's more (two bottles
        side by side in the bin can look like one spot)."""
        return max(len(self.bottles(("already_in_bin",))), getattr(self, "bin_start", 0))

    def found_total(self):
        return self.found() - len(self.bottles(("already_in_bin",))) + self.inside_count()

    # ---- demo / T1b (Dec 10): bottles already in the bin NEVER count toward the ones it has to go and get ----
    def _out_mode(self):
        return self.s.get("user_inside") is not None

    def want_out(self):
        """How many bottles OUTSIDE the bin it has to find and bin: total you said - the ones you said are in it."""
        return max(self.want_bottles - int(self.s.get("user_inside") or 0), 0)

    def out_found(self):
        """Bottles found OUTSIDE the bin (still out, or already picked/binned by the robot)."""
        return len([b for b in self.bottles() if b.get("status") not in ("extra", "already_in_bin")])

    def have_all(self):
        """Done looking? Demo: only bottles outside the bin count, so one sitting in the bin never stops the search."""
        if self._out_mode():
            return self.out_found() >= self.want_out()
        return self.found_total() >= self.want_bottles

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
        inside = self.inside_count()
        out = self.found() - len(self.bottles(("already_in_bin",)))   # still out, or picked up / binned by the robot
        return {"bottles_expected": self.want_bottles, "bottles_seen": out + inside, "bottles_out": out,
                "bottles_already_in_bin": inside, "extra_bottles": self.extra_bottles,
                "bins_expected": self.want_bins, "bin_seen": int(self.mem.bin() is not None),
                "bottles_ok": out + inside == self.want_bottles and self.extra_bottles == 0,
                "bin_ok": int(self.mem.bin() is not None) == min(self.want_bins, 1)}

    def coordinates(self):
        """Lines with the bin's and each bottle's coordinates (odom, m)."""
        b = self.mem.bin()
        lines = ["Coordinates (odom frame, m; the robot started at (0, 0) facing +x):",
                 f"  Bin: {xyz_text(b['xyz']) if b else 'not found'}"]
        for i, it in enumerate(self.bottles(), 1):
            lines.append(f"  Bottle {i} ({it['id']}): {xyz_text(it['xyz'])}{orient_text(it, '  ')}"
                         f"{', floor' if self.on_floor(it) else ''}  [{it.get('status')}]")
        return lines

    # ---------- 3. planning (T1a: nothing moves) ----------
    def plan_all(self, ids=None):
        self.order = [b for b in self.sort_far_first() if ids is None or b in ids]
        self.note(f"Plan ({len(self.order)} bottle(s), farthest from the bin first):")
        if ids is None:
            self._bin_reach()
        for k, bid in enumerate(self.order, 1):
            it = self.mem.get(bid)
            pl = self.io.plan_for(it)
            self.plans[bid] = summarize_plan(pl, it, self.s)
            self.note(f" Bottle {k}: {bid} at {xyz_text(it['xyz'])}")
            for j, step in enumerate(self.plans[bid]["steps"], 1):
                self.note(f"    {j}. {step}")
        return self.plans

    # ---------- the demo / T1b: deal with bottles as they're found ----------
    def _head_pan_for(self, world_angle):
        """Head pan that looks along a fixed direction in the room, whatever the base has turned since the start."""
        yaw = self.io.pose()[2]
        pan = math.atan2(math.sin(world_angle - yaw), math.cos(world_angle - yaw))
        return max(math.radians(-230.0), min(math.radians(95.0), pan))

    def _no_bin_looks(self):
        return self._out_mode() and not self.s.get("look_into_bin_demo", False)

    def _check_bin(self, drive=True, reach=True):
        """Look into the bin with the head camera before picking anything up: how many are already in it."""
        if getattr(self, "bin_checked", False) or self.mem.bin() is None:
            return
        self.bin_checked = True
        if self._no_bin_looks():
            self.bin_start = int(self.s.get("user_inside") or 0)
            self.bin_frozen = True
            self.note(f"Not looking into the bin: {self.bin_start} already in it (your answer); it counts its own drops.")
            if reach:
                self._bin_reach()
            return
        b = self.mem.bin()
        d = 0.0
        if drive and hasattr(self.io, "drive_toward"):
            d = self.io.drive_toward(b["xyz"], self.s["bin_check_keep_m"], self.s["drive_up_max_m"])
            if d:
                self.note(f"Drove up {d:.2f} m to the bin to look down into it.")
        n = self.io.count_in_bin(b)
        before = len(self.bottles(("already_in_bin",)))
        if hasattr(self.io, "look_near"):        # where the bottles in the bin are
            self._look_and_take([o for o in self.io.look_near(b["xyz"], self.s["bin_radius_m"] + 0.10)
                                 if o[0] == "bottle"])
        located = len(self.bottles(("already_in_bin",)))
        if d and hasattr(self.io, "back_up"):
            self.io.back_up(d)
            self.note(f"Backed up {d:.2f} m again.")
        self.bin_start = max(n or 0, located)
        self.note(f"Checked the bin: {self.bin_start} pill bottle(s) in it"
                  + (f" (head camera count {n})" if n is not None and n != located else "") + ".")
        if located == before and located:
            for i, it in enumerate(self.bottles(("already_in_bin",)), 1):
                self.note(f"Pill bottle #{i} spotted in bin at: {xyz_text(it['xyz'])}")
        self.bin_frozen = True                  # in-bin bottles are counted: later sightings of them aren't new
        if reach:
            self._bin_reach()

    def _bin_reach(self):
        """Can the arm reach the bin from here (turning only)? Checked BEFORE picking anything up."""
        if getattr(self, "bin_ok", None) is not None or not hasattr(self.io, "bin_reach") or self.mem.bin() is None:
            return getattr(self, "bin_ok", True)
        ok, move_up, why = self.io.bin_reach(self.mem.bin())
        drive_max = float(self.s.get("drive_up_max_m", 0.0))
        if not ok and 0 < move_up <= drive_max:
            self.bin_ok = True
            self.note(f"The bin is {move_up:.2f} m beyond the arm: it will turn, drive up to it and replan when "
                      "it drops each bottle.")
            return True
        self.bin_ok = ok
        if ok:
            self.note("The arm can reach the bin from here (turning only).")
        else:
            self.note(f"The bin is OUT OF RANGE: it's {move_up:.2f} m beyond the arm (it drives up at most "
                      f"{drive_max:.2f} m)"
                      + (f" ({why})" if why and not move_up else "") + ". Not picking anything up: move the bin "
                      "closer (within about 0.6 m of the robot's center) and run it again.")
        return ok

    def _find_bin(self):
        if self.mem.bin() is not None:
            self._check_bin()
            return True
        self.note("Looking for the bin...")
        for a in self.sweep:
            self._look_and_take(self.io.look(self._head_pan_for(a)), quiet=True)
            if self.mem.bin() is not None:
                break
        b = self.mem.bin()
        self.note(f"Bin at {xyz_text(b['xyz'])}" if b else "No bin found: the bottles can't be put away.")
        self._check_bin()
        return b is not None

    def hunt(self):
        """Sweep. The moment a bottle is seen: look around it for others, then pick up those (farthest from the bin
        first), bin them, and carry on sweeping from there for the rest."""
        if self.s["check_floor"] and self.s["start_back_up_m"] > 0 and hasattr(self.io, "back_up"):
            self.io.back_up(self.s["start_back_up_m"])
            self.note(f"Backed up {self.s['start_back_up_m']:.2f} m first, in case a bottle is on the floor next to me.")
        start_yaw = self.io.pose()[2]
        self.sweep = [start_yaw + math.radians(p) for p in self.s["look_pans_deg"]]
        self.note(f"Looking for {self.want_out() if self._out_mode() else self.want_bottles} pill bottle(s)"
                  + (" outside the bin (bottles already in the bin don't count)..." if self._out_mode() else "..."))
        k = 0
        for a in self.sweep:
            if self.have_all():
                break
            pan = self._head_pan_for(a)
            new = self._look_and_take(self.io.look(pan))
            if not new:
                continue
            self.note("Checking the area around it for more bottles...")
            self._close_look(pan, new)
            if not self._find_bin():
                break
            group = [b for b in self.sort_far_first() if b not in self.done]
            self.plan_all(group)
            if not self._bin_reach():
                for bid in group:
                    self.done.add(bid)
                    self.mem.set_status(bid, "not_picked", why="the bin is out of range")
                continue
            for bid in group:
                if getattr(self, "stopped", False):
                    break
                self.done.add(bid)
                k += 1
                self._fetch_safe(self.mem.get(bid), k)
            if getattr(self, "stopped", False):
                break
            if not self.have_all():
                self.note(f"{self.out_found() if self._out_mode() else self.found_total()} of "
                          f"{self.want_out() if self._out_mode() else self.want_bottles} found; looking for the rest...")
        if not self.have_all() and not getattr(self, "stopped", False) \
                and not self.s["check_floor"]:
            self.note("Not checking the floor (you said no).")
        elif not self.have_all() and not getattr(self, "stopped", False):
            def grab_group(_pan, _new):
                nonlocal k
                if not self._find_bin():
                    return
                group = [b for b in self.sort_far_first() if b not in self.done]
                self.plan_all(group)
                if not self._bin_reach():
                    for bid in group:
                        self.done.add(bid)
                        self.mem.set_status(bid, "not_picked", why="the bin is out of range")
                    return
                for bid in group:
                    self.done.add(bid)
                    k += 1
                    self._fetch_safe(self.mem.get(bid), k)
            self._floor_pass(list(self.sweep), grab_group, world=True)
        if not self.have_all():
            self.note(f"Only found {self.out_found() if self._out_mode() else self.found_total()} of "
                      f"{self.want_out() if self._out_mode() else self.want_bottles} bottle(s) after the table and floor sweeps.")
        else:
            self.note(f"Found all {self.want_bottles} bottle(s).")
        self._find_bin()
        return self.counts()

    # ---------- 4. acting (T1b / the demo) ----------
    def act(self):
        b = self.mem.bin()
        if b is None:
            self.note("No bin: not picking anything up.")
            return
        if not self._bin_reach():
            for it in self.bottles(("seen",)):
                self.mem.set_status(it["id"], "not_picked", why="the bin is out of range")
            return
        k = 0
        while True:
            # re-sorted every time: a bottle that moved (and was found again) takes its new place in the order
            todo = [x for x in self.sort_far_first() if x not in self.done]
            if not todo or getattr(self, "stopped", False):
                break
            self.done.add(todo[0])
            k += 1
            self._fetch_safe(self.mem.get(todo[0]), k)

    def bin_in_the_way(self, robot_xy, bottle_xy):
        """Would the claw's path from the robot to the bottle (plus a little past it) pass over/into the bin?"""
        b = self.mem.bin()
        if b is None:
            return False
        bx, by = b["xyz"][0], b["xyz"][1]
        rx, ry = robot_xy
        dx, dy = bottle_xy[0] - rx, bottle_xy[1] - ry
        L = math.hypot(dx, dy) or 1e-6
        ux, uy = dx / L, dy / L
        t = max(0.2, min(L + 0.08, (bx - rx) * ux + (by - ry) * uy))      # claw travels from ~0.2 m out to past it
        px, py = rx + t * ux, ry + t * uy
        return math.hypot(bx - px, by - py) < self.s["bin_radius_m"] + self.s["bin_clear_m"]

    def avoid_bin(self, it):
        """The bin is in the claw's way: move round the bottle (same distance, a different angle) to a spot where
        it isn't, then the pick replans from there. True if the path is clear (now or after moving)."""
        if not hasattr(self.io, "go_to"):
            return True
        x, y, _ = self.io.pose()
        if not self.bin_in_the_way((x, y), it["xyz"]):
            return True
        bx, by = it["xyz"][0], it["xyz"][1]
        r = max(0.55, min(0.70, math.hypot(x - bx, y - by)))
        a0 = math.atan2(y - by, x - bx)
        for step in self.s["around_bin_steps_deg"]:
            a = a0 + math.radians(step)
            spot = (bx + r * math.cos(a), by + r * math.sin(a))
            if math.hypot(spot[0] - x, spot[1] - y) <= self.s["around_bin_max_move_m"] \
                    and not self.bin_in_the_way(spot, it["xyz"]) \
                    and math.hypot(spot[0] - self.mem.bin()["xyz"][0], spot[1] - self.mem.bin()["xyz"][1]) > 0.45:
                self.note(f"  the bin is in the claw's way to {it['id']}: moving round to come in from {step:+.0f} deg")
                self.io.go_to(spot, self.s["around_bin_max_move_m"])
                return True
        self.note(f"  the bin is in the claw's way to {it['id']} and there's no clear angle within reach")
        return False

    def _fetch_safe(self, it, k):
        """fetch(), but a failed move (the arm hit something it couldn't back off from) doesn't end the whole run:
        that bottle is marked and it carries on with the next (Dec 9: the run stopped mid-test)."""
        try:
            self.fetch(it, k)
        except Exception as e:
            if "cancel" in str(e).lower() or isinstance(e, KeyboardInterrupt):
                raise
            self.note(f"  {it['id']}: {e}. Skipping this one and carrying on.")
            self.mem.set_status(it["id"], "missed", why=str(e))

    def fetch(self, it, k):
        if not self.s["knocked_over"] and orientation_word(it.get("orientation")) == "knocked over":
            self.note(f"[{k}] {it['id']} at {xyz_text(it['xyz'])} is knocked over: leaving it (you said not to do "
                      "knocked-over bottles)")
            self.mem.set_status(it["id"], "not_picked", why="knocked over (you said to leave those)")
            return
        if not self.s["check_floor"] and self.on_floor(it):
            self.note(f"[{k}] {it['id']} at {xyz_text(it['xyz'])} is on the floor: leaving it (you said not to check "
                      "the floor)")
            self.mem.set_status(it["id"], "not_picked", why="on the floor (you said not to check the floor)")
            return
        self.note(f"[{k}] {it['id']} at {xyz_text(it['xyz'])}{orient_text(it, ' (', ')')}: picking it up")
        if not self.avoid_bin(it):
            self.mem.set_status(it["id"], "not_picked", why="the bin is in the way from every angle it can reach")
            return
        for round_ in range(self.s["replans"] + 1):
            others = [b["xyz"] for b in self.bottles() if b["id"] != it["id"]
                      and b.get("status") not in ("in_bin", "already_in_bin", "extra")]
            r = self.io.pick(dict(it, avoid=others), attempts=self.s["pick_tries"]) or {}
            status = r.get("status", "missed")
            self.hits += int(r.get("hits", 0) or 0)
            if round_ > 0 or int(r.get("attempts_used", 1) or 1) > 1 or r.get("hits"):
                it["replanned"] = True
            if r.get("orientation"):                       # the close-up look votes too; majority wins
                votes = it.setdefault("orient_votes", {})
                key = "upright" if r["orientation"] == "upright" else "lying"
                votes[key] = votes.get(key, 0) + 1
                it["orientation"] = max(votes, key=lambda k: (votes[k], k == "upright"))
            if status != "missing" or round_ == self.s["replans"]:
                break
            self.note(f"  {it['id']} isn't where it was; looking around for it")
            if not self.relocate(it):
                break
        grab = ("cap" if self.on_floor(it) else
                "drop_claw" if orientation_word(it.get("orientation")) == "knocked over" else "normal")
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
        ok = self.io.drop(self.mem.bin())
        if not ok:                                   # replan: find the bin again from here and try once more
            it["replanned"] = True
            self.note("  couldn't drop it; looking for the bin again and replanning the drop")
            for p in [math.radians(a) for a in self.s["look_pans_deg"]]:
                self._look_and_take(self.io.look(p), quiet=True)
            ok = self.io.drop(self.mem.bin())
        if not ok:
            self.mem.set_status(it["id"], "held", why="couldn't reach the bin to drop it")
            self.note(f"  {it['id']}: couldn't drop it in the bin. STOPPING: it's still in the claw. Take it out "
                      "by hand (open the claw from the Stretch app or with the runstop).")
            self.stopped = True
            return
        self.dropped += 1
        self.mem.set_status(it["id"], "in_bin")
        if self.s["check_each_drop"] and not self._no_bin_looks():
            n = self.io.count_in_bin(self.mem.bin())
            should = self.dropped + max(len(self.bottles(("already_in_bin",))), getattr(self, "bin_start", 0))
            ok = n is not None and n >= should
            it["seen_in_bin"] = ok
            self.note(f"  dropped in the bin; the head camera sees {'?' if n is None else n} in the bin "
                      f"(should be {should}){'' if ok else ' - NOT confirmed'}")
        else:
            self.note("  dropped in the bin")

    def _area_views(self, it):
        """Where to look for a bottle that isn't quite where it was: its last spot, then the floor right under it
        (knocked off the table), each with the head a little left and right. Backs up first if the spot is on the
        floor too close to the robot to see."""
        from .world import to_robot
        x, y, z = it["xyz"]
        floor = z < self.s["floor_below_m"]
        rel = to_robot(self.io.pose(), (x, y))
        if floor and math.hypot(*rel) < self.s["floor_see_min_m"] and hasattr(self.io, "back_up"):
            d = self.s["floor_see_min_m"] - math.hypot(*rel) + 0.05
            self.note(f"  it was on the floor {math.hypot(*rel):.2f} m from me: backing up {d:.2f} m to see it")
            self.io.back_up(d)
        spots = [(x, y, z)] + ([] if floor or not self.s["check_floor"] else [(x, y, 0.03)])
        return spots

    def relocate(self, it):
        """The bottle moved (missed grab, knocked over or off the table): search the AREA where it was last seen,
        nowhere else (Dec 9: it looked all over the room). Takes the nearest bottle there. True if found."""
        known = {b["id"] for b in self.bottles()}
        if hasattr(self.io, "look_near"):
            r = self.s["relocate_radius_m"]
            seen = []
            for spot in self._area_views(it):
                seen = [o for o in self.io.look_near(spot, r) if o[0] == "bottle"]
                if seen:
                    break
            x0, y0 = it["xyz"][0], it["xyz"][1]
            views = [sorted(seen, key=lambda o: math.hypot(o[1][0] - x0, o[1][1] - y0))]
        else:
            yaw0 = self.io.pose()[2]                     # room directions: the base may turn for the floor looks
            dirs = [(yaw0 + math.radians(p), None) for p in self.s["look_pans_deg"]] + \
                [(yaw0 + math.radians(p), self.s["floor_tilt"]) for p in self.s["look_pans_deg"]]
            views = (self.io.look(self._head_pan_for(a)) if t is None else self.io.look(self._head_pan_for(a), t)
                     for a, t in dirs)                 # one look at a time: stops at the first find
        for objs in views:
            for kind, xyz, extra in objs:
                if kind != "bottle" or self.in_bin(xyz, extra):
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
        self.note("  couldn't find it where it was (searched that area, the floor under it too)")
        self.mem.set_status(it["id"], "missing")
        return False

    # ---------- 5. the end ----------
    def final_check(self):
        b = self.mem.bin()
        if self._no_bin_looks():
            self.mem.bin_camera_count = None
            self.note(f"Final: {len(self.bottles(('in_bin',)))} dropped in the bin (+ {getattr(self, 'bin_start', 0)} "
                      f"already there); {self.want_out()} to get.")
            return None
        n = self.io.count_in_bin(b) if b is not None else None
        self.mem.bin_camera_count = n
        in_bin = len(self.bottles(("in_bin",)))
        before = max(len(self.bottles(("already_in_bin",))), getattr(self, "bin_start", 0))
        self.note(f"Final check: the head camera sees {'?' if n is None else n} bottle(s) in the bin; "
                  f"{in_bin} dropped in + {before} already there; {self.want_bottles} expected.")
        return n

    def report(self):
        s = self.counts()
        in_bin = self.bottles(("in_bin",))
        lines = ["===== DEMO REPORT =====",
                 f"Bottles: expected {self.want_bottles}, found {s['bottles_seen']} ({s['bottles_already_in_bin']} "
                 f"already in the bin), put in the bin {len(in_bin)}; head camera count {self.mem.bin_camera_count}"]
        never = self.want_bottles - s["bottles_seen"]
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
        in_bin = len(self.bottles(("in_bin",))) + len(self.bottles(("already_in_bin",)))
        cam = self.mem.bin_camera_count
        if self._out_mode() and self.want_bins:
            # demo: a pass = it binned every bottle that was OUT (bottles already in the bin don't count either way)
            dropped = len(self.bottles(("in_bin",)))
            if dropped >= self.want_out():
                if cam is not None and cam < dropped + int(self.s.get("user_inside") or 0):
                    self.note(f"(the head camera only counted {cam} in the bin; all {dropped} were dropped in, "
                              "probably stacked: counting the run as a success)")
                return "SUCCESS"
            return "NOT_FOUND" if not self.out_found() and self.want_out() else "MISS"
        if self.want_bins == 0:
            return "SUCCESS" if self.mem.bin() is None else "FALSE_POSITIVE"
        if in_bin >= self.want_bottles:
            # Every bottle was grabbed and dropped in. The head camera's bin count is only a cross-check: bottles
            # lying on top of each other in the bin get counted as one (Dec 10: 2 dropped in, camera saw 1, and a
            # good run was logged as a MISS).
            if cam is not None and cam < in_bin:
                self.note(f"(the head camera only counted {cam} in the bin, but all {in_bin} were dropped in: "
                          "they're probably stacked; counting the run as a success)")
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
    where = (words + (" on the floor" if floor else "")) if SHOW_ORIENTATION else \
        ("on the floor" if floor else "on the table")
    out = {"ok": bool(seq["ok"]), "grab": "", "turn_deg": 0.0, "move_up_m": 0.0, "back_up_m": 0.0,
           "orientation": words, "floor": floor}
    turns = sum(st["base_rotate"] for st in seq["steps"] if st["next_step"] == "rotate_base" and st["success"])
    out["turn_deg"] = round(math.degrees(turns), 1)
    final = seq["final"]
    out["steps"] = [f"It's {where}."]
    if seq["ok"]:
        out["grab"] = final.get("grab", "normal")
        out["steps"] += ([f"Turn the base {out['turn_deg']:+.0f} deg so the arm faces it."] if abs(out["turn_deg"]) >= 1
                         else ["No turn needed: the arm already faces it."])
        out["steps"] += [f"Lift to {final['lift']:.2f} m and reach the arm out {final['arm_grasp']:.2f} m.",
                         GRAB_TEXT[out["grab"]][0].upper() + GRAB_TEXT[out["grab"]][1:] + ".",
                         "Lift it and hold it up to the head camera to check it's in the claw.",
                         "Turn to the bin, drop it in, and look into the bin to check it's there."]
        out["steps"] += ["On the floor: no backing up needed."] if floor else []
        out["text"] = (f"{where}. Turn the base {out['turn_deg']:+.0f} deg, then {GRAB_TEXT[out['grab']]} "
                       f"(arm {final['arm_grasp']:.2f} m, lift {final['lift']:.2f} m)."
                       + (" No backing up needed." if floor else ""))
        return out
    out["grab"] = final.get("grab", "")
    how = f" When in reach: {GRAB_TEXT[out['grab']]}." if out["grab"] in GRAB_TEXT else ""
    if final.get("next_step") == "drive_base" and final.get("base_translate", 0.0) > 0:
        out["move_up_m"] = round(final["base_translate"], 2)
        if 0 < out["move_up_m"] <= float(s.get("drive_up_max_m", 0.0)):
            out["ok"] = True
            out["text"] = f"{where}. Just out of reach: it will drive up about {out['move_up_m']:.2f} m, then grab it.{how}"
            out["steps"] += [f"Just out of reach ({out['move_up_m']:.2f} m): turn to face it, drive up about "
                             f"{out['move_up_m'] + 0.03:.2f} m, look again and replan."] + \
                ([f"Then: {GRAB_TEXT[out['grab']]}."] if how else []) + \
                ["Lift it and hold it up to the head camera to check it's in the claw.",
                 "Turn to the bin, drop it in, and look into the bin to check it's there."]
            return out
        out["text"] = f"{where}. OUT OF RANGE: it would have moved up about {out['move_up_m']:.2f} m to grab it.{how}"
        out["steps"] += [f"OUT OF RANGE: it would have to move up about {out['move_up_m']:.2f} m to grab it "
                         f"(more than the {float(s.get('drive_up_max_m', 0.0)):.2f} m it may drive), so it's skipped."] + \
            ([f"Then: {GRAB_TEXT[out['grab']]}."] if how else [])
    elif final.get("next_step") == "drive_base" and final.get("base_translate", 0.0) < 0:
        out["back_up_m"] = round(-final["base_translate"], 2)
        out["text"] = f"{where}. TOO CLOSE: it would back up about {out['back_up_m']:.2f} m first.{how}"
        out["steps"] += [f"TOO CLOSE: it would back up about {out['back_up_m']:.2f} m first "
                         "(driving is off, so it's skipped)."] + ([f"Then: {GRAB_TEXT[out['grab']]}."] if how else [])
    else:
        out["text"] = f"{where}. NO PLAN: {seq['reason']}{how}"
        out["steps"] += [f"NO PLAN: {seq['reason']}"] + ([f"Then: {GRAB_TEXT[out['grab']]}."] if how else [])
    return out
