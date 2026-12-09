# check_camera (run ON THE ROBOT before any test, with robot.launch.py stopped):
#   1. Is the head D435i on USB?
#   2. Start it the way robot.launch.py does (head_camera.launch.py, light) and watch color + aligned depth.
#   3. Throttle: try Prof. Martinson's synchronized_throttle_node first; if it crashes or publishes nothing on
#      /camera_throttled/..., try our C++ rgbd_throttle (pill_bottle_cpp, if built), then ours in Python
#      (camera_throttle). Saves the one that worked to ~/.config/pill_bottle/throttle,
#      which robot.launch.py (throttle:=auto, the default) then uses.
#   4. Is the camera still on USB afterwards?
# Prints PASS or FAIL for each part, with what to do.
#   ros2 run pill_bottle_nodes check_camera                    # 60 s camera watch + throttle test
#   ros2 run pill_bottle_nodes check_camera --seconds 180
#   ros2 run pill_bottle_nodes check_camera --running          # robot.launch.py already running: just watch topics
import argparse
import os
import signal
import subprocess
import sys
import time

from . import topics

D435I = "8086:0b3a"
CHOICE_FILE = os.path.expanduser("~/.config/pill_bottle/throttle")
LOG_DIR = os.path.expanduser("~/pill_tests/check_camera")
FIX_USB = ("  1. Charger in SQUARE mode while the robot is on; check the battery.\n"
           "  2. Shut down, reseat the head camera USB cable at both ends, power on, run this again.\n"
           "  3. Still failing: try head_camera:=low, or replay a recorded bag on the laptop (README).")


# ---------- pure helpers (unit tested) ----------
def biggest_gap(ts):
    return max((b - a for a, b in zip(ts, ts[1:])), default=0.0)


def stream_problems(ts, seconds, name, max_gap=2.0):
    """What's wrong with a stream of receive times watched for `seconds` (empty list = fine)."""
    if not ts:
        return [f"no {name} frames at all"]
    out = []
    span = ts[-1] - ts[0]
    if span < seconds * 0.85:
        out.append(f"{name} stopped after {span:.0f} s of {seconds:.0f}")
    if biggest_gap(ts) > max_gap:
        out.append(f"{name} had a {biggest_gap(ts):.1f} s gap (a drop-out)")
    return out


def throttle_ok(got, need=2):
    """got = {'color': [...], 'depth': [...], 'info': [...]} from a throttle trial."""
    return all(len(got.get(k, [])) >= need for k in ("color", "depth", "info"))


def rate(ts):
    return (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 and ts[-1] > ts[0] else 0.0


# ---------- processes ----------
def on_usb():
    return D435I in subprocess.run(["lsusb"], capture_output=True, text=True).stdout


def start(cmd, name):
    os.makedirs(LOG_DIR, exist_ok=True)
    log = os.path.join(LOG_DIR, f"{name}.log")
    proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    return proc, log


def stop(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=10)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass


def tail(path, n=6):
    try:
        with open(path) as f:
            return "".join(f.readlines()[-n:]).rstrip()
    except OSError:
        return ""


def package_has(pkg, exe):
    r = subprocess.run(["ros2", "pkg", "executables", pkg], capture_output=True, text=True)
    return r.returncode == 0 and f"{pkg} {exe}" in r.stdout


# ---------- watching topics ----------
class Watcher:
    def __init__(self):
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image
        rclpy.init()
        self.rclpy = rclpy
        self.node = rclpy.create_node("check_camera")
        self.ts = {k: [] for k in ("raw_color", "raw_depth", "color", "depth", "info")}
        self.size = None
        subs = {"raw_color": (Image, topics.RAW_HEAD_COLOR), "raw_depth": (Image, topics.RAW_HEAD_DEPTH),
                "color": (Image, topics.HEAD_COLOR), "depth": (Image, topics.HEAD_DEPTH),
                "info": (CameraInfo, topics.HEAD_INFO)}
        for key, (typ, topic) in subs.items():
            self.node.create_subscription(typ, topic, lambda m, k=key: self._got(k, m), qos_profile_sensor_data)

    def _got(self, key, msg):
        self.ts[key].append(time.time())
        if key == "raw_color":
            self.size = (msg.width, msg.height)

    def watch(self, keys, seconds, wait_first=0.0, alive=None, progress=False):
        """Spin for `seconds` after the first message on keys[0] (waiting up to wait_first for it). Returns
        {key: receive times in the window}. Stops early if alive() turns False."""
        for k in keys:
            self.ts[k] = []
        t0 = time.time()
        first = None
        last_note = 0
        while True:
            self.rclpy.spin_once(self.node, timeout_sec=0.2)
            now = time.time()
            if alive is not None and not alive():
                break
            if first is None:
                if self.ts[keys[0]]:
                    first = self.ts[keys[0]][0]
                elif now - t0 > wait_first:
                    break
            elif now - first >= seconds:
                break
            if progress and first is not None and now - last_note >= 15:
                last_note = now
                print(f"     {now - first:.0f} s: {len(self.ts[keys[0]])} frames", flush=True)
        return {k: list(self.ts[k]) for k in keys}

    def close(self):
        self.node.destroy_node()
        self.rclpy.shutdown()


def try_throttle(w, label, cmd, seconds=12.0):
    print(f"   trying {label} ...")
    proc, log = start(cmd, f"throttle_{label}")
    try:
        got = w.watch(["color", "depth", "info"], seconds, wait_first=15.0, alive=lambda: proc.poll() is None)
        crashed = proc.poll() is not None
    finally:
        stop(proc)
    if crashed:
        return False, f"{label} crashed: {tail(log, 3) or 'see ' + log}"
    if not throttle_ok(got):
        n = {k: len(v) for k, v in got.items()}
        return False, f"{label} ran but published too little on {topics.HEAD_NS}/... ({n}); log {log}"
    return True, f"{label} works: {rate(got['color']):.1f} sets/s on {topics.HEAD_NS}/..."


PROF_REMAP = [("/camera/depth/image_rect_raw", topics.RAW_HEAD_DEPTH),
              ("/camera/depth/camera_info", "/camera/aligned_depth_to_color/camera_info"),
              ("/camera_throttled/depth/image_rect_raw", topics.HEAD_DEPTH),
              ("/camera_throttled/depth/camera_info", f"{topics.HEAD_NS}/aligned_depth_to_color/camera_info")]


def prof_args(rate_hz=2.0):
    """The prof's node reads/writes /.../depth/...; remap it to the aligned depth (same as robot.launch.py)."""
    out = ["--ros-args"]
    for a, b in PROF_REMAP:
        out += ["-r", f"{a}:={b}"]
    return out + ["-p", f"rate_hz:={rate_hz}"]


def save_choice(choice):
    os.makedirs(os.path.dirname(CHOICE_FILE), exist_ok=True)
    with open(CHOICE_FILE, "w") as f:
        f.write(choice + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Head camera + camera throttle pre-flight check (run on the robot).")
    ap.add_argument("--seconds", type=float, default=60.0, help="how long to watch the camera (default 60)")
    ap.add_argument("--running", action="store_true", help="robot.launch.py is already running: only watch topics")
    ap.add_argument("--skip-throttle", action="store_true", help="only check the camera")
    ap.add_argument("--head-camera", default="light", help="light | low | high (same as robot.launch.py)")
    a = ap.parse_args(argv)
    results = []

    print("1. Head camera on USB?")
    if not on_usb():
        print(f"FAIL: the D435i ({D435I}) isn't on USB at all, so no software can use it.\n{FIX_USB}")
        return 1
    print("   yes")

    cam = None
    if not a.running:
        print(f"2. Starting the head camera ({a.head_camera}) ...")
        cam, cam_log = start(["ros2", "launch", "pill_bottle_nodes", "head_camera.launch.py",
                              f"head_camera:={a.head_camera}"], "head_camera")
    w = Watcher()
    try:
        print(f"   watching color + aligned depth for {a.seconds:.0f} s")
        got = w.watch(["raw_color", "raw_depth"], a.seconds, wait_first=25.0, progress=True)
        cam_problems = (stream_problems(got["raw_color"], a.seconds, "color")
                        + stream_problems(got["raw_depth"], a.seconds, "depth"))
        if got["raw_color"]:
            print(f"   color {rate(got['raw_color']):.1f}/s {w.size}, biggest gap {biggest_gap(got['raw_color']):.2f} s;"
                  f" depth {len(got['raw_depth'])} frames")
        results.append(("head camera", not cam_problems, "; ".join(cam_problems) or "steady"))

        if a.running:
            print("3. Throttled topics (whatever robot.launch.py started)")
            got = w.watch(["color", "depth", "info"], 10.0, wait_first=5.0)
            ok = throttle_ok(got)
            results.append(("camera throttle", ok, f"{rate(got['color']):.1f} sets/s" if ok
                            else f"nothing on {topics.HEAD_NS}/... (is a throttle running?)"))
        elif not a.skip_throttle and not cam_problems:
            print("3. Camera throttle")
            choice, notes = None, []
            if package_has("synchronized_throttle", "synchronized_throttle_node"):
                ok, note = try_throttle(w, "prof", ["ros2", "run", "synchronized_throttle",
                                                    "synchronized_throttle_node"] + prof_args())
                notes.append(note)
                choice = "prof" if ok else None
            else:
                notes.append("prof's synchronized_throttle isn't installed")
            if choice is None and package_has("pill_bottle_cpp", "rgbd_throttle"):
                ok, note = try_throttle(w, "cpp", ["ros2", "run", "pill_bottle_cpp", "rgbd_throttle"])
                notes.append(note)
                choice = "cpp" if ok else None
            if choice is None:
                ok, note = try_throttle(w, "ours", ["ros2", "run", "pill_bottle_nodes", "camera_throttle"])
                notes.append(note)
                choice = "ours" if ok else None
            for n in notes:
                print(f"   {n}")
            if choice:
                save_choice(choice)
                results.append(("camera throttle", True, f"using {choice} (saved; robot.launch.py picks it up)"))
            else:
                results.append(("camera throttle", False, "neither throttle published; see the logs in " + LOG_DIR))
    finally:
        w.close()
        stop(cam)

    time.sleep(1.0)
    still = on_usb()
    results.append(("camera still on USB", still, "yes" if still else "fell off USB during the check"))

    print("\nRESULTS")
    for name, ok, note in results:
        print(f"   {'PASS' if ok else 'FAIL'}  {name}: {note}")
    if all(ok for _, ok, _ in results):
        print("PASS: start robot.launch.py (or scripts/run_robot.sh).")
        return 0
    if not results[0][1] or not still:
        print(FIX_USB)
        if cam is not None:
            print(f"   Camera driver log: {cam_log}")
    return 1


def entry():
    sys.exit(main())


if __name__ == "__main__":
    entry()
