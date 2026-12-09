# accuracy_node (runs on the LAPTOP): keeps the accuracy of every test and the outcome of every demo run.
#   reads   ~/stretch_test_results/<ID>.csv   (every tester and the demo log one row per trial there)
#   listens /pill_bottle/result (std_msgs/String, JSON) for results from anything else, and logs them the same way:
#             ros2 topic pub --once /pill_bottle/result std_msgs/String \
#               "data: '{\"test\": \"DEMO\", \"outcome\": \"SUCCESS\", \"condition\": \"3_table\", \"notes\": \"by eye\"}'"
#   out     /pill_bottle/accuracy (std_msgs/String, JSON: per test n, successes, rate, last outcome)
#           ~/stretch_test_results/accuracy.md   table you can paste into the report (rewritten on every change)
#           prints the table on the terminal whenever a result comes in
# Only SUCCESS counts as a pass. Something left out ON PURPOSE (no bin / no bottle) that the robot correctly says
# isn't there is logged as SUCCESS by the testers, so it counts toward accuracy.
#   ros2 run pill_bottle_nodes accuracy_node
import csv
import glob
import json
import os
import time
from collections import Counter, defaultdict
from datetime import datetime

RESULTS_DIR = os.environ.get("STRETCH_TEST_RESULTS", os.path.expanduser("~/stretch_test_results"))
FIELDS = ["timestamp", "session_id", "test_id", "test_name", "trial", "condition", "outcome", "success",
          "duration_s", "metrics", "notes", "git_commit"]
OUTCOMES = ["SUCCESS", "MISS", "NOT_FOUND", "NO_PLAN", "COLLISION", "DROP", "TIMEOUT", "FALSE_POSITIVE", "ERROR"]
DEMO_IDS = ("DEMO", "T15")


def load(results_dir=RESULTS_DIR):
    """{test_id: [rows]} from every CSV."""
    out = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "*.csv"))):
        try:
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))
        except Exception:
            continue
        if rows:
            out[os.path.splitext(os.path.basename(path))[0]] = rows
    return out


def summary(data):
    """{test_id: {name, n, successes, rate, outcomes, last, by_condition}}"""
    out = {}
    for tid, rows in data.items():
        n = len(rows)
        s = sum(1 for r in rows if r.get("outcome") == "SUCCESS")
        cond = defaultdict(lambda: [0, 0])
        for r in rows:
            c = cond[r.get("condition") or "(none)"]
            c[0] += r.get("outcome") == "SUCCESS"
            c[1] += 1
        out[tid] = {"name": rows[-1].get("test_name", ""), "n": n, "successes": s, "rate": round(s / n, 3) if n else 0.0,
                    "outcomes": dict(Counter(r.get("outcome") for r in rows)), "last": rows[-1].get("outcome"),
                    "last_time": rows[-1].get("timestamp"), "by_condition": {k: v for k, v in cond.items()}}
    return out


def table(summ, data=None):
    lines = ["| Test | What | Success | Accuracy | Outcomes | Last |", "|---|---|---|---|---|---|"]
    for tid in sorted(summ):
        x = summ[tid]
        oc = ", ".join(f"{k} {v}" for k, v in sorted(x["outcomes"].items(), key=lambda kv: -kv[1]))
        lines.append(f"| {tid} | {x['name']} | {x['successes']}/{x['n']} | {x['rate']:.0%} | {oc} | {x['last']} |")
    demos = [(tid, r) for tid in DEMO_IDS for r in (data or {}).get(tid, [])]
    if demos:
        lines += ["", "Demo runs:", "", "| When | Run | Condition | Outcome | Details |", "|---|---|---|---|---|"]
        for tid, r in sorted(demos, key=lambda x: x[1].get("timestamp", "")):
            lines.append(f"| {r.get('timestamp')} | {tid} #{r.get('trial')} | {r.get('condition')} | {r.get('outcome')} "
                         f"| {r.get('metrics')} |")
    return "\n".join(lines)


def append(test_id, outcome, condition="", metrics=None, notes="", name="", results_dir=RESULTS_DIR):
    """Log one result in the same CSV format as testing/test_logger.py."""
    outcome = str(outcome).upper()
    if outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of {OUTCOMES}")
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"{test_id}.csv")
    new = not os.path.exists(path)
    trial = 1
    if not new:
        with open(path, newline="") as f:
            trial = sum(1 for _ in csv.DictReader(f)) + 1
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "session_id": "topic", "test_id": test_id,
           "test_name": name, "trial": trial, "condition": condition, "outcome": outcome,
           "success": int(outcome == "SUCCESS"), "duration_s": "", "metrics": json.dumps(metrics or {}),
           "notes": notes, "git_commit": ""}
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def main():
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String

    class AccuracyNode(Node):
        def __init__(self):
            super().__init__("accuracy_node")
            self.declare_parameter("results_dir", RESULTS_DIR)
            self.declare_parameter("poll_s", 3.0)
            self.dir = os.path.expanduser(self.get_parameter("results_dir").value)
            self.pub = self.create_publisher(String, "/pill_bottle/accuracy", 10)
            self.create_subscription(String, "/pill_bottle/result", self.on_result, 10)
            self.stamp = None
            self.create_timer(float(self.get_parameter("poll_s").value), self.check)
            self.get_logger().info(f"accuracy_node: watching {self.dir}")
            self.check(force=True)

        def on_result(self, msg):
            try:
                d = json.loads(msg.data)
                append(d["test"], d["outcome"], d.get("condition", ""), d.get("metrics"), d.get("notes", ""),
                       d.get("name", ""), self.dir)
            except Exception as e:
                self.get_logger().error(f"bad /pill_bottle/result ({e}): {msg.data}")
            self.check()

        def check(self, force=False):
            files = glob.glob(os.path.join(self.dir, "*.csv"))
            stamp = tuple(sorted((f, os.path.getmtime(f)) for f in files))
            if stamp == self.stamp and not force:
                return
            self.stamp = stamp
            data = load(self.dir)
            summ = summary(data)
            text = table(summ, data)
            os.makedirs(self.dir, exist_ok=True)
            with open(os.path.join(self.dir, "accuracy.md"), "w") as f:
                f.write(f"# Test accuracy ({time.strftime('%Y-%m-%d %H:%M')})\n\n{text}\n")
            m = String()
            m.data = json.dumps(summ)
            self.pub.publish(m)
            print("\n" + text, flush=True)

    rclpy.init()
    node = AccuracyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
