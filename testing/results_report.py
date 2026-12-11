#!/usr/bin/env python3
"""
results_report.py - the results in the format we report them in.

    python3 results_report.py                 # Demo (T1b) and T2, every run logged with these numbers
    python3 results_report.py --test DEMO     # just the demo
    python3 results_report.py --test T2       # just T2
    python3 results_report.py --since 2026-12-10   # only runs from that day on

Reads ~/stretch_test_results/DEMO.csv and T2.csv (written by `run_laptop.sh demo` / `t1b` / `t2`). Only runs that
logged the report numbers count (from the Dec 9 update on); older rows are skipped.
"""

import argparse
import csv
import json
import os

from test_logger import RESULTS_DIR

GOAL = 0.90
TITLES = {"DEMO": "Demo (T1b)", "T2": "T2 (count the bottles and the bin)"}


def load(test_id, since=None):
    path = os.path.join(RESULTS_DIR, f"{test_id}.csv")
    if not os.path.exists(path):
        return []
    runs = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                m = json.loads(row.get("metrics") or "{}")
            except ValueError:
                continue
            if m.get("report_v") != 1 or (since and row.get("timestamp", "") < since):
                continue
            runs.append((row.get("outcome", ""), m))
    return runs


def pct(a, b):
    return f"{a}/{b} ({100.0 * a / b:.0f}%)" if b else "n/a (none)"


def report(test_id, runs):
    s = lambda k: sum(int(m.get(k, 0) or 0) for _, m in runs)
    n = len(runs)
    # demo: every bottle dropped in the bin = a pass, even if the head camera's bin count came out low (stacked
    # bottles) or it bumped the table (Dec 10). This also fixes runs logged as MISS for that reason.
    def binned_all(m):                    # every bottle that was OUT got dropped in (in-bin ones don't count)
        want = int(m.get("bottles_expected", m.get("expected_bottles", 0)) or 0) - int(m.get("in_bin_expected", 0) or 0)
        return want > 0 and int(m.get("in_bin", 0) or 0) >= want
    passes = sum(1 for o, m in runs if o == "SUCCESS" or (test_id == "DEMO" and binned_all(m)))
    seen = sum(min(int(m["seen_bottles"]), int(m["expected_bottles"])) for _, m in runs)
    bin_ok = sum(1 for _, m in runs if int(m["bin_seen_n"]) == min(int(m["expected_bins"]), 1))
    with_bin = [m for _, m in runs if int(m["expected_bins"])]
    in_bin_ok = sum(1 for m in with_bin if int(m["in_bin_seen_n"]) == int(m["in_bin_expected_n"]))
    up_ok = sum(min(int(m["called_upright"]), int(m["true_upright"])) for _, m in runs)
    kn_ok = sum(min(int(m["called_knocked"]), int(m["true_knocked"])) for _, m in runs)
    lines = [
        TITLES.get(test_id, test_id),
        f"Success Rate Goal: {GOAL * 100:.0f}%",
        f"Passes: {passes}  Fails: {n - passes}",
        f"Success Rate of {n} Runs: {pct(passes, n)}",
        "",
        f"Pill Bottle Spotting Accuracy: {pct(seen, s('expected_bottles'))}",
        f"Bin Spotting Accuracy: {pct(bin_ok, n)}",
        f"Pill Bottles In Bin Accuracy: {pct(in_bin_ok, len(with_bin))}",
        f"# of Potential Hallucinations (Extra Pill Bottles or Bins from set amount): "
        f"{s('extra_bottles_n') + s('false_bin')}",
        f"Orientation Guessing: {pct(up_ok + kn_ok, s('true_upright') + s('true_knocked'))}",
        f"  Up Right: {pct(up_ok, s('true_upright'))}",
        f"  Knocked Over: {pct(kn_ok, s('true_knocked'))}",
    ]
    if test_id == "DEMO":
        lines += [
            "",
            f"Table bumps (it backed off and kept going; NOT counted as a fail): {s('hits')}",
            "",
            "Errors (why it failed):",
            f"  Lost Pill Bottle Too Many Times: {s('lost')}",
            f"  Grip (Issues w/Confidence): {s('grip_fail')}",
            "",
            f"# of Original Plan Working: {s('first_plan_ok')}",
            f"# of Replans Success: {s('replan_ok')}",
        ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", choices=["DEMO", "T2"], help="one test (default: both)")
    ap.add_argument("--since", help="only runs on/after this date, e.g. 2026-12-10")
    a = ap.parse_args()
    for t in ([a.test] if a.test else ["DEMO", "T2"]):
        runs = load(t, a.since)
        print(report(t, runs) if runs else f"{TITLES[t]}\n(no runs logged with the report numbers yet)")
        print()


if __name__ == "__main__":
    main()
