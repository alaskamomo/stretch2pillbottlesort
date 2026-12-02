# T0: Results tracking: log every trial, summarize success rates (setup, runs alongside every test)

## What this test does
Every other ticket's numbers come from here, so it is checked first and kept open for the stats.
1. Each tester logs one row per trial to its own CSV in `~/stretch_test_results/` (change with
   `STRETCH_TEST_RESULTS`): test ID, condition, outcome (SUCCESS / MISS / NOT_FOUND / NO_PLAN / COLLISION / DROP /
   FALSE_POSITIVE / TIMEOUT / ERROR), metrics, notes, git commit, session ID, time.
2. A crash mid-trial is logged as ERROR; a trial with no outcome is logged as ERROR (never lost).
3. Tests judged by eye: log by hand with `python3 testing/run_manual_test.py <ID>` (keys: s SUCCESS, m MISS,
   n NOT_FOUND, d DROP, t TIMEOUT, f FALSE_POSITIVE, e ERROR, q quit) or
   `python3 testing/test_logger.py T1b --outcome COLLISION --condition upright_floor --notes "..."`.
4. Stats: `python3 testing/summarize_results.py` prints, per test and per condition, the success rate, the
   95 % lower bound (how low the real rate could be with this few trials), the target from the ticket, and the
   metric averages.
   - `--test T2` one test, `--session latest` the last run only, `--commit a1b2c3d` one code version
   - `--markdown` gives a table to paste into the GitHub issue

Check it works: log 3 trials by hand, then run the summary:
```bash
cd ~/stretch2pillbottlesort/testing
python3 test_logger.py T0 --outcome SUCCESS --condition check
python3 test_logger.py T0 --outcome MISS --condition check
python3 test_logger.py T0 --outcome ERROR --condition check --notes "logger check"
python3 summarize_results.py --test T0
```
Expected: 3 trials, 1 success (33 %).

## Accepted results
- [ ] Hand-logged trials show up in the summary with the right counts and rate
- [ ] An auto tester run (e.g. T3) adds rows with its metrics and pictures
- [ ] `--session latest` and `--markdown` work; the markdown table is posted on each ticket after a test day
- [ ] Every ticket has a target in `TARGETS` (summarize_results.py)

## Possible issues
- The existing programs still log under their old IDs (T6 → T3, T11 → T2, T13 → T18, T19a → T1a, T19b → T1b):
  read those rows as the new ticket until the testers are renamed
- Clock on the robot is wrong after a power cycle without internet, so session IDs are out of order
- Results are saved on the machine the tester ran on (robot or laptop). Copy `~/stretch_test_results/` from both
  before summarizing; `grasp_server`'s `~/pill_tests/grasp_log.jsonl` is always on the robot
- Few trials (3–5) give a wide range; the lower bound shows when a pass rate isn't trustworthy yet
