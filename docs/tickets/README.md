# Tickets (Dec 1 2026)

T0 (results tracking) + 9 tests: 4 component, 4 integration, 1 demo. Run them in this order.

| Type | Ticket | What it checks |
|---|---|---|
| Setup | T0 | Every trial logged; success rates and stats per test (stays open) |
| Component | T3 | How far it sees the bottle, distance accuracy |
| Component | T2 | Every bottle and the bin, bottles in / outside the bin |
| Component | T1a | Orientation, grab choice and the whole plan (bin included), head only |
| Component | T16 | Reading the label at the head camera |
| Integration | T1b | Drive, grab for the orientation, check at the head camera, put back |
| Integration | T18 | Remember bottles / bin / obstacles, go around, replan |
| Integration | T12 | Find the bin, drop the bottle in, count |
| Integration | T9 | One bottle, start to finish |
| Demo | T15 | Full run with 2 bottles |

Before any robot test: the head camera stays connected.

## Closed / merged
| Old | Now |
|---|---|
| T3a live distance, T6 detection range | T3 |
| T3b watch while moving, T3c remember after moving | T18 |
| T3d grip | T1b |
| T4 "nothing there" recovery | removed (the "bottle removed mid-drive" case is in T18) |
| T7 start positions / replanning | T18 |
| T8 claw vs head camera | closed: head camera chosen; label reading is T16 |
| T9 movement + gripper | pick part → T1b; T9 is now one bottle start to finish |
| T10 run recorder | part of T15 |
| T11 bin detection | T2 |
| T13 obstacles | T18 |
| T14 shake / empty check | dropped (stretch goal) |
| T17 orientation model | single bottle → T1a, bottles in the bin → T2 |
| T19a / T19b orientation grasp | T1a / T1b |

Results from the existing programs are still logged under their old IDs (T6, T11, T13, T19a, T19b …) until the
testers are renamed.
