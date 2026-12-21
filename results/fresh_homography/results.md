| method | clips right | none | occluded | moved | removed | new | camera | look-alike | never saw it | per-frame macro-F1 | false alerts / min | mean delay (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rules | 9/16 | 1/2 | 2/4 | 1/2 | 2/2 | 1/2 | 1/2 | 1/2 | 7 | 0.836 | 0.89 | 0.60 |
| gru | 9/16 | 1/2 | 2/4 | 1/2 | 2/2 | 1/2 | 1/2 | 1/2 | 7 | 0.878 | 0.89 | 0.03 |

rules: clips right with no alert on any other object 7/16, per-frame macro-F1 on the labeled objects only 0.929
gru: clips right with no alert on any other object 7/16, per-frame macro-F1 on the labeled objects only 1.000
rules: seconds from pick-up to the first right report, mean (median): moved 0.40 (0.40), removed 3.45 (3.45); 2 changes reported before the set-down
gru: seconds from pick-up to the first right report, mean (median): moved 0.30 (0.30), removed 1.10 (1.10); 3 changes reported before the set-down
rules macro-F1 by test location: quad 1.00, woodroom 0.78
gru macro-F1 by test location: quad 1.00, woodroom 0.83
95% intervals from resampling clips (2000 resamples):
  rules: clips right [5.00, 13.00]; clips right, no other alert [3.00, 11.00]; macro-F1, all objects [0.68, 1.00]; macro-F1, labeled objects [0.86, 1.00]; false alerts per minute [0.00, 2.10]
  gru: clips right [5.00, 13.00]; clips right, no other alert [3.00, 11.00]; macro-F1, all objects [0.70, 1.00]; macro-F1, labeled objects [1.00, 1.00]; false alerts per minute [0.00, 2.10]
  rules - gru: clips right [0.00, 0.00]; clips right, no other alert [0.00, 0.00]; macro-F1, all objects [-0.12, 0.06]; macro-F1, labeled objects [-0.14, 0.00]; false alerts per minute [0.00, 0.00]
new objects: {'reported': 3, 'correct': 2, 'annotated': 3, 'precision': 0.6666666666666666, 'recall': 0.6666666666666666}
processing speed: 6.9 frames/s

| clip | kind | rules | GRU | alerts on other objects (rules / GRU) |
|---|---|---|---|---|
| quad_backpack_blocked_1 | occluded | never saw it | never saw it | 0 / 0 |
| quad_backpack_objblocked_1 | occluded | never saw it | never saw it | 0 / 0 |
| quad_backpack_removed_1 | removed | right | right | 0 / 0 |
| quad_book_added_1 | new | never saw it | never saw it | 0 / 0 |
| quad_bottle_moved_1 | moved | never saw it | never saw it | 0 / 0 |
| quad_bottle_still_1 | none | never saw it | never saw it | 0 / 0 |
| quad_camera_bump_1 | camera | never saw it | never saw it | 0 / 0 |
| quad_lookalike_1 | look-alike | never saw it | never saw it | 0 / 0 |
| woodroom_backpack_blocked_1 | occluded | right | right | 0 / 0 |
| woodroom_backpack_objblocked_1 | occluded | right | right | 0 / 0 |
| woodroom_backpack_removed_1 | removed | right | right | 0 / 0 |
| woodroom_book_added_1 | new | right | right | 0 / 0 |
| woodroom_bottle_moved_1 | moved | right | right | 1 / 1 |
| woodroom_bottle_still_1 | none | right | right | 0 / 0 |
| woodroom_camera_bump_1 | camera | right | right | 1 / 1 |
| woodroom_lookalike_1 | look-alike | right | right | 0 / 0 |
