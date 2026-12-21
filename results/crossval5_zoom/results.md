| method | clips right | none | occluded | moved | removed | new | camera | look-alike | never saw it | per-frame macro-F1 | false alerts / min | mean delay (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rules | 44/46 | 8/8 | 8/9 | 10/10 | 9/9 | 5/6 | 2/2 | 2/2 | 1 | 0.877 | 0.58 | 0.58 |
| gru | 44/46 | 8/8 | 8/9 | 10/10 | 9/9 | 5/6 | 2/2 | 2/2 | 1 | 0.854 | 0.77 | 0.14 |

rules: clips right with no alert on any other object 35/46, per-frame macro-F1 on the labeled objects only 0.951
gru: clips right with no alert on any other object 32/46, per-frame macro-F1 on the labeled objects only 0.974
rules: seconds from pick-up to the first right report, mean (median): moved 1.92 (1.80), removed 3.83 (3.50); 11 changes reported before the set-down
gru: seconds from pick-up to the first right report, mean (median): moved 1.54 (1.30), removed 1.95 (1.90); 16 changes reported before the set-down
rules macro-F1 by test location: courtyard 0.90, library 0.92, lounge 0.85, quad 0.89, woodroom 0.78
gru macro-F1 by test location: courtyard 0.87, library 0.93, lounge 0.77, quad 0.85, woodroom 0.86
95% intervals from resampling clips (2000 resamples):
  rules: clips right [41.00, 46.00]; clips right, no other alert [29.00, 40.00]; macro-F1, all objects [0.80, 0.93]; macro-F1, labeled objects [0.91, 0.97]; false alerts per minute [0.00, 1.31]
  gru: clips right [41.00, 46.00]; clips right, no other alert [26.00, 38.00]; macro-F1, all objects [0.77, 0.92]; macro-F1, labeled objects [0.93, 1.00]; false alerts per minute [0.00, 1.81]
  rules - gru: clips right [0.00, 0.00]; clips right, no other alert [0.00, 6.02]; macro-F1, all objects [-0.01, 0.05]; macro-F1, labeled objects [-0.04, -0.00]; false alerts per minute [-0.68, 0.00]
new objects: {'reported': 17, 'correct': 6, 'annotated': 7, 'precision': 0.35294117647058826, 'recall': 0.8571428571428571}
processing speed: 4.8 frames/s
