| method | clips right | none | occluded | moved | removed | new | camera | look-alike | never saw it | per-frame macro-F1 | false alerts / min | mean delay (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rules | 37/46 | 7/8 | 6/9 | 9/10 | 9/9 | 4/6 | 1/2 | 1/2 | 8 | 0.903 | 1.54 | 0.54 |
| gru | 36/46 | 7/8 | 5/9 | 9/10 | 9/9 | 4/6 | 1/2 | 1/2 | 8 | 0.823 | 5.18 | 0.50 |

rules: clips right with no alert on any other object 31/46, per-frame macro-F1 on the labeled objects only 0.959
gru: clips right with no alert on any other object 27/46, per-frame macro-F1 on the labeled objects only 0.939
rules: seconds from pick-up to the first right report, mean (median): moved 1.90 (1.80), removed 3.77 (3.50); 10 changes reported before the set-down
gru: seconds from pick-up to the first right report, mean (median): moved 1.49 (1.50), removed 3.02 (2.60); 13 changes reported before the set-down
rules macro-F1 by test location: courtyard 0.96, library 0.89, lounge 0.98, quad 0.86, woodroom 0.77
gru macro-F1 by test location: courtyard 0.88, library 0.73, lounge 1.00, quad 0.78, woodroom 0.72
95% intervals from resampling clips (2000 resamples):
  rules: clips right [32.00, 42.00]; clips right, no other alert [24.00, 37.00]; macro-F1, all objects [0.84, 0.95]; macro-F1, labeled objects [0.93, 0.98]; false alerts per minute [0.60, 2.58]
  gru: clips right [30.00, 41.00]; clips right, no other alert [20.00, 33.00]; macro-F1, all objects [0.72, 0.90]; macro-F1, labeled objects [0.85, 0.99]; false alerts per minute [1.40, 10.27]
  rules - gru: clips right [0.00, 3.00]; clips right, no other alert [1.00, 8.00]; macro-F1, all objects [0.01, 0.17]; macro-F1, labeled objects [-0.02, 0.10]; false alerts per minute [-7.93, -0.45]
new objects: {'reported': 14, 'correct': 5, 'annotated': 7, 'precision': 0.35714285714285715, 'recall': 0.7142857142857143}
processing speed: 6.6 frames/s
