# Remembering Changes in a Scene from Video

CPSC 4800/5800 Introduction to Computer Vision, Fall 2026. Murad Abdukholikov and Alláh-u-Abhá Rodrigues.

An object detector can tell you there's a backpack in the frame. What it can't tell you is that the same
backpack was next to the chair a minute ago. Every frame is brand new to it.

So we built a camera that remembers. It watches a scene, saves every object it sees, and tells you when one
moves, disappears, or shows up for the first time. The key idea is that it keeps where each object started
separately from where it is now, so it can literally show you "it was here, now it's there."

![Our lounge clip after the bottle was moved: a faded ghost of the bottle stays where it was, an arrow points to where it is now, and the memory panel on the right lists it as moved](docs/real_demo_frame.jpg)

*One of our 30 recorded clips (the lounge, 1080p phone video). Someone walks in and moves the bottle across
the table. The GRU calls it moved at 8.7 s, while the person is still at the table.*

We recorded 30 clips in 3 places on campus and tested every place with models that never saw it. With a
detector fine-tuned on our own objects and a check for people standing in front of things, the rules get
28 of the 30 clips right and the GRU 27. Full numbers are in [Results](#results-on-our-30-clips), including
everything that didn't work along the way.

![Someone standing in front of the backpack: it's been hidden for 3.7 seconds and is still listed as unchanged, because a person is standing in its spot](docs/blocked_not_gone.jpg)

*The hard case: you're sitting right in front of the backpack. It hasn't been seen for 3.7 s, but a person is
standing in its spot, so it's blocked, not gone. No alert.*

## For grading: run this first

Python 3.12, from inside this folder. Every command below was run on a fresh copy before submitting.

```bash
pip install -r requirements.txt
```

```bash
python -m pytest -q
```

That should end with `38 passed`. The tests use a fake detector, so they download nothing.

```bash
python scripts/make_synthetic_clips.py
```

```bash
python scripts/run_demo.py --video data/synthetic/videos/demo_scene.mp4
```

The demo should print `moved` around 6.4 s, `new object` around 9.9 s, and `not visible` around 14.4 s, and
write `outputs/demo/annotated.mp4` and `outputs/demo/summary.png`. The first run downloads the pretrained
detector (74 MB) and ResNet18 (45 MB) from PyTorch.

Three of our real clips and the fine-tuned detector are in the submission zip (`sample_clips/`,
`models/detector_all_locations.pt`; they're too big for git):

```bash
python scripts/run_demo.py --video sample_clips/courtyard_backpack_blocked_1.MOV --detector-checkpoint models/detector_all_locations.pt --out-dir outputs/demo_blocked
```

Someone sits in front of the backpack for about 7 seconds and nothing gets reported, which is right. The
other two are `sample_clips/lounge_bottle_still_1.MOV` (bottle moved) and
`sample_clips/library_backpack_removed_1.MOV` (backpack taken). Without a GPU the demo is slower (about
1.2 s a frame on an M1 Max CPU) but works the same. These two models trained on all 30 clips, these three
included, so this shows the system working, not a held-out test.

To get the report's main table (Table 4) back from the object sequences and GRUs we saved for each fold, no
videos needed, in under a minute:

```bash
python scripts/crossval.py --fold-sequences courtyard=results/sequences/courtyard library=results/sequences/library lounge=results/sequences/lounge --gru-dir results/gru_folds --out-dir outputs/table4
```

It should print 28/30 clips right for the rules and 27/30 for the GRU, macro-F1 0.884 and 0.827, then the
stricter counts (20/30 and 15/30) and the labeled-objects-only macro-F1 (0.970 and 0.979). Leave out
`--gru-dir` and it trains the three GRUs again first, which gives the same numbers on our machine.

Redoing everything from the videos needs all 30 of them in a `clips/` folder next to this one (about 500 MB,
not in the zip; see [Train and evaluate](#train-and-evaluate)). Without them those scripts stop with a
message saying what's missing.

## What you see when it runs

- **Ghosts.** When something moves or goes missing, a faded picture of it stays where it used to be.
- **The memory panel** on the right lists every object the system remembers, with a picture, its state, and
  when it was last seen. Recent changes show up underneath with timestamps.
- **A summary poster** at the end of every run: the scene at the start next to the scene now, plus the list
  of every change. We made it for the slides, and it's pretty much the one-picture version of the project.

![Summary poster for the lounge clip: the start frame on the left, the end frame with the moved bottle on the right, and the list of changes below](docs/real_summary.jpg)

## How it works

Every frame goes through the same steps:

1. **Find the objects.** A Faster R-CNN (the two-stage detector from lecture 14). Out of the box it's the
   COCO-trained one, which knows backpacks, bottles, books, laptops, bikes and so on. For our clips we
   fine-tuned it on our own backpack, bottle, and book (see results). We keep detections at confidence 0.4
   or more and not tiny (under 600 px at 640 wide). People, cars, chairs, and plants are never remembered,
   otherwise every person walking by and every chair in the room becomes a "change".
2. **Check if the camera moved.** If someone bumps the tripod, every object shifts in the image even though
   nothing really moved. So we match SIFT features on the background against the first frame (lecture 8) and
   fit an affine transform with RANSAC (lectures 9 and 11), using our own code from Assignment 02. Keypoints
   inside object boxes are left out, since the objects are exactly the things that might move on their own.
3. **Describe each object.** Each crop goes through ResNet18 (lectures 12 and 13, same network as Exercise 05)
   to get a 512-number description of how it looks.
4. **Match against memory.** A detection is the same object if its box overlaps where we last saw it (IoU),
   or if it's somewhere else but looks the same (appearance similarity). That second case is what catches
   a moved object. Two boxes on top of each other with different names (the detector loves calling one
   bottle a "bottle" and a "vase") count as one thing, which is just non-maximal suppression across classes.
   Objects there from the start need 3 frames in a row to get saved. Something that shows up later needs a
   full second in a row, so things a person carries through the frame don't turn into fake "new objects."
5. **Blocked or gone?** If an object is missing, we check whether a person is standing where it was. If
   one covers at least a quarter of that spot, the object is blocked, not gone, and its missing clock stops.
6. **Decide the state.** For every remembered object: unchanged, moved, or not visible.

Steps 5 and 6 are where the actual question of the project is.

## The question we're answering

Telling "gone" apart from "someone is standing in front of it" is the hard part. Two ways to decide:

- **Rules (our baseline).** Moved means the center shifted more than half the box diagonal for 3 frames
  in a row. Not visible means missing for 2 seconds while nobody is standing in the spot.
- **A GRU.** A small recurrent network reads each object's history one frame at a time,
  h_t = GRU(x_t, h_t-1), and learns the call from our labeled clips instead of from thresholds we picked.

Both read the exact same tracked observations, so any difference comes from the decision part alone. We
grade them on clips from locations neither one has seen: precision, recall, and macro-F1 per state, false
alarms on clips where nothing changed (including the clips where someone just walks in front of an
object), and how many seconds each takes to notice a real change.

## Results on our 30 clips

### The data

We filmed 30 clips, about 15 seconds each, 1080p at 30 fps on a phone on a stand, in 3 places: the library
(indoor), a lounge (indoor), and a courtyard (outdoor). Each place got two takes of five kinds of clip: a
bottle sitting there, a bottle moved, a backpack taken away, someone standing in front of the backpack, and
a book added.

Every label (box, pick-up time, set-down time) was read off the actual frames, not the file names, and that
mattered: 6 of the 30 videos don't show what their name says. `lounge_bottle_moved_1` is a clip where nothing
happens and `lounge_bottle_still_1` is the actual move, `library_book_added_2` shows a book being taken away,
`lounge_book_added_2` shows a book being moved, `lounge_backpack_removed_1` keeps the backpack and moves the
bottle, and in `lounge_backpack_blocked_1` the backpack gets taken. So the real mix is 6 no change, 5 someone
in front, 8 moved, 7 removed, 4 new. The labels are in `data/objects.csv`; the videos stay out of git (500 MB).

### How we tested

Three places is too few for one fixed train / val / test split, so every place takes a turn as the test set
(`scripts/crossval.py`). The GRU trains on the other two places with fixed settings and a fixed 60 epochs,
then both methods get scored on the held-out place. Every clip is tested exactly once, by a model that never
saw where it was filmed.

The main score is per clip: did the system end up telling the right story? A moved object has to end up
"moved", a taken object "not visible", a new one reported as new, and in the no-change and someone-in-front
clips the object must never get an alert. We also report the per-frame scores from the proposal.

### Final numbers

With the detector fine-tuned on our objects (each place tested by a detector that never saw it) and the
blocked-or-gone check:

| | rules | GRU |
|---|---|---|
| clips right, out of 30 | 28 | 27 |
| no change (6) | 6 | 6 |
| someone standing in front (5) | 5 | 4 |
| moved (8) | 8 | 8 |
| taken away (7) | 7 | 7 |
| new (4) | 2 | 2 |
| tracker never found the changed object | 2 clips | 2 clips |
| clips right with no alert on any other object | 20 | 15 |
| per-frame macro-F1 | 0.88 | 0.83 |
| per-frame macro-F1, the labeled object only | 0.97 | 0.98 |
| false alerts per minute on clips where nothing changed | 0.7 | 5.8 |

The only two clips both methods miss are the courtyard "book added" ones. The fine-tuned detector finds that
book only 39% of the time outdoors, so it never gets saved as a new object.

The rules win overall, but look at where. We only labeled the one object per clip that changes, and on those
30 objects the two tie (macro-F1 0.97 vs 0.98). The gap comes from everything else the tracker saved, resting
objects and detector mistakes, which we assume never change. Every one of the rules' wrong "moved" and "not
visible" frames is on one of those, and the GRU flags them a lot more: 17 alerts on the no-change and
someone-in-front clips against 2, and 16 of its 17 are on unlabeled objects. The "clips right" count only
checks the labeled object, so the stricter count (no alert on anything else either) is 20 for the rules and
15 for the GRU.

Once the system knows a person is standing in the spot, "blocked or gone" is pretty much one line of logic.
The GRU has to learn that from 17 or 18 sequences of a changing object per fold (out of 55 to 57 sequences in
total) and doesn't fully get there. Two things also tilt this toward the rules: we picked the pipeline's
thresholds after looking at all 30 clips, and the clutter scores depend on our "it never changes" guess. The
proposal said a loss to the rules is still useful if we can explain when temporal learning helps. Here it
helped only when the input was missing that cue (see below), and stopped helping once the cue was there.

Against the proposal's targets: macro-F1 of at least 0.70 on held-out places is met (0.88 rules, 0.83 GRU).
The GRU beating the rules by 0.05 F1 "or fewer false alerts at similar recall" is not met in the final system.
It was met with the stock detector (below), and we lost it on purpose by giving the rules the cue the GRU was
compensating for. With 30 clips, one clip is 3 percentage points, so none of these gaps are proven, only leans.

### Before the fine-tuning: the stock COCO detector

These were our numbers with the stock COCO detector and no person check. Same 30 clips, same
leave-one-place-out test:

| | rules | GRU |
|---|---|---|
| clips right, out of 30 | 18 | 19 |
| clips right when the detector found the object (20 clips) | 18 / 20 | 19 / 20 |
| no change (6) | 5 | 5 |
| someone standing in front (5) | 1 | 2 |
| moved (8) | 6 | 6 |
| taken away (7) | 4 | 4 |
| new (4) | 2 | 2 |
| per-frame macro-F1 | 0.83 | 0.83 |
| "moved" precision / recall per frame | 0.81 / 1.00 | 1.00 / 1.00 |
| "not visible" precision / recall per frame | 0.43 / 1.00 | 0.36 / 0.91 |
| false alerts per minute on clips where nothing changed | 5.1 | 3.0 |

With the stock detector the F1 gap was basically zero, but the GRU raised 40% fewer false alerts while still
catching 91% of the "not visible" frames, which is the "fewer false alerts at similar recall" half of the
proposal's GRU target.

Back then, the GRU's one real win was someone standing in front of the backpack. The rules called "not
visible" after 2 seconds no matter what, and people stood there longer than that. The GRU learned to wait it
out. Giving the rules the person check took that win away (0/5 to 5/5).

### The real problem was the detector

In 10 of the 30 clips the tracker never saved the object that changed, because the detector didn't find it 3
frames in a row (with the stock detector). When it did find the object, the GRU got 19 out of 20 right. So
the memory and the decisions worked, and detection was the bottleneck. We measured it directly, as how often the detector finds the
labeled object (IoU 0.3 or more) in frames where it's sitting in plain view:

| detector | confidence | backpack | bottle | book | all |
|---|---|---|---|---|---|
| MobileNet Faster R-CNN (fast) | 0.6 | 25% | 58% | 65% | 48% |
| MobileNet Faster R-CNN (fast) | 0.4 | 55% | 72% | 68% | 65% |
| ResNet50 Faster R-CNN v2 (big) | 0.4 | 21% | 100% | 100% | 71% |

The backpack is the worst by far. Lying flat on a table, it doesn't look like a COCO "backpack" (those are
mostly on people's backs), so both detectors call it "bench", "bed", "handbag", or nothing. The big detector
nails bottles and books but still not the backpack, and it lets in more junk.

### Fine-tuning the detector on our objects

Labeling hundreds of frames by hand wasn't an option, but the camera never moves, and that does most of the
work. Every object sitting still has the same box in every frame until someone touches it. We already had
where the changing object starts and ends (`data/objects.csv`). We added one box per clip for everything else
on the table (`data/resting_boxes.csv`, read off a pixel grid and checked by eye). `make_detector_labels.py`
turns that into boxes for every frame at 2 per second. It skips frames where an object is being carried or a
person covers part of it. That's 746 frames and 2,042 boxes.

`finetune_detector.py` then keeps the MobileNet backbone frozen (750 frames is too few to retrain it) and
retrains the feature pyramid, the region proposal network, and the box head, with a new last layer for
backpack / bottle / book. Same idea as transfer learning in Assignment 03. SGD, lr 0.01 dropping 10x for the
last third, momentum 0.9, weight decay 5e-4, batch 4, 12 epochs, random flips and brightness / contrast
changes. About 10 minutes on the Mac GPU.

Each place got its own detector trained only on the other two, so the test never saw the room. How often the
detector finds each object (IoU 0.5) on the place it never trained on:

| test place | detector | backpack | bottle | book | all | extra boxes per frame |
|---|---|---|---|---|---|---|
| courtyard | COCO (stock) | 33% | 45% | 22% | 34% | 0.28 |
| courtyard | fine-tuned without the courtyard | 82% | 100% | 39% | 75% | 1.74 |
| library | COCO (stock) | 29% | 62% | 72% | 55% | 8.67 |
| library | fine-tuned without the library | 94% | 100% | 86% | 93% | 3.17 |
| lounge | COCO (stock) | 94% | 100% | 62% | 86% | 1.16 |
| lounge | fine-tuned without the lounge | 100% | 100% | 94% | 98% | 0.09 |

The clips where the tracker never found the changed object went from 10 to 2. Clips right went from 18 to 23
(rules) and 19 to 24 (GRU) before we added the person check, and to 28 and 27 after.

The catch: the fine-tuned detector only knows our 3 objects. The stock one is still the default, since it
knows laptops, bikes, umbrellas and the rest. Use `--detector-checkpoint` when the scene has our objects.

### Everything we tried

Same 30 clips, same leave-one-place-out test for every row. The first seven rows ran before we added the
duplicate merging and the one-second rule for new objects; the GRU's input got one extra number (is a person
covering the spot) for the last row.

| detector, confidence, classes | clips right (rules / GRU) | never found the object | per-frame macro-F1 (rules / GRU) | false alerts per min (rules / GRU) | new-object reports (right / total) |
|---|---|---|---|---|---|
| fast, 0.6, all classes (where we started) | 13 / 11 | 16 | 0.66 / 0.64 | 12.5 / 10.5 | 2 / 44 |
| fast, 0.4, all classes | 18 / 20 | 9 | 0.44 / 0.51 | 25.4 / 12.8 | 3 / 86 |
| big, 0.6, all classes | 15 / 15 | 10 | 0.36 / 0.35 | 45.0 / 55.1 | 4 / 82 |
| big, 0.4, all classes | 18 / 15 | 9 | 0.39 / 0.36 | 70.7 / 75.4 | 3 / 113 |
| fast, 0.6, carried only | 13 / 12 | 16 | 0.75 / 0.80 | 6.4 / 1.7 | 2 / 24 |
| fast, 0.4, carried only | 19 / 20 | 9 | 0.80 / 0.82 | 8.8 / 3.7 | 3 / 37 |
| big, 0.4, carried only | 18 / 18 | 9 | 0.62 / 0.61 | 9.8 / 5.1 | 3 / 48 |
| fast, 0.4, carried only, duplicates merged, 1 s rule (best stock setting) | 18 / 19 | 10 | 0.83 / 0.83 | 5.1 / 3.0 | 2 / 14 |
| same, with the detector fine-tuned on our objects | 23 / 24 | 2 | 0.86 / 0.81 | 3.0 / 5.1 | 2 / 13 |
| **same, plus the blocked-or-gone person check (final)** | **28 / 27** | **2** | **0.88 / 0.83** | **0.7 / 5.8** | **2 / 13** |

What each change did:

- **Confidence 0.6 to 0.4** found the object in 7 more clips. That's the biggest single win.
- **Carried things only** (no chairs, plants, clocks; nothing under 600 px). With every class, the library's
  chairs and the books on its shelves got remembered, then flagged as gone whenever someone walked in front
  of them. Dropping them took false alerts from 25 a minute to 9.
- **Merging duplicate boxes** across class names took fake new objects from 37 to 29.
- **The one-second rule for new objects** took them from 29 to 14 and false alerts from 8.8 to 5.1 a minute.
  It cost us one clip: an outdoor book the fast detector only sees about 3% of the time, which the old rule
  had been catching on a lucky 3-frame streak.
- **The big detector** didn't win. It finds more bottles and books, but it's 2.3x slower and the extra
  detections bring extra clutter.

- **Fine-tuning the detector** on the other two places found the object in 8 more clips.
- **The blocked-or-gone check** fixed all 5 someone-in-front clips for the rules and took their false alerts
  from 3.0 a minute to 0.7.

We picked these settings after looking at these clips, so they're tuned to them. That's why the whole table
is here and not just the last row. The detectors themselves never saw their test place, and neither did the GRU.

### Speed

Measured on an Apple M1 Max, 1080p input processed at 640 wide:

| step | time |
|---|---|
| decode one 1080p frame (all 30 fps get decoded) | 3.8 ms |
| fast detector, Mac GPU (`mps`) | 79 ms |
| fine-tuned detector (3 classes), Mac GPU | 44 ms |
| person check, only on frames where something is missing | 75 ms |
| big detector, Mac GPU | 178 ms |
| fast detector, CPU only | 564 ms |
| big detector, CPU only | 3,703 ms |
| ResNet18 appearance for two objects, Mac GPU | 21 ms |
| camera check (SIFT + matching + RANSAC), every 5th frame | 47 ms |
| whole demo, stock detector, drawing and video writing included | 7.3 processed frames a second |
| whole demo, fine-tuned detector + person check | 8 to 9 processed frames a second |

We process 10 frames per second of video, so the demo runs at about 0.7 to 0.9x real time on this laptop. By the
numbers above, `--process-fps 6` should keep up with a live camera, but we haven't timed that live.

## Setup

We used Python 3.12. The first run downloads pretrained weights from PyTorch into `~/.cache/torch`: the
default MobileNet Faster R-CNN (74 MB) and ResNet18 (45 MB). A GPU gets used when there is one. On an
M-series Mac the detector runs about 7x faster on `mps` than on the CPU (79 ms vs 564 ms a frame).

```bash
pip install -r requirements.txt
```

```bash
python -m pytest -q
```

The tests use a fake detector, so they run without downloading anything.

## Try it in two minutes

No recording needed. This makes a 16-second test clip where someone walks in front of a cup (nothing
should be reported), the cup gets moved, a second cup shows up, and then the first one is taken away:

```bash
python scripts/make_synthetic_clips.py
```

```bash
python scripts/run_demo.py --video data/synthetic/videos/demo_scene.mp4
```

It should print `moved` around 6.4 s, `new object` around 9.9 s, and `not visible` around 14.4 s. Open
`outputs/demo/annotated.mp4` to watch it and `outputs/demo/summary.png` for the one-picture version.

## Run the demo

On a video:

```bash
python scripts/run_demo.py --video path/to/clip.mp4
```

Live on the webcam (press q to stop):

```bash
python scripts/run_demo.py --video 0 --show
```

Two separate recordings, before and after:

```bash
python scripts/run_demo.py --before before.mp4 --after after.mp4
```

Everything lands in `outputs/demo/`: `annotated.mp4`, `summary.png`, `states.csv` (every object, every
frame), and `events.csv` (just the changes). Add `--no-camera-check` if the camera is definitely fixed, and
`--method gru --checkpoint models/gru_all_clips.pt` to show the GRU's answers instead of the rules. That
checkpoint is the GRU trained on all 30 of our clips, so it works without training anything. On our objects,
add `--detector-checkpoint models/detector_all_locations.pt` (in the submission zip; on GitHub you rebuild it,
see below).

## Label the clips

One command per recording. It opens the video, asks in the terminal what happens to each object, and
walks you through marking the boxes and times right on the video.

```bash
python scripts/label_clips.py --video data/videos/library_bag_moved_1.mp4 --location library --setting indoor --split train
```

`--setting` and `--split` are only needed the first time you use a location. After that the script
remembers them, so every clip from one place stays in the same split and the test locations never leak
into training. Messed something up? Just run it again on the same video, it replaces that clip's labels.
[data/README.md](data/README.md) has the controls and the full CSV format.

## Train and evaluate

Once the clips are labeled, run these three in order.

```bash
python scripts/extract_sequences.py --clips data/clips.csv --objects data/objects.csv --out-dir outputs/sequences
```

```bash
python scripts/train_gru.py --sequences-dir outputs/sequences --out-dir outputs/gru
```

```bash
python scripts/evaluate.py --sequences-dir outputs/sequences --checkpoint outputs/gru/best.pt --split test
```

To redo our results (videos expected in `../clips/`, the way `data/clips.csv` points to them), run the
first command and then the leave-one-place-out test. The fine-tuned detector numbers take three more steps,
in the section after this one.

```bash
python scripts/crossval.py --sequences-dir outputs/sequences --out-dir outputs/crossval
```

The first one runs the detector over every clip once and saves each object's sequence, so training and
the rules-vs-GRU comparison never have to run the detector again. Training keeps the checkpoint with the
best validation macro-F1 and logs every epoch to `outputs/gru/training_log.csv`. Evaluation writes
`outputs/results/results_test.json` and a table in `results_test.md`.

To fine-tune the detector and redo the final numbers:

```bash
python scripts/make_detector_labels.py
```

```bash
python scripts/finetune_detector.py --train-locations library lounge --out models/detector_test_courtyard.pt
```

```bash
python scripts/finetune_detector.py --train-locations courtyard lounge --out models/detector_test_library.pt
```

```bash
python scripts/finetune_detector.py --train-locations courtyard library --out models/detector_test_lounge.pt
```

```bash
python scripts/evaluate_detector.py
```

Then run `extract_sequences.py` once per place with `--detector-checkpoint models/detector_test_<place>.pt
--out-dir outputs/seq_<place>`, and score them together:

```bash
python scripts/crossval.py --fold-sequences courtyard=outputs/seq_courtyard library=outputs/seq_library lounge=outputs/seq_lounge --out-dir outputs/crossval_finetuned
```

The demo detector is trained on all three places (`--train-locations courtyard library lounge --out
models/detector_all_locations.pt`). The detectors are 76 MB each, so they're not in git. The submission zip
has `detector_all_locations.pt`; the three per-place ones are rebuilt with the commands above.

GRU training settings: SGD with learning rate 0.05, momentum 0.9, weight decay 5e-4, batch size 16, 60 epochs,
GRU hidden size 32, seed 480. The cross-entropy loss is weighted by 1 / how often each state shows up,
because almost every frame is "unchanged" and without the weights the network can score low loss by
never reporting anything.

## Smoke test on synthetic clips

Before we had real clips we needed to know every step actually runs, so this makes 15 fake ones (5 clip
types in 3 "locations", with a slow camera pan in the test location):

```bash
python scripts/make_synthetic_clips.py --out-dir data/synthetic
```

```bash
python scripts/extract_sequences.py --clips data/synthetic/clips.csv --objects data/synthetic/objects.csv --out-dir outputs/synthetic_sequences
```

```bash
python scripts/train_gru.py --sequences-dir outputs/synthetic_sequences --out-dir outputs/synthetic_gru
```

```bash
python scripts/evaluate.py --sequences-dir outputs/synthetic_sequences --checkpoint outputs/synthetic_gru/best.pt --out-dir outputs/synthetic_results
```

The rules get every one of the 15 clips right. The numbers from these clips are not results though, they
only show the pipeline works from start to finish.

## What we ran into

- **The homography fit broke on real matches.** We started with the homography code from Assignment 02.
  On two frames from a camera that didn't move at all, with 639 SIFT matches that all agreed within 2 pixels,
  fitting a homography on all of them gave a 138-pixel shift. Pixel coordinates in the hundreds put numbers
  around 100,000 next to numbers equal to 1 in the same matrix, and the eigenvector method can't recover
  from that. The affine version only has x, y, and 1 in its matrix, stays accurate, and a tripod bump is
  essentially affine anyway. `scene_memory/geometry.py` has the details.
- **A moving object can look like a moving camera.** A textured object carried across the frame had more
  SIFT matches than the background, so RANSAC picked the object's motion as the winner. Masking out object
  boxes before matching fixed it, and a test checks it stays fixed.
- **The detector renames things.** The same cup came back as "cup" one frame and "bowl" the next, which made
  it look missing. Now a different name still counts as the same object, but only when the box overlaps and
  the crop looks the same.

- **The detector was the weak link.** With the stock detector, 10 clips failed because it never found the
  object. Fine-tuning on our own objects took that to 2.
- **Standing in front of something looked like taking it.** People stood in front of the backpack for 3 to
  7 seconds, longer than the 2 s missing timer. Checking for a person in the spot fixed all 5 of those clips.
- **Chairs and shelf books looked like changes.** With every class on, people walking past furniture
  produced most of the false alerts. Remembering only things people carry fixed most of it.
- **Our own file names were wrong.** 6 of 30 clips don't show what the name says. Labeling from the frames
  caught it; labeling from the names would have graded the system against the wrong answers.

## Limitations

- Walking around with the camera breaks the affine assumption. Frames where the background match is too weak
  are marked "camera uncertain", and the rules don't make any new calls on those frames.
- Finding a moved object again depends on it still looking the same (similarity of at least 0.8). If that
  fails, it shows up as "not visible" at the old spot plus a "new" object at the new one.
- The stock detector only remembers the COCO classes in `scene_memory/config.py`, and mostly misses a
  backpack lying flat. The fine-tuned one fixes that but only knows our backpack, bottle, and book.
- Objects added outdoors are still missed: the fine-tuned detector finds the courtyard book 39% of the time,
  so neither courtyard "book added" clip works. More outdoor training frames would be the fix.
- If someone stands in front of an object and it really is taken during that time, the person check holds the
  alert until they step away.
- New-object reports are still the weakest output: 2 right out of 13. Most of the fake ones are short-lived
  detections near people.
- Only the one object that changes in each clip is labeled. Every other object is assumed to stay put, so the
  per-frame scores on those objects rest on that guess.
- Every clip was filmed with the phone on a fixed stand. The camera check has only been tested on the synthetic
  clips with a slow pan, never on real camera movement.
- No clip has two similar-looking objects of the same kind. Two identical bottles could swap identities
  through the appearance match, and we haven't tested it.
- 30 clips in 3 places is small. One clip is 3 percentage points.
- The proposal's 1D temporal-convolution baseline ("if time permits") isn't implemented, and neither are the
  SceneDiff and TAO evaluations.

## Files

| file | what it does |
|---|---|
| `scene_memory/config.py` | every threshold, with the reason for its value |
| `scene_memory/geometry.py` | affine least squares and RANSAC, from our Assignment 02 |
| `scene_memory/camera_motion.py` | did the camera move since the first frame? |
| `scene_memory/detector.py` | the pretrained Faster R-CNN |
| `scene_memory/appearance.py` | ResNet18 features and cosine similarity |
| `scene_memory/memory.py` | the saved objects, matching, confirming new objects |
| `scene_memory/features.py` | what the rules and the GRU see each frame |
| `scene_memory/rules.py` | the rule-based baseline |
| `scene_memory/gru_model.py` | the GRU |
| `scene_memory/pipeline.py` | one frame in, one state per object out |
| `scene_memory/memory_view.py` | ghosts, memory panel, event feed, summary poster |
| `scene_memory/drawing.py` | boxes, arrows, labels |
| `scene_memory/annotations.py` | reading our labels, ground truth for every frame |
| `scene_memory/metrics.py` | precision, recall, macro-F1, false alarms, delay |
| `scripts/run_demo.py` | the demo |
| `scripts/label_clips.py` | labels a recorded clip, writes the CSVs |
| `scripts/extract_sequences.py` | runs the tracker over labeled clips once |
| `scripts/train_gru.py` | trains the GRU |
| `scripts/evaluate.py` | rules vs GRU on one fixed split |
| `scripts/crossval.py` | rules vs GRU, every place takes a turn as the test set |
| `scripts/make_detector_labels.py` | box labels for every frame, from our clip labels |
| `scripts/finetune_detector.py` | fine-tunes the detector on our backpack, bottle, book |
| `scripts/evaluate_detector.py` | detector recall on places it never trained on |
| `models/gru_all_clips.pt` | the GRU trained on all 30 clips, for the demo |
| `results/sequences/<place>/` | every clip's object sequences, from the detector that never saw `<place>` |
| `results/gru_folds/fold_<place>/` | the GRU tested on `<place>`, with its training log |
| `results/detector_results.json` | the numbers behind the detector recall table |
| `scripts/make_synthetic_clips.py` | fake clips for the smoke test |
