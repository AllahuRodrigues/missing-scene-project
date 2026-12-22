# Remembering Changes in a Scene from Video

CPSC 4800/5800 Introduction to Computer Vision, Fall 2026. Murad Abdukholikov and Alláh-u-Abhá Rodrigues.

An object detector can tell you there's a backpack in the frame. What it can't tell you is that the same
backpack was next to the chair a minute ago. Every frame is brand new to it.

So we built a camera that remembers. It watches a scene, saves every object it sees, and tells you when one
moves, disappears, or shows up for the first time. The key idea is that it keeps where each object started
separately from where it is now, so it can show you "it was here, now it's there."

![Our lounge clip after the bottle was moved: a faded ghost of the bottle stays where it was, an arrow points to where it is now, and the memory panel on the right lists it as moved](docs/real_demo_frame.jpg)

*One of our 30 recorded clips (the lounge, 1080p phone video), run with the rules and the detector that never
saw the lounge. Murad walks in and carries the bottle across the table. The rules call it moved at 8.5 s, 2 s
after the pick-up and before it's even set down.*

We recorded 30 clips in 3 places on campus and tested every place with models that never saw it. With a
detector fine-tuned on our own objects and a check for people standing in front of things, the rules get
28 of the 30 clips right and the GRU 27. Full numbers are in [Results](#results-on-our-30-clips), including
everything that didn't work along the way.

Then we filmed 16 more clips in 2 new places, after freezing every setting. Untouched, the system got 8 of
16, which showed us a camera model that broke on a real bump and a detector that couldn't see small objects.
After fixing both, testing all 5 places on 46 clips with models that never saw the test place, both methods
get 44 of 46. That's in [Two more places](#two-more-places-filmed-after-we-froze-everything).

![The same moment in a courtyard clip with the rules on top and the GRU below: Murad sits in front of the backpack, the rules keep it unchanged, the GRU calls it not visible](docs/blocked_not_gone.jpg)

*The hard case, 9 s into a courtyard clip, with models that never saw the courtyard. Murad is sitting right
in front of the backpack and it hasn't been seen for 4.4 s. The rules (top) know a person is standing in its
spot, so it's blocked, not gone. The GRU (bottom) called it gone at 6.1 s and took it back at 10.8 s. That's
the one Murad-in-front clip the GRU gets wrong.*

## For grading: run this first

Python 3.12, from inside this folder. Every command below was run on a fresh copy before submitting.

On **macOS 13 with Apple silicon**, use the [Mac setup instructions](RUN_MACOS.md) and
`requirements-macos.txt` instead. The PyTorch versions in `requirements.txt` require macOS 14 or newer.

```bash
pip install -r requirements.txt
```

```bash
python -m pytest -q
```

That should end with `48 passed`. The tests use a fake detector, so they download nothing.

```bash
python scripts/make_synthetic_clips.py
```

```bash
python scripts/run_demo.py --video data/synthetic/videos/demo_scene.mp4
```

The demo should print `moved` around 6.4 s, `new object` around 9.9 s, and `not visible` around 14.4 s, and
write `outputs/demo/annotated.mp4` and `outputs/demo/summary.png`. The first run downloads the pretrained
detector (74 MB) and ResNet18 (45 MB) from PyTorch.

Four of our real clips and the fine-tuned detector are in the submission zip (`sample_clips/`,
`models/detector_five_places.pt`; they're too big for git). Gradescope caps a file at 100 MB, so the clips are
shrunk to 960x540 mp4s; the pipeline works at 640 wide anyway.

[Download the trained detector and sample clips (submission ZIP)](https://drive.google.com/file/d/1Vw1uuZxrJppDpAAFHcQHWLWjMTCfzwGW/view).
If you cloned GitHub or downloaded a source-only ZIP, extract that package and copy
`models/detector_five_places.pt` and the `sample_clips/` folder into this project folder before running the
real-video examples below. The separate folder containing all 46 clips contains the videos, not the trained
detector. The synthetic demo above uses pretrained weights and does not need this fine-tuned model.

```bash
python scripts/run_demo.py --video sample_clips/courtyard_backpack_blocked_1.mp4 --detector-checkpoint models/detector_five_places.pt --out-dir outputs/demo_blocked
```

Murad sits in front of the backpack for about 7 seconds and nothing gets reported, which is right. Swap in
the other three the same way:

- `sample_clips/lounge_bottle_still_1.mp4`: Murad moves the bottle, reported at 8.4 s.
- `sample_clips/library_backpack_removed_1.mp4`: Murad takes the backpack, not visible at 7.9 s.
- `sample_clips/quad_lookalike_1.mp4`: two white bottles, Murad moves the right one, reported at 9.1 s while its
  twin stays unchanged.

Add `--method gru --checkpoint models/gru_five_places.pt` for the GRU's answers (the look-alike move at 7.9 s).
Without a GPU the demo is slower (about 1.2 s a frame on an M1 Max CPU) but works the same. These two models
trained on all 46 clips, these four included, so this shows the system working, not a held-out test.

The camera-bump clip isn't in the zip: re-encoded to fit, it picks up a fake "new backpack" after the bump that
the original phone video doesn't, so run it from the Drive videos below (`woodroom_camera_bump_1.MOV`, nothing
gets reported). That clip sits close to the edge, which matches the extra alerts it gets in the five-place test.

To get the report's main table (Table 4) back from the object sequences and GRUs we saved for each fold, no
videos needed, in under a minute:

```bash
python scripts/crossval.py --fold-sequences courtyard=results/sequences/courtyard library=results/sequences/library lounge=results/sequences/lounge --gru-dir results/gru_folds --out-dir outputs/table4
```

It should print 28/30 clips right for the rules and 27/30 for the GRU, macro-F1 0.884 and 0.827, then the
stricter counts (20/30 and 15/30) and the labeled-objects-only macro-F1 (0.970 and 0.979). Leave out
`--gru-dir` and it trains the three GRUs again first, which gives the same numbers on our machine.

Redoing everything from the videos needs the videos in a `clips/` folder next to this one. They're too big
for git, so all 46 clips from the five places are together on Google Drive:

- [View all 46 clips (Google Drive folder)](https://drive.google.com/drive/folders/1ZvUKFGhJjsPT0F0pjB2_QZYFP0rJFBma)
- [Download all 46 clips (ZIP)](https://drive.google.com/file/d/1vY2h8U8J_i8dHFxJ-548QywqczZJzGCg/view?usp=drive_link)

Both contain the original 30 library, lounge, and courtyard clips plus the 16 wood-room and quad clips.
Download them and place all video files directly in `clips/`, extracting the ZIP first if using that option.
The filenames should match `data/clips.csv` and `data/fresh/clips.csv`. If any copies still have phone names
such as `IMG_3346.MOV`, use the table in [Labeling more places](#labeling-more-places) to rename them.
Without the videos those scripts stop with a message saying what's missing.

## What you see when it runs

- **Ghosts.** When something moves or goes missing, a faded picture of it stays where it used to be.
- **The memory panel** on the right lists every object the system remembers, with a picture, its state, and
  when it was last seen. Recent changes show up underneath with timestamps.
- **A summary poster** at the end of every run: the scene at the start next to the scene now, plus the list
  of every change. We made it for the slides, and it's the one-picture version of the project.

![Summary poster for the lounge clip: the start frame on the left, the end frame with the moved bottle on the right, and the list of changes below](docs/real_summary.jpg)

## How it works

Every frame goes through the same steps:

1. **Find the objects.** A Faster R-CNN (the two-stage detector from lecture 14). Out of the box it's the
   COCO-trained one, which knows backpacks, bottles, books, laptops, bikes and so on. For our clips we
   fine-tuned it on our own backpack, bottle, and book (see results). We keep detections at confidence 0.4
   or more and not tiny (under 600 px at 640 wide). People, cars, chairs, and plants are never remembered,
   otherwise every person walking by and every chair in the room becomes a "change".
2. **Check if the camera moved.** If one of us bumps the tripod, every object shifts in the image even though
   nothing moved. So we match SIFT features on the background against the first frame (lecture 8) and fit a
   homography with RANSAC (lectures 9 and 11), using our own code from Assignment 02 plus Hartley's point
   normalization. A bump mostly rotates the phone, and a homography models a rotating camera. Keypoints
   inside object boxes are left out, since the objects are the things that might move on their own.
3. **Describe each object.** Each crop goes through ResNet18 (lectures 12 and 13, same network as Assignment 03)
   to get a 512-number description of how it looks.
4. **Match against memory.** A detection is the same object if its box overlaps where we last saw it (IoU),
   or if it's somewhere else but looks the same (appearance similarity). That second case is what catches
   a moved object. Two boxes on top of each other with different names (the detector loves calling one
   bottle a "bottle" and a "vase") count as one thing, which is non-maximal suppression across classes.
   Objects there from the start need 3 frames in a row to get saved. Something that shows up later needs a
   full second in a row, so things a person carries through the frame don't turn into fake "new objects."
5. **Blocked or gone?** If an object is missing, we check whether a person is standing where it was. If
   one covers at least a quarter of that spot, the object is blocked, not gone, and its missing clock stops.
6. **Decide the state.** For every remembered object: unchanged, moved, or not visible.

Steps 5 and 6 are where the actual question of the project is.

## The question we're answering

Telling "gone" apart from "Murad is standing in front of it" is the hard part. Two ways to decide:

- **Rules (our baseline).** Moved means the center shifted more than half the box diagonal for 3 frames
  in a row. Not visible means missing for 2 seconds while no person is standing in the spot.
- **A GRU.** A small recurrent network reads each object's history one frame at a time,
  h_t = GRU(x_t, h_t-1), and learns the call from our labeled clips instead of from thresholds we picked.

Both read the exact same tracked observations, so any difference comes from the decision part alone. We
grade them on clips from locations neither one has seen: precision, recall, and macro-F1 per state, false
alarms on clips where nothing changed (including the clips where Murad walks in front of an
object), and how many seconds each takes to notice a real change.

## Results on our 30 clips

### The data

We filmed 30 clips, about 15 seconds each, 1080p at 30 fps on a phone on a stand, in 3 places: the library
(indoor), a lounge (indoor), and a courtyard (outdoor). Each place got two takes of five kinds of clip: a
bottle sitting there, a bottle moved, a backpack taken away, Murad standing in front of the backpack, and
a book added.

Every label (box, pick-up time, set-down time) was read off the actual frames, not the file names, and that
mattered: 6 of the 30 videos don't show what their name says. `lounge_bottle_moved_1` is a clip where nothing
happens and `lounge_bottle_still_1` is the actual move, `library_book_added_2` shows a book being taken away,
`lounge_book_added_2` shows a book being moved, `lounge_backpack_removed_1` keeps the backpack and moves the
bottle, and in `lounge_backpack_blocked_1` the backpack gets taken. So the real mix is 6 no change, 5 Murad
in front, 8 moved, 7 removed, 4 new. The labels are in `data/objects.csv`; the videos stay out of git (500 MB).

### How we tested

Three places is too few for one fixed train / val / test split, so every place takes a turn as the test set
(`scripts/crossval.py`). The GRU trains on the other two places with fixed settings and a fixed 60 epochs,
then both methods get scored on the held-out place. Every clip is tested once, by a model that never
saw where it was filmed.

The main score is per clip: did the system end up telling the right story? A moved object has to end up
"moved", a taken object "not visible", a new one reported as new, and in the no-change and Murad-in-front
clips the object must never get an alert. We also report the per-frame scores from the proposal.

### Final numbers

With the detector fine-tuned on our objects (each place tested by a detector that never saw it) and the
blocked-or-gone check:

| | rules | GRU |
|---|---|---|
| clips right, out of 30 | 28 | 27 |
| no change (6) | 6 | 6 |
| Murad standing in front (5) | 5 | 4 |
| moved (8) | 8 | 8 |
| taken away (7) | 7 | 7 |
| new (4) | 2 | 2 |
| tracker never found the changed object | 2 clips | 2 clips |
| clips right with no alert on any other object | 20 | 15 |
| per-frame macro-F1 | 0.88 | 0.83 |
| per-frame macro-F1, the labeled object only | 0.97 | 0.98 |
| false alerts per minute on clips where nothing changed | 0.7 | 5.7 |
| seconds from pick-up to the first right report, moved / removed (mean) | 2.1 / 3.8 | 2.1 / 2.1 |

The only two clips both methods miss are the courtyard "book added" ones. The fine-tuned detector finds that
book only 39% of the time outdoors, so it never gets saved as a new object.

The rules win overall, but look at where. We only labeled the one object per clip that changes, and on those
30 objects the two tie (macro-F1 0.97 vs 0.98). The gap comes from everything else the tracker saved, resting
objects and detector mistakes, which we assume never change. Every one of the rules' wrong "moved" and "not
visible" frames is on one of those, and the GRU flags them a lot more: 17 alerts on the no-change and
Murad-in-front clips against 2, and 16 of its 17 are on unlabeled objects. The "clips right" count only
checks the labeled object, so the stricter count (no alert on anything else either) is 20 for the rules and
15 for the GRU.

Once the system knows a person is standing in the spot, "blocked or gone" is one line of logic.
The GRU has to learn that from 17 or 18 sequences of a changing object per fold (out of 55 to 57 sequences in
total) and doesn't fully get there. Two things also tilt this toward the rules: we picked the pipeline's
thresholds after looking at all 30 clips, and the clutter scores depend on our "it never changes" guess.

That's one training run per fold, so we trained the GRUs again with seeds 480 to 484 on the same sequences and
settings (`scripts/gru_seeds.py`). Over the five runs the GRU got 26.8 ± 0.4 clips right, macro-F1 0.823 ± 0.003
on all objects and 0.975 ± 0.011 on the labeled objects, and 5.3 ± 0.7 false alerts a minute. So the run above
is typical, and the tie on the labeled objects isn't a lucky seed.

With 30 clips one clip is 3.3 points, so `crossval.py` also resamples whole clips 2,000 times for 95% intervals,
with the same resampled clips for both methods. Rules minus GRU: clips right [0, 3], so 28 vs 27 could be no
difference at all; macro-F1 on the labeled objects [-0.03, 0.04], a tie. The rules' lead on everything else
holds up: macro-F1 on all objects [0.03, 0.09], clips right with no other alert [1, 9], and 1.6 to 9.5 fewer
false alerts a minute.

We time each change from the pick-up, not the set-down. The tracker follows a carried object, so both methods
call every move 1.4 to 2.7 s before it's set down, and timed from the set-down every move would score 0 s. The
GRU calls removals faster (2.1 s after the pick-up against 3.8 s), often while the object is still in Murad's
hands. The rules wait out their 2 s timer after the object was last seen.

The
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
| Murad standing in front (5) | 1 | 2 |
| moved (8) | 6 | 6 |
| taken away (7) | 4 | 4 |
| new (4) | 2 | 2 |
| per-frame macro-F1 | 0.83 | 0.83 |
| "moved" precision / recall per frame | 0.81 / 1.00 | 1.00 / 1.00 |
| "not visible" precision / recall per frame | 0.43 / 1.00 | 0.36 / 0.91 |
| false alerts per minute on clips where nothing changed | 5.1 | 3.0 |

With the stock detector the F1 gap was near zero, but the GRU raised 40% fewer false alerts while
catching 91% of the "not visible" frames (the rules caught 100%). If that counts as similar recall, it's the
"fewer false alerts at similar recall" half of the proposal's GRU target.

The GRU also did a bit better when Murad stood in front of the backpack, 2 of 5 clips against 1. The rules
called "not visible" after 2 seconds no matter what, and Murad stood there for 2.8 to 7.3 seconds. The GRU
sometimes learned to wait it out. With the fine-tuned detector the rules got 0 of those 5, and the person check
took them to 5 of 5.

### The real problem was the detector

In 10 of the 30 clips the tracker never saved the object that changed, because the detector didn't find it 3
frames in a row (with the stock detector). When it did find the object, the GRU got 19 out of 20 right. So
the memory and the decisions worked, and detection was the bottleneck. Here's how often each stock detector
finds the labeled objects (IoU 0.5, any carried-object class counts) on all 746 frames where no person covers them
(`scripts/evaluate_detector.py`):

| detector | confidence | backpack | bottle | book | all | extra boxes per frame |
|---|---|---|---|---|---|---|
| MobileNet Faster R-CNN (fast) | 0.6 | 30% | 47% | 25% | 34% | 1.34 |
| MobileNet Faster R-CNN (fast) | 0.4 | 50% | 68% | 51% | 57% | 3.35 |
| ResNet50 Faster R-CNN v2 (big) | 0.6 | 10% | 66% | 63% | 48% | 2.43 |
| ResNet50 Faster R-CNN v2 (big) | 0.4 | 21% | 95% | 79% | 67% | 4.75 |

The backpack is the worst by far. Lying flat on a table, it doesn't look like a COCO "backpack" (those are
mostly on people's backs). On the 635 labeled backpack boxes the fast detector's best match was nothing (244),
"handbag" (191), "book" (60), "bench" (52), "bed" (46), or "umbrella" (40), and never "backpack". The big
detector finds far more bottles and books but even fewer backpacks, and it lets in more junk.

### Fine-tuning the detector on our objects

Labeling hundreds of frames by hand wasn't an option, but the camera never moves, and that does most of the
work. Every object sitting still has the same box in every frame until Murad touches it. We already had
where the changing object starts and ends (`data/objects.csv`). We added one box per clip for everything else
on the table (`data/resting_boxes.csv`, read off a pixel grid and checked by eye). `make_detector_labels.py`
turns that into boxes for every frame at 2 per second. It skips frames where an object is being carried or a
person covers part of it. That's 746 frames and 2,042 boxes, with 202 frames skipped.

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
| **same, plus the blocked-or-gone person check (final)** | **28 / 27** | **2** | **0.88 / 0.83** | **0.7 / 5.7** | **2 / 13** |

`scripts/ablation.py` redoes every row from the object sequences we saved for it (in `results/ablation/`),
retraining the GRUs, in about 5 minutes on a laptop CPU.

What each change did:

- **Confidence 0.6 to 0.4** found the object in 7 more clips. That's the biggest single win.
- **Carried things only** (no chairs, plants, clocks; nothing under 600 px). With every class, the library's
  chairs and the books on its shelves got remembered, then flagged as gone whenever Murad or anyone else walked in front
  of them. Dropping them took false alerts from 25 a minute to 9.
- **Merging duplicate boxes** across class names and **the one-second rule for new objects** together took
  fake new objects from 37 to 14 and false alerts from 8.8 to 5.1 a minute. They cost us one clip, the second
  courtyard book: the fast detector barely sees that book outdoors, and the old 3-frame rule had caught it on
  a lucky streak.
- **The big detector** didn't win. It finds more bottles and books, but it's 2.3x slower and the extra
  detections bring extra clutter.

- **Fine-tuning the detector** on the other two places found the object in 8 more clips.
- **The blocked-or-gone check** fixed all 5 Murad-in-front clips for the rules and took their false alerts
  from 3.0 a minute to 0.7.

We picked these settings after looking at these clips, so they're tuned to them. That's why the whole table
is here and not only the last row. The detectors themselves never saw their test place, and neither did the GRU.

### Speed

Median over 30 frames of a library clip on an Apple M1 Max, after a few warm-up frames, 1080p input processed
at 640 wide:

```bash
python scripts/benchmark_speed.py
```

| step | time |
|---|---|
| decode one 1080p frame (all 30 fps get decoded) | 2.5 ms |
| fast detector, Mac GPU (`mps`) | 71 ms |
| fine-tuned detector (3 classes), Mac GPU | 38 ms |
| person check, only on frames where something is missing | 71 ms |
| big detector, Mac GPU | 162 ms |
| fast detector, CPU only | 356 ms |
| ResNet18 appearance for two objects, Mac GPU | 11 ms |
| camera check (SIFT + matching + RANSAC), every 5th frame | 39 ms |

The whole demo on our three sample clips, drawing and video writing included, ran at 4.6 to 8.2 processed frames
a second with the fine-tuned detector. The slow one is the clip where Murad sits in front of the backpack,
because the person check runs on every frame where something is missing. We process 10 frames per second of
video, so that's about half to 0.8x real time. CPU only, the whole demo ran at 0.8 frames a second.

## Setup

We used Python 3.12. The first run downloads pretrained weights from PyTorch into `~/.cache/torch`: the
default MobileNet Faster R-CNN (74 MB) and ResNet18 (45 MB). A GPU gets used when there is one. On an
M-series Mac the detector runs about 5x faster on `mps` than on the CPU (71 ms vs 356 ms a frame).

For **macOS 13 on Apple silicon**, follow [RUN_MACOS.md](RUN_MACOS.md). It uses the tested
`requirements-macos.txt` dependency versions and runs the demo with `--device cpu`.

```bash
pip install -r requirements.txt
```

```bash
python -m pytest -q
```

The tests use a fake detector, so they run without downloading anything.

## Try it in two minutes

No recording needed. This makes a 16-second test clip where a gray stand-in for a person walks in front of a cup (nothing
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
python scripts/run_demo.py --video sample_clips/library_backpack_removed_1.mp4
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
frame), and `events.csv` (only the changes). Add `--no-camera-check` if the camera is fixed, and
`--method gru --checkpoint models/gru_five_places.pt` to show the GRU's answers instead of the rules. That
checkpoint is the GRU trained on all 46 of our clips, so it works without training anything. On our objects,
add `--detector-checkpoint models/detector_five_places.pt`. Download it from the
[submission ZIP](https://drive.google.com/file/d/1Vw1uuZxrJppDpAAFHcQHWLWjMTCfzwGW/view)
and copy it into `models/`, or rebuild it with the fine-tuning instructions below.

## Label the clips

One command per recording. It opens the video, asks in the terminal what happens to each object, and
walks you through marking the boxes and times right on the video.

```bash
python scripts/label_clips.py --video ../clips/library_backpack_removed_1.MOV --location library --setting indoor --split train
```

`--setting` and `--split` are only needed the first time you use a location. After that the script
remembers them, so every clip from one place stays in the same split and the test locations never leak
into training. Messed something up? Run it again on the same video, it replaces that clip's labels.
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

That last one saves every detection it makes, so the detector tables can be redone without the videos, the
frames, or the 76 MB detectors, from the copy we shipped:

```bash
python scripts/evaluate_detector.py --detections results/detector_detections.json
```

Then run `extract_sequences.py` once per place with `--detector-checkpoint models/detector_test_<place>.pt
--out-dir outputs/seq_<place>`, and score them together:

```bash
python scripts/crossval.py --fold-sequences courtyard=outputs/seq_courtyard library=outputs/seq_library lounge=outputs/seq_lounge --out-dir outputs/crossval_finetuned
```

The detectors are 76 MB each, so they're not in git. The submission zip has the demo detector,
`detector_five_places.pt`, trained on all five places with zoom-out:

```bash
python scripts/finetune_detector.py --labels data/all/detector_boxes.csv --frames-dir outputs/detector_frames_all --train-locations courtyard library lounge woodroom quad --zoom-out 0.4 --out models/detector_five_places.pt
```

That needs `data/all/detector_boxes.csv`'s frames, made by `make_detector_labels.py` with `--clips data/all/clips.csv
--objects data/all/objects.csv --resting data/all/resting_boxes.csv --out data/all/detector_boxes.csv --frames-dir
outputs/detector_frames_all` (all 46 videos needed). The per-place detectors for the five-place test are the
same command with four places and `--out models/zoom/detector_test_<place>.pt`. The demo GRU is
`python scripts/train_gru.py --all-clips --sequences-dir results/sequences5_zoom/all_places --out-dir outputs/gru_five_places`.

To redo the table of everything we tried, and the five GRU seeds, from the sequences in `results/`:

```bash
python scripts/ablation.py
```

```bash
python scripts/gru_seeds.py --fold-sequences courtyard=results/sequences/courtyard library=results/sequences/library lounge=results/sequences/lounge
```

GRU training settings: SGD with learning rate 0.05, momentum 0.9, weight decay 5e-4, batch size 16, 60 epochs,
GRU hidden size 32, seed 480. The cross-entropy loss is weighted by 1 / how often each state shows up,
because almost every frame is "unchanged" and without the weights the network can score low loss by
never reporting anything.

## Two more places, filmed after we froze everything

Every setting above was picked while looking at our 30 clips, so those numbers can't tell us how the system
does somewhere new. So we filmed 16 more clips in two places we'd never filmed, a wood-paneled room (indoor)
and a stone bench on a quad (outdoor), 8 each. Besides the five usual kinds, each place has a bumped camera,
two look-alike bottles, and a second backpack set on top of ours for a few seconds. We also swapped in a white
metal bottle the detector had never seen. The labels are in `data/fresh/` (see `data/README.md`).

### First, nothing changed

`scripts/fresh_test.py` runs the new clips through the detector and GRU trained on the first 30 clips, with the
settings as they were. It trains nothing and refuses to run if a "new" place is already in
`data/clips.csv`.

| | rules | GRU |
|---|---|---|
| clips right, out of 16 | 8 | 8 |
| wood room (8) | 7 | 7 |
| quad (8) | 1 | 1 |
| tracker never found the changed object | 7 | 7 |

That's the one clean held-out number we have, and it found two real problems:

- **The camera bump.** The camera check caught it, but the affine fit put the bottle 55 px from where it was,
  so the rules called it moved. A bump mostly turns the phone, and a turning camera is a homography. We went
  back to the homography from Assignment 02, this time with Hartley's normalization, and it's within 2 px.
  With the same detector and GRU that made the wood room 8 of 8 (`results/fresh_homography/`). We changed it
  after seeing this clip, so 9 of 16 isn't a held-out number anymore. The 8 is.
- **The quad.** The objects there are tiny, the bottle is about 16 x 47 px at our 640-wide processing size, and
  the detector never saw them. Even a detector trained on the other four places found no bottle or book
  at the quad at confidence 0.05.

### Then, training on all five places

Same leave-one-place-out test as before, now with 5 places and all 46 clips: each place gets tested by a
detector fine-tuned on the other four and a GRU trained on the other four.

For the quad we added one augmentation to the detector training (`--zoom-out 0.4`): half the frames get shrunk
to 40 to 100% of their size and pasted on a plain canvas, so the detector also practices on small objects. We
picked it after seeing the quad fail, so we reran every fold with it, not only the quad.

| | rules | GRU | rules, zoom-out | GRU, zoom-out |
|---|---|---|---|---|
| clips right, all 46 | 37 | 36 | **44** | **44** |
| first 30 clips | 29 | 28 | 29 | 29 |
| 16 new clips | 8 | 8 | 15 | 15 |
| tracker never found the changed object | 8 | 8 | 1 | 1 |
| clips right with no alert on any other object | 31 | 27 | **35** | 32 |
| same, first 30 clips | 25 | 21 | 21 | 19 |
| per-frame macro-F1 | 0.90 | 0.82 | 0.88 | 0.85 |
| per-frame macro-F1, the labeled objects only | 0.96 | 0.94 | 0.95 | **0.97** |
| false alerts per minute on clips where nothing changed | 1.5 | 5.2 | **0.6** | 0.8 |

Zoom-out fixed most of the quad (1 of 8 to 7 of 8) and cut false alerts. The cost is on the first 30
clips: more small boxes means more short-lived clutter, so fewer of those clips are free of any extra alert.

The two clips both methods still miss: one courtyard "book added" (missed by every version we ever ran), and
the quad clip with the bag on top. That one fails the way we expected, since the system only knows people as
things that block. In the wood-room version it counts as right, but for the wrong reason: the pink bag sits
where ours was and gets matched as our bag. Both look-alike clips work: on the quad the bottle that moved gets
called moved and its twin stays unchanged, and in the wood room the second bottle gets reported as new.

Over five GRU seeds without zoom-out (`results/gru_seeds5/`), the GRU averaged 35.8 ± 0.4 clips right.

To redo these from the saved sequences, no videos needed:

```bash
python scripts/fresh_test.py --skip-extract --sequences-dir results/fresh_frozen/sequences --out-dir outputs/fresh
```

```bash
python scripts/crossval.py --objects data/all/objects.csv --gru-dir results/crossval5_zoom --out-dir outputs/five_places_zoom --fold-sequences courtyard=results/sequences5_zoom/courtyard library=results/sequences5_zoom/library lounge=results/sequences5_zoom/lounge woodroom=results/sequences5_zoom/woodroom quad=results/sequences5_zoom/quad
```

The first prints 8/16 for both methods, the second 44/46. Swap `sequences5_zoom` for `sequences5` and
`crossval5_zoom` for `crossval5` to get the run without zoom-out (37 and 36).

### Labeling more places

For copies of the 16 new clips that still have their original phone names, this table maps them to the
filenames expected by the project. Clips already using the names on the right need no renaming. Use the
`.MOV` extension shown below for compatibility with Linux:

| phone file | name in `data/fresh/clips.csv` |
|---|---|
| `IMG_3346` | `woodroom_bottle_still_1.MOV` |
| `IMG_3347` | `woodroom_bottle_moved_1.MOV` |
| `IMG_3349` | `woodroom_backpack_removed_1.MOV` |
| `IMG_3350` | `woodroom_backpack_blocked_1.MOV` |
| `IMG_3351` | `woodroom_book_added_1.MOV` |
| `IMG_3352` | `woodroom_camera_bump_1.MOV` |
| `IMG_3353` | `woodroom_lookalike_1.MOV` |
| `IMG_3354` | `woodroom_backpack_objblocked_1.MOV` |
| `IMG_3356` | `quad_bottle_still_1.MOV` |
| `IMG_3357` | `quad_bottle_moved_1.MOV` |
| `IMG_3358` | `quad_backpack_removed_1.MOV` |
| `IMG_3359` | `quad_backpack_blocked_1.MOV` |
| `IMG_3360` | `quad_book_added_1.MOV` |
| `IMG_3361` | `quad_camera_bump_1.MOV` |
| `IMG_3362` | `quad_lookalike_1.MOV` |
| `IMG_3363` | `quad_backpack_objblocked_1.MOV` |


Put the new videos in the same `clips/` folder as the others and label them into their own folder, so they never
mix with the first 30:

```bash
python scripts/label_clips.py --data-dir data/fresh --video ../clips/woodroom_bottle_moved_1.MOV --location woodroom --setting indoor --split test
```

A bumped-camera clip gets the event `camera` (you mark when the stand got bumped), and in a look-alike clip both
bottles get a row. Then `python scripts/fresh_test.py` with the videos in place.

## Smoke test on synthetic clips

Before we had real clips we needed to know every step runs, so this makes 15 fake ones (5 clip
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
  around 100,000 next to numbers equal to 1 in the same matrix, and the eigenvector of A^T A comes out mostly
  rounding error. The standard fix is Hartley's normalization (move the points to zero mean and an average
  distance of sqrt(2) before the fit), which we skipped at first and switched to an affine fit instead. The
  first real bump we filmed showed that was the wrong call: after the wood-room bump the affine fit put the
  bottle 55 px from where it was, more than half its box, so the rules called it moved. With the
  normalization added back, the homography puts it within 2 px. `scene_memory/geometry.py` has both.
- **A moving object can look like a moving camera.** A textured object carried across the frame had more
  SIFT matches than the background, so RANSAC picked the object's motion as the winner. Masking out object
  boxes before matching fixed it, and a test checks it stays fixed.
- **The detector renames things.** The same cup came back as "cup" one frame and "bowl" the next, which made
  it look missing. Now a different name still counts as the same object, but only when the box overlaps and
  the crop looks the same.

- **The detector was the weak link.** With the stock detector, 10 clips failed because it never found the
  object. Fine-tuning on our own objects took that to 2.
- **Standing in front of something looked like taking it.** Murad stood in front of the backpack for 2.8 to
  7.3 seconds, mostly longer than the 2 s missing timer. Checking for a person in the spot fixed all 5 of those clips.
- **Chairs and shelf books looked like changes.** With every class on, Murad and others walking past furniture
  produced most of the false alerts. Remembering only things people carry fixed most of it.
- **Our own file names were wrong.** 6 of 30 clips don't show what the name says. Labeling from the frames
  caught it; labeling from the names would have graded the system against the wrong answers.

## Limitations

- The homography covers a camera that turns in place or a flat scene. Walking around with the camera breaks it.
  Frames where the background match is too weak are marked "camera uncertain", and the rules don't make any new
  calls on those frames.
- Finding a moved object again depends on it still looking the same (similarity of at least 0.8). If that
  fails, it shows up as "not visible" at the old spot plus a "new" object at the new one.
- The stock detector only remembers the COCO classes in `scene_memory/config.py`, and mostly misses a
  backpack lying flat. The fine-tuned one fixes that but only knows our backpack, bottle, and book.
- One outdoor "book added" clip in the courtyard still fails in every version we ran.
- Only people count as something in front of an object. A bag set in front of ours makes ours look gone, and in
  the wood room the bag on top got matched as ours instead.
- If a person stands in front of an object and it is taken during that time, the person check holds the
  alert until they step away.
- New-object reports are still the weakest output: 6 right out of 17 reports on all 46 clips. Most of the fake
  ones are short-lived detections near people.
- Only the objects that change are labeled. Every other object is assumed to stay put, so the per-frame scores
  on those objects rest on that guess.
- We picked the settings after seeing the first 30 clips, and the homography and zoom-out after seeing the new
  16. The only clean held-out number is the frozen 8 of 16.
- 46 clips in 5 places is still small, and each place has only one camera bump and one look-alike clip.
- Each GRU fold trains on sequences from a detector that was fine-tuned on those same training clips, so its
  training inputs are a little cleaner than its test inputs.
- The proposal's 1D temporal-convolution baseline ("if time permits") isn't implemented, and neither are the
  SceneDiff and TAO evaluations.

## Files

| file | what it does |
|---|---|
| `scene_memory/config.py` | every threshold, with the reason for its value |
| `scene_memory/geometry.py` | homography (normalized DLT), affine least squares, and RANSAC, from our Assignment 02 |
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
| `scripts/ablation.py` | redoes the table of everything we tried, from `results/ablation/` |
| `scripts/gru_seeds.py` | the final test with five GRU seeds, mean and standard deviation |
| `scripts/benchmark_speed.py` | time per pipeline step |
| `scripts/fresh_test.py` | frozen test on places filmed after every setting was fixed |
| `models/gru_five_places.pt` | the GRU trained on all 46 clips, for the demo |
| `models/gru_all_clips.pt` | the GRU trained on the first 30 clips, used by the frozen test on the new places |
| `results/sequences/<place>/` | every clip's object sequences, from the detector that never saw `<place>` |
| `results/sequences/all_places/` | the same from the detector trained on all three places, what `gru_all_clips.pt` learned from |
| `results/gru_folds/fold_<place>/` | the GRU tested on `<place>`, with its training log |
| `results/detector_results.json` | the numbers behind the detector recall tables |
| `results/detector_detections.json` | every box each detector found on the labeled frames |
| `results/ablation/` | the object sequences behind each row of the table of everything we tried |
| `results/gru_seeds/` | the five-seed results |
| `results/fresh_frozen/`, `results/fresh_homography/` | the new places run with the first-30 models, before and after the camera fix |
| `results/sequences5/<place>/`, `results/crossval5/` | five-place test without zoom-out: sequences and fold GRUs |
| `results/sequences5_zoom/<place>/`, `results/crossval5_zoom/` | five-place test with zoom-out, and `all_places/` behind the demo GRU |
| `results/gru_seeds5/` | five GRU seeds on the five-place test without zoom-out |
| `data/fresh/`, `data/all/` | labels for the 16 new clips, and all 46 together |
| `scripts/make_synthetic_clips.py` | fake clips for the smoke test |
