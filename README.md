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

We recorded 30 clips in 3 places on campus and tested on each place with a model that never saw it. When the
detector found the object, the GRU got the clip right 19 out of 20 times (the rules 18). Full numbers are in
[Results](#results-on-our-30-clips), including everything that didn't work.

## What you see when it runs

- **Ghosts.** When something moves or goes missing, a faded picture of it stays where it used to be.
- **The memory panel** on the right lists every object the system remembers, with a picture, its state, and
  when it was last seen. Recent changes show up underneath with timestamps.
- **A summary poster** at the end of every run: the scene at the start next to the scene now, plus the list
  of every change. We made it for the slides, and it's pretty much the one-picture version of the project.

![Summary poster for the lounge clip: the start frame on the left, the end frame with the moved bottle on the right, and the list of changes below](docs/real_summary.jpg)

## How it works

Every frame goes through the same steps:

1. **Find the objects.** A pretrained Faster R-CNN (the two-stage detector from lecture 14) gives boxes and
   class names. We only keep things people carry, like backpacks, bottles, books, laptops, and bikes, at
   confidence 0.4 or more and not tiny (under 600 px at 640 wide). People, cars, chairs, and plants are
   ignored on purpose, otherwise every person walking by and every chair in the room becomes a "change".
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
5. **Decide the state.** For every remembered object: unchanged, moved, or not visible.

Step 5 is where the actual question of the project is.

## The question we're answering

Telling "gone" apart from "someone is standing in front of it" is the hard part. Two ways to decide:

- **Rules (our baseline).** Moved means the center shifted more than half the box diagonal for 3 frames
  in a row. Not visible means missing for 2 seconds straight.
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

The proposal set two targets: macro-F1 of at least 0.70 on held-out places (we got 0.83), and the GRU beating
the rules by 0.05 F1 "or fewer false alerts at similar recall." The F1 gap is basically zero, but the GRU
raises 40% fewer false alerts while still catching 91% of the "not visible" frames. That's the second half
of the target. With 30 clips, one clip is 3 percentage points, so treat the GRU-vs-rules gap as a lean,
not a proven win.

Where the GRU actually helps is someone standing in front of the backpack. The rules call "not visible" after
2 seconds no matter what, and people stood there longer than that. The GRU learned to wait it out.

### The real problem is the detector

In 10 of the 30 clips the tracker never saved the object that changed, because the detector didn't find it 3
frames in a row. When it did find the object, the system got 19 out of 20 right. So the memory and the
decisions work, and detection is the bottleneck. We measured it directly, as how often the detector finds the
labeled object (IoU 0.3 or more) in frames where it's sitting in plain view:

| detector | confidence | backpack | bottle | book | all |
|---|---|---|---|---|---|
| MobileNet Faster R-CNN (fast) | 0.6 | 25% | 58% | 65% | 48% |
| MobileNet Faster R-CNN (fast) | 0.4 | 55% | 72% | 68% | 65% |
| ResNet50 Faster R-CNN v2 (big) | 0.4 | 21% | 100% | 100% | 71% |

The backpack is the worst by far. Lying flat on a table, it doesn't look like a COCO "backpack" (those are
mostly on people's backs), so both detectors call it "bench", "bed", "handbag", or nothing. The big detector
nails bottles and books but still not the backpack, and it lets in more junk.

### Everything we tried

Same 30 clips, same leave-one-place-out test for every row. All but the last row ran before we added the
duplicate merging and the one-second rule for new objects.

| detector, confidence, classes | clips right (rules / GRU) | never found the object | per-frame macro-F1 (rules / GRU) | false alerts per min (rules / GRU) | new-object reports (right / total) |
|---|---|---|---|---|---|
| fast, 0.6, all classes (where we started) | 13 / 11 | 16 | 0.66 / 0.64 | 12.5 / 10.5 | 2 / 44 |
| fast, 0.4, all classes | 18 / 20 | 9 | 0.44 / 0.51 | 25.4 / 12.8 | 3 / 86 |
| big, 0.6, all classes | 15 / 15 | 10 | 0.36 / 0.35 | 45.0 / 55.1 | 4 / 82 |
| big, 0.4, all classes | 18 / 15 | 9 | 0.39 / 0.36 | 70.7 / 75.4 | 3 / 113 |
| fast, 0.6, carried only | 13 / 12 | 16 | 0.75 / 0.80 | 6.4 / 1.7 | 2 / 24 |
| fast, 0.4, carried only | 19 / 20 | 9 | 0.80 / 0.82 | 8.8 / 3.7 | 3 / 37 |
| big, 0.4, carried only | 18 / 18 | 9 | 0.62 / 0.61 | 9.8 / 5.1 | 3 / 48 |
| **fast, 0.4, carried only, duplicates merged, 1 s rule (final)** | **18 / 19** | **10** | **0.83 / 0.83** | **5.1 / 3.0** | **2 / 14** |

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

We picked the final setting after looking at these clips, so it's tuned to them. That's why the whole table
is here and not just the last row.

### Speed

Measured on an Apple M1 Max, 1080p input processed at 640 wide:

| step | time |
|---|---|
| decode one 1080p frame (all 30 fps get decoded) | 3.8 ms |
| fast detector, Mac GPU (`mps`) | 79 ms |
| big detector, Mac GPU | 178 ms |
| fast detector, CPU only | 564 ms |
| big detector, CPU only | 3,703 ms |
| ResNet18 appearance for two objects, Mac GPU | 21 ms |
| camera check (SIFT + matching + RANSAC), every 5th frame | 47 ms |
| whole demo, drawing and video writing included | 7.3 processed frames a second |

We process 10 frames per second of video, so the demo runs at about 0.7x real time on this laptop. By the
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
checkpoint is the GRU trained on all 30 of our clips, so it works without training anything.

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
first command and then the leave-one-place-out test:

```bash
python scripts/crossval.py --sequences-dir outputs/sequences --out-dir outputs/crossval
```

The first one runs the detector over every clip once and saves each object's sequence, so training and
the rules-vs-GRU comparison never have to run the detector again. Training keeps the checkpoint with the
best validation macro-F1 and logs every epoch to `outputs/gru/training_log.csv`. Evaluation writes
`outputs/results/results_test.json` and a table in `results_test.md`.

Training settings: SGD with learning rate 0.05, momentum 0.9, weight decay 5e-4, batch size 16, 60 epochs,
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

- **The detector is the weak link.** See the results: when the detector finds the object the system is
  right 19 out of 20 times, and in 10 clips it never found it.
- **Chairs and shelf books looked like changes.** With every class on, people walking past furniture
  produced most of the false alerts. Remembering only things people carry fixed most of it.
- **Our own file names were wrong.** 6 of 30 clips don't show what the name says. Labeling from the frames
  caught it; labeling from the names would have graded the system against the wrong answers.

## Limitations

- Walking around with the camera breaks the affine assumption. Frames where the background match is too weak
  are marked "camera uncertain", and the rules don't make any new calls on those frames.
- Finding a moved object again depends on it still looking the same (similarity of at least 0.8). If that
  fails, it shows up as "not visible" at the old spot plus a "new" object at the new one.
- Only the COCO classes listed in `scene_memory/config.py` get remembered, and a backpack lying flat on a
  table mostly isn't recognized as one. A detector fine-tuned on our own objects would fix most of the misses.
- New-object reports are still the weakest output: 2 right out of 14. Most of the fake ones are short-lived
  detections near people.
- 30 clips in 3 places is small. One clip is 3 percentage points.
- The proposal's 1D temporal-convolution baseline ("if time permits") isn't implemented.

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
| `models/gru_all_clips.pt` | the GRU trained on all 30 clips, for the demo |
| `scripts/make_synthetic_clips.py` | fake clips for the smoke test |
