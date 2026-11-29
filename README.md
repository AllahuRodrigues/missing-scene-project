# Remembering Changes in a Scene from Video

CPSC 4800/5800 Introduction to Computer Vision, Fall 2026. Murad Abdukholikov and Alláh-u-Abhá Rodrigues.

An object detector can tell you there's a backpack in the frame. What it can't tell you is that the same
backpack was next to the chair a minute ago. Every frame is brand new to it.

So we built a camera that remembers. It watches a scene, saves every object it sees, and tells you when one
moves, disappears, or shows up for the first time. The key idea is that it keeps where each object started
separately from where it is now, so it can literally show you "it was here, now it's there."

![The demo after a cup was moved: a faded ghost of the cup stays where it was, an arrow points to where it is now, and the memory panel on the right lists it as moved](docs/demo_frame.jpg)

*From one of our synthetic test clips (a coffee cup photo on a table). The camera also pans slowly in this
clip, and the "was here" ghost still lands in the right spot because positions are corrected for camera motion.*

## What you see when it runs

- **Ghosts.** When something moves or goes missing, a faded picture of it stays where it used to be.
- **The memory panel** on the right lists every object the system remembers, with a picture, its state, and
  when it was last seen. Recent changes show up underneath with timestamps.
- **A summary poster** at the end of every run: the scene at the start next to the scene now, plus the list
  of every change. We made it for the slides, and it's pretty much the one-picture version of the project.

![Summary poster: the start frame on the left, the current frame with the moved cup on the right, and the list of changes below](docs/summary_example.jpg)

## How it works

Every frame goes through the same steps:

1. **Find the objects.** A pretrained Faster R-CNN (the two-stage detector from lecture 14) gives boxes and
   class names. We only keep things that get moved around, like backpacks, bottles, laptops, chairs, and bikes.
   People and cars are ignored on purpose, otherwise every person walking by would count as a change.
2. **Check if the camera moved.** If someone bumps the tripod, every object shifts in the image even though
   nothing really moved. So we match SIFT features on the background against the first frame (lecture 8) and
   fit an affine transform with RANSAC (lectures 9 and 11), using our own code from Assignment 02. Keypoints
   inside object boxes are left out, since the objects are exactly the things that might move on their own.
3. **Describe each object.** Each crop goes through ResNet18 (lectures 12 and 13, same network as Exercise 05)
   to get a 512-number description of how it looks.
4. **Match against memory.** A detection is the same object if its box overlaps where we last saw it (IoU),
   or if it's somewhere else but looks the same (appearance similarity). That second case is what catches
   a moved object. A new object has to show up 3 frames in a row before we save it, so one flicker from
   the detector doesn't turn into a fake "new object."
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

## Setup

We used Python 3.12. The first run downloads pretrained weights from PyTorch into `~/.cache/torch`: the
default MobileNet Faster R-CNN (74 MB) and ResNet18 (45 MB). A GPU gets used when there is one. On an
M-series Mac the detector runs about 8x faster on `mps` than on the CPU, around 10 processed frames a second.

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

It should print `moved` around 6.4 s, `new object` around 9.2 s, and `not visible` around 14.3 s. Open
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
`--method gru --checkpoint outputs/gru/best.pt` to show the GRU's answers instead of the rules.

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

## Limitations

- Walking around with the camera breaks the affine assumption. Frames where the background match is too weak
  are marked "camera uncertain", and the rules don't make any new calls on those frames.
- Finding a moved object again depends on it still looking the same (similarity of at least 0.8). If that
  fails, it shows up as "not visible" at the old spot plus a "new" object at the new one.
- Only the COCO classes listed in `scene_memory/config.py` get remembered.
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
| `scripts/evaluate.py` | rules vs GRU on the held-out locations |
| `scripts/make_synthetic_clips.py` | fake clips for the smoke test |
