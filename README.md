# Remembering Changes in a Scene from Video

CPSC 4800/5800 Introduction to Computer Vision, Fall 2026 — Murad Abdukholikov and Alláh-u-Abhá Rodrigues

A camera watches a scene, remembers the objects it saw, and reports when an object **moves**, is
**no longer visible**, or a **new** object appears. It keeps each object's original position separate
from its current one, so it can show where the object was and where it is now. Two change detectors
read the same tracked observations: fixed **rules** (baseline) and a **GRU** trained on labeled clips.

## How it works

```
video frame
  ├─ camera check: SIFT features + RANSAC affine fit vs. the first frame        (lectures 8, 9, 11)
  ├─ object detector: pretrained Faster R-CNN (COCO), keeps movable classes    (lecture 14)
  ├─ appearance: ResNet18 feature of each crop                                 (lectures 12-13)
  ├─ memory matching: same class, and box IoU or appearance similarity          (lecture 14)
  │     saved record = class, original box, last box, appearance, last seen time
  ├─ features x_t: normalized box, shift from original, similarity, score, visible
  └─ change state per object: unchanged / moved / not_visible
        rules: thresholds on shift and missing time        GRU: h_t = GRU(x_t, h_{t-1}) -> linear
```

| file | what it does |
|---|---|
| `scene_memory/config.py` | every threshold, with the reason for its value |
| `scene_memory/geometry.py` | affine least squares + RANSAC (from our Assignment 02) |
| `scene_memory/camera_motion.py` | did the camera move since the first frame? |
| `scene_memory/detector.py` | torchvision Faster R-CNN wrapper |
| `scene_memory/appearance.py` | ResNet18 crop features, cosine similarity |
| `scene_memory/memory.py` | saved objects, greedy matching, confirming new objects |
| `scene_memory/features.py` | the per-frame observation x_t |
| `scene_memory/rules.py` | rule-based change detector (baseline) |
| `scene_memory/gru_model.py` | GRU change detector |
| `scene_memory/pipeline.py` | one frame in, one state per object out |
| `scene_memory/annotations.py` | reading labels, ground truth per frame |
| `scene_memory/metrics.py` | precision / recall / macro-F1, false alerts, delay |
| `scripts/run_demo.py` | run on a video or webcam, save annotated video + CSVs |
| `scripts/extract_sequences.py` | run the tracker over annotated clips once, save sequences |
| `scripts/train_gru.py` | train the GRU, keep the best validation checkpoint |
| `scripts/evaluate.py` | rules vs. GRU on the held-out test locations |
| `scripts/make_synthetic_clips.py` | fake clips for a smoke test of the whole pipeline |

## Setup

Python 3.12. The first run downloads pretrained weights from PyTorch into `~/.cache/torch`: the
default MobileNet Faster R-CNN detector (74 MB) and ResNet18 (45 MB); `--detector
fasterrcnn_resnet50_fpn_v2` downloads a larger detector. A GPU is used when available (`--device
cpu` to force CPU); on an M-series Mac the detector runs about 8x faster on `mps` than on the CPU.

```bash
pip install -r requirements.txt
python -m pytest -q
```

The tests use a fake detector, so they run without downloads.

## Run the demo

```bash
python scripts/run_demo.py --video path/to/clip.mp4
```

```bash
python scripts/run_demo.py --video 0 --show
```

```bash
python scripts/run_demo.py --before before.mp4 --after after.mp4
```

Outputs go to `outputs/demo/`: `annotated.mp4` (gray box = original position, green = unchanged,
orange = moved, red = not visible, blue = new), `states.csv` (every object every frame), and
`events.csv` (only the changes). Add `--no-camera-check` for a camera you know is fixed (faster),
and `--method gru --checkpoint outputs/gru/best.pt` to use the trained GRU.

## Train and evaluate

Label the clips as described in [data/README.md](data/README.md), then:

```bash
python scripts/extract_sequences.py --clips data/clips.csv --objects data/objects.csv --out-dir outputs/sequences
```

```bash
python scripts/train_gru.py --sequences-dir outputs/sequences --out-dir outputs/gru
```

```bash
python scripts/evaluate.py --sequences-dir outputs/sequences --checkpoint outputs/gru/best.pt --split test
```

`train_gru.py` writes `outputs/gru/training_log.csv` (loss and validation macro-F1 per epoch) and
`best.pt`. `evaluate.py` writes `outputs/results/results_test.{json,md}`.

Default training settings (Implementation Details): SGD, lr 0.05, momentum 0.9, weight decay 5e-4,
batch size 16, 60 epochs, GRU hidden size 32, cross-entropy weighted by inverse state frequency,
seed 480.

## Smoke test on synthetic clips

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

This only checks that every step runs. The synthetic numbers are not results.

## Known limitations

- The camera check fits an affine transform (lecture 9), which describes a tripod bump or small pan.
  We tried a homography first, but its eigenvector fit was numerically unstable on raw pixel
  coordinates (see `geometry.py`). Walking with the camera breaks the affine assumption. Frames
  with too few RANSAC inliers are marked "camera uncertain", and the rules make no new claim on them.
- Re-identification after a move depends on appearance similarity ≥ 0.8. If it fails, the moved
  object shows up as "not visible" at the old spot plus a "new" object at the new spot.
- Only the COCO classes listed in `config.py` are remembered (people and cars are ignored on purpose).
- The 1D temporal-convolution baseline from the proposal ("if time permits") is not implemented.
