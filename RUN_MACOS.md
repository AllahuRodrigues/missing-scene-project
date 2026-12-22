# Setup for macOS 13 on Apple silicon

The main `requirements.txt` pins PyTorch 2.14.1 and torchvision 0.29.1, which require
macOS 14 or newer. This guide uses PyTorch 2.11.0 and torchvision 0.26.0, tested with
Python 3.12 on macOS 13. The source code is the same for both installations.

## Create a Python environment

Install Python 3.12 if it is not available, then open a terminal in the project
folder and run:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-macos.txt
```

The installation needs internet access. In a new terminal, run
`source .venv/bin/activate` again before using the commands below.

## Check the installation and run the demo

```sh
python -m pytest -q
python scripts/make_synthetic_clips.py
python scripts/run_demo.py --video data/synthetic/videos/demo_scene.mp4 --device cpu
```

The tests should report `48 passed`. The demo should report a move around 6.4 s,
a new object around 9.9 s, and a missing object around 14.4 s. Its outputs are
`outputs/demo/annotated.mp4`, `summary.png`, `events.csv`, and `states.csv`.

The first demo run downloads pretrained Faster R-CNN and ResNet18 weights into
`~/.cache/torch`; later runs reuse them. These downloads need internet access.
Use `--device cpu` on this setup. Add `--show` to display a live video window;
processing can take longer than the clip's playback duration.

## Use a real video

```sh
python scripts/run_demo.py --video /path/to/video.MOV --device cpu --out-dir outputs/my-video
```

This command uses the stock pretrained detector. To use the detector fine-tuned
on the project's backpack, bottle, and book, download the
[submission ZIP containing the detector and sample clips](https://drive.google.com/file/d/1Vw1uuZxrJppDpAAFHcQHWLWjMTCfzwGW/view),
extract it, and copy `models/detector_five_places.pt` and `sample_clips/` into the
project folder. Then run:

```sh
python scripts/run_demo.py --video sample_clips/library_backpack_removed_1.mp4 --detector-checkpoint models/detector_five_places.pt --device cpu --out-dir outputs/demo_removed
```

A GitHub clone or source-only repository ZIP does not include that detector or
the sample videos. The synthetic demo and the saved-sequence evaluation commands
in the main README work without them.
