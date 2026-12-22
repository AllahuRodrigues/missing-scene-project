# Data format

What's here: labels for our 30 recorded clips, 3 places with 10 clips each (library and lounge indoors, the
courtyard outdoors), plus 16 more clips from 2 new places in `fresh/` (see below). The videos aren't committed.

- [View all 46 clips (Google Drive folder)](https://drive.google.com/drive/folders/1ZvUKFGhJjsPT0F0pjB2_QZYFP0rJFBma)
- [Download all 46 clips (ZIP)](https://drive.google.com/file/d/1vY2h8U8J_i8dHFxJ-548QywqczZJzGCg/view?usp=drive_link)

Place all video files directly in a `clips/` folder next to the project folder, with the filenames expected
by `clips.csv` and `fresh/clips.csv`. Extract any downloaded zip first.

To label a new recording, put it in `data/videos/` and run

```bash
python scripts/label_clips.py --video data/videos/<clip>.mp4 --location <place> --setting indoor --split train
```

which fills in the CSV files below for you (`--setting` and `--split` only the first time for a location).
In the video window: a / d step one frame, j / l jump one second, space plays, b draws a box (drag, then
Enter), t marks the time, q quits without saving. You type the object's name, what it is, and what happens
to it in the terminal. The clip id is the video's file name, so name files like `library_bag_moved_1.mp4`.

The script writes three files:

- `locations.csv`: location, setting, split, so a location can never end up in two splits
- `clips.csv` and `objects.csv`, described below

If you'd rather edit the CSVs by hand, here's the format. Boxes are in pixels of the original video (the
code rescales them), `[x1, y1, x2, y2]` = top-left and bottom-right corners. Times are seconds from the
start of the clip.

## `clips.csv`, one row per recording

| column | meaning |
|---|---|
| `clip_id` | unique name, e.g. `library_bag_moved_1` |
| `video` | path to the video, relative to this CSV |
| `location` | `library`, `lounge`, or `courtyard` |
| `setting` | `indoor` or `outdoor` |
| `split` | `train`, `val`, or `test`, by location: library is train, lounge val, courtyard test. Only `train_gru.py` and `evaluate.py` read it, for one fixed split. Our reported results ignore it and use `crossval.py`, where every location takes a turn as the test set. |

## `objects.csv`, one row per annotated object

| column | used for | meaning |
|---|---|---|
| `clip_id`, `object_id` | all | which clip; any name for the object (`bag1`) |
| `class_name` | all | what it is (`backpack`); for reference, matching does not require the detector to agree |
| `event` | all | `none`, `moved`, `removed`, `occluded`, `new`, or `camera` |
| `x1,y1,x2,y2` | all except `new` | where the object is at the start |
| `pickup_time` | moved, removed | Murad starts carrying it (frames from here until `change_time` are not graded) |
| `change_time` | moved, removed, new, camera | set down at the new spot / gone from view / first appears / the stand got bumped |
| `final_x1..final_y2` | moved, new | where it ends up |
| `block_start`, `block_end` | occluded | when something (a person or another bag) is in front of it |

Only objects that change need a row. Anything not annotated is assumed to stay where it was. That
holds because each staged clip contains one planned change. Occluded objects count as **unchanged**,
because the object never left; reporting it as gone is a false alert.

Ground truth per frame, from `scene_memory/annotations.py::label_at`:

| event | before `change_time` | `pickup_time`..`change_time` | after |
|---|---|---|---|
| none / occluded / camera | unchanged | n/a | unchanged |
| moved | unchanged | not graded | moved |
| removed | unchanged | not graded | not_visible |
| new | evaluated by the new-object check, not per frame |

The proposal planned 64 clips in 8 locations. We recorded 30 in 3: two takes of five clip types per place
(bottle left alone, bottle moved, backpack taken, Murad in front of the backpack, book added), about 15 s
each. Six videos don't show what their file name says, so every label was read off the frames. The real mix
is 6 no change, 5 Murad in front, 8 moved, 7 removed, 4 new. Each clip has one row in `objects.csv`.

## `fresh/`: two more places, filmed after we froze everything

16 clips, 8 in each of two places we hadn't filmed: `woodroom` (indoor, a wood-paneled room) and `quad`
(outdoor, a stone bench in front of a brick building). Same backpack and book as before, but a different bottle
(a white metal one), which the old detector never saw. Each place has the 5 usual kinds plus 3 new ones:

- `camera_bump`: nothing moves, but Murad knocks the phone stand partway through (event `camera`).
- `lookalike`: two white bottles. In the quad one of them gets moved; in the wood room the second one gets
  added next to the first. Both bottles have a row.
- `backpack_objblocked`: a second, pink backpack goes on top of ours for about 7 s, then gets taken away.

The file names here match what happens. The labels were read off gridded frames and 0.25 s contact sheets the
same way as the first 30. `scripts/fresh_test.py` reads this folder.

## `all/`: all 46 clips together

The first 30 and the 16 fresh ones in one set of files, made by stacking `data/*.csv` and `data/fresh/*.csv`
(the video paths are one folder deeper). This is what the 5-place cross-validation trains and tests on.
`all/detector_boxes.csv` comes from `make_detector_labels.py` on these files.

`data/synthetic/` (made by `scripts/make_synthetic_clips.py`) is a working example of both files.

## Files for fine-tuning the detector

- `resting_boxes.csv` (clip_id, class_name, x1, y1, x2, y2): one box per clip for every object that sits
  there, in original video pixels. The object that changes isn't in here, it's in `objects.csv`.
- `detector_boxes.csv`, made by `scripts/make_detector_labels.py`: one row per object per labeled frame
  (clip_id, location, time_s, frame, class_name, x1, y1, x2, y2), boxes in 640-wide pixels. The frames
  themselves go to `outputs/detector_frames/`.
