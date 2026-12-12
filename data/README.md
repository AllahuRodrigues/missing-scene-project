# Data format

Videos are not committed (too large). Put recordings in `data/videos/` and label each one with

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
| `location` | one of the 8 campus locations |
| `setting` | `indoor` or `outdoor` |
| `split` | `train`, `val`, or `test`. The split goes by location, so every clip from one location is in the same split (4 train, 2 val, 2 test locations, each with indoor and outdoor). Test locations are never used for tuning thresholds or picking a checkpoint. |

## `objects.csv`, one row per annotated object

| column | used for | meaning |
|---|---|---|
| `clip_id`, `object_id` | all | which clip; any name for the object (`bag1`) |
| `class_name` | all | what it is (`backpack`); for reference, matching does not require the detector to agree |
| `event` | all | `none`, `moved`, `removed`, `occluded`, or `new` |
| `x1,y1,x2,y2` | all except `new` | where the object is at the start |
| `pickup_time` | moved, removed | someone starts carrying it (frames from here until `change_time` are not graded) |
| `change_time` | moved, removed, new | set down at the new spot / gone from view / first appears |
| `final_x1..final_y2` | moved, new | where it ends up |
| `block_start`, `block_end` | occluded | when something is in front of it |

Only objects that change need a row. Anything not annotated is assumed to stay where it was. That
holds because each staged clip contains one planned change. Occluded objects count as **unchanged**,
because the object never left; reporting it as gone is a false alert.

Ground truth per frame, from `scene_memory/annotations.py::label_at`:

| event | before `change_time` | `pickup_time`..`change_time` | after |
|---|---|---|---|
| none / occluded | unchanged | n/a | unchanged |
| moved | unchanged | not graded | moved |
| removed | unchanged | not graded | not_visible |
| new | evaluated by the new-object check, not per frame |

The proposal plans 5 clip types × 8 locations (moved, removed/taken out of view, temporary
obstruction, new object, no change), 10–20 s each.

`data/synthetic/` (made by `scripts/make_synthetic_clips.py`) is a working example of both files.

## Files for fine-tuning the detector

- `resting_boxes.csv` (clip_id, class_name, x1, y1, x2, y2): one box per clip for every object that just sits
  there, in original video pixels. The object that changes isn't in here, it's in `objects.csv`.
- `detector_boxes.csv`, made by `scripts/make_detector_labels.py`: one row per object per labeled frame
  (clip_id, location, time_s, frame, class_name, x1, y1, x2, y2), boxes in 640-wide pixels. The frames
  themselves go to `outputs/detector_frames/`.
