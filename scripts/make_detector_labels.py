'''
Turns our clip labels into detector training boxes, since the camera never moves and still objects keep one box.
Skips frames where the object is carried, a person covers it, or the camera moved, and writes
data/detector_boxes.csv and the frames. For all 46 clips, point --clips, --objects, --resting, --out at data/all/.

    python scripts/make_detector_labels.py
'''
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from scene_memory.annotations import load_clips, load_object_annotations
from scene_memory.camera_motion import CameraMotionChecker
from scene_memory.config import Config
from scene_memory.detector import ObjectDetector, pick_device


SAMPLE_EVERY_SECONDS = 0.5
WIDTH, HEIGHT = 640, 360
# slack around every labeled time since we only read those off the video to about a third of a second
MARGIN = 0.3


def parse_args():
    parser = argparse.ArgumentParser(description='Make detector training boxes from our clip labels')
    parser.add_argument('--clips', default='data/clips.csv')
    parser.add_argument('--objects', default='data/objects.csv')
    parser.add_argument('--resting', default='data/resting_boxes.csv')
    parser.add_argument('--out', default='data/detector_boxes.csv')
    parser.add_argument('--frames-dir', default='outputs/detector_frames')
    return parser.parse_args()


def changing_object_box(annotation, t):
    '''
    Gives the changing object's box at time t and whether the frame can be labeled

    Arg(s):
        annotation : ObjectAnnotation
        t : float seconds
    Returns:
        numpy[float] or None : where it sits at time t, None if it's not there
        bool : False when the object is in someone's hands or blocked
    '''
    event = annotation.event
    if event == 'camera' and t >= annotation.change_time - MARGIN:
        return None, False                       # the camera got bumped, so every fixed box is wrong from here
    if event == 'new':
        if t < annotation.change_time - MARGIN:
            return None, True                    # not added yet, so no box is the right label
        if t < annotation.change_time + MARGIN:
            return None, False                   # half put down, no box would be right
        return annotation.final_box, True
    if event == 'occluded' and annotation.block_start - MARGIN <= t <= annotation.block_end + MARGIN:
        return None, False
    if event in ('moved', 'removed') and t >= annotation.pickup_time - MARGIN:
        if t < annotation.change_time + MARGIN:
            return None, False                   # in someone's hands, no box would be right
        return (annotation.final_box if event == 'moved' else None), True
    return annotation.box, True


def covered_by_person(box, people):
    area = max((box[2] - box[0]) * (box[3] - box[1]), 1.0)
    for p in people:
        overlap = max(0.0, min(box[2], p[2]) - max(box[0], p[0])) * max(0.0, min(box[3], p[3]) - max(box[1], p[1]))
        if overlap / area >= 0.25:
            return True
    return False


def main():
    args = parse_args()
    clips = load_clips(args.clips)
    annotations = load_object_annotations(args.objects)
    resting = {}
    with open(args.resting, newline='') as handle:
        for row in csv.DictReader(handle):
            resting.setdefault(row['clip_id'], []).append(
                (row['class_name'], np.array([float(row[k]) for k in ('x1', 'y1', 'x2', 'y2')])))

    # stock detector just for people, a person in front would make the resting boxes wrong
    people_finder = ObjectDetector('fasterrcnn_mobilenet_v3_large_fpn', 0.5, ('person',), pick_device())
    os.makedirs(args.frames_dir, exist_ok=True)
    rows, kept, skipped = [], 0, 0

    for clip in clips:
        # skip instead of crash, so a partial copy of the videos still runs
        if not os.path.exists(clip.video):
            print('skipping {}: video not found at {}'.format(clip.clip_id, clip.video))
            continue
        # a look-alike clip has two labeled objects, so every one of them adds a box
        clip_annotations = annotations.get(clip.clip_id, [])
        capture = cv2.VideoCapture(clip.video)
        # our boxes only hold while the camera stays put, and one quad clip drifted 30 px with nobody touching it
        camera = CameraMotionChecker(Config())
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        step = int(round(SAMPLE_EVERY_SECONDS * fps))
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % step == 0:
                t = index / fps
                scale = WIDTH / frame.shape[1]
                small = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
                boxes, usable = list(resting.get(clip.clip_id, [])), True
                for annotation in clip_annotations:
                    box, ok_here = changing_object_box(annotation, t)
                    usable = usable and ok_here
                    if box is not None:
                        boxes.append((annotation.class_name, box))
                if index == 0:
                    camera.set_reference(small, [b * scale for _, b in boxes])
                elif camera.check(small, [b * scale for _, b in boxes]).moved:
                    usable = False
                people = [d.box / scale for d in people_finder.detect(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))]
                if not usable or any(covered_by_person(b, people) for _, b in boxes):
                    skipped += 1
                else:
                    name = '{}_{:05.1f}.jpg'.format(clip.clip_id, t)
                    cv2.imwrite(os.path.join(args.frames_dir, name), small, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    kept += 1
                    for class_name, b in boxes:
                        rows.append([clip.clip_id, clip.location, '{:.2f}'.format(t), name, class_name,
                                     *['{:.1f}'.format(v * scale) for v in b]])
            index += 1
        capture.release()

    # stop before overwriting the shipped labels with an empty file
    if kept == 0:
        sys.exit('no videos found, so no frames were labeled and {} was left as it is. Put the 30 videos in '
                 '../clips/ first.'.format(args.out))

    with open(args.out, 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['clip_id', 'location', 'time_s', 'frame', 'class_name', 'x1', 'y1', 'x2', 'y2'])
        writer.writerows(rows)
    print('{} frames labeled, {} skipped (carried, blocked, a person in front, or the camera moved), '
          '{} boxes -> {}'.format(kept, skipped, len(rows), args.out))


if __name__ == '__main__':
    main()
