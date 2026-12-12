'''
Turns our clip labels into box labels for fine-tuning the detector, without clicking on hundreds of frames.

The camera never moves, so an object that's sitting still has the same box in every frame until someone
touches it. For each clip we know:
    - the object that changes (data/objects.csv): its box before it's picked up, and where it ends up
    - the objects that just sit there (data/resting_boxes.csv): one box for the whole clip

So every frame at 2 per second gets the boxes of everything that is sitting still in it. Frames are skipped
when that would be wrong:
    - the changing object is being carried (pickup to set-down) or something is standing in front of it
    - a person covers a quarter or more of any labeled box (the pretrained detector finds the people)
An object that's been taken away or hasn't been added yet simply gets no box.

    python scripts/make_detector_labels.py

Writes data/detector_boxes.csv (boxes in 640-wide pixels, one row per box) and the 640 x 360 frames
into outputs/detector_frames/.
'''
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from scene_memory.annotations import load_clips, load_object_annotations
from scene_memory.detector import ObjectDetector, pick_device


SAMPLE_EVERY_SECONDS = 0.5
WIDTH, HEIGHT = 640, 360
# a little slack around every time we read off the video, since those are accurate to about a third of a second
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
    Arg(s):
        annotation : ObjectAnnotation
        t : float seconds
    Returns:
        numpy[float] or None : where it sits at time t, None if it's not there
        bool : False when the frame can't be labeled at all (object in someone's hands or blocked)
    '''
    event = annotation.event
    if event == 'new':
        if t < annotation.change_time - MARGIN:
            return None, True                    # not added yet: no box, and that's correct
        if t < annotation.change_time + MARGIN:
            return None, False                   # being put down right now
        return annotation.final_box, True
    if event == 'occluded' and annotation.block_start - MARGIN <= t <= annotation.block_end + MARGIN:
        return None, False
    if event in ('moved', 'removed') and t >= annotation.pickup_time - MARGIN:
        if t < annotation.change_time + MARGIN:
            return None, False                   # being carried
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

    # the pretrained detector is only used to find people, so we know which frames to skip
    people_finder = ObjectDetector('fasterrcnn_mobilenet_v3_large_fpn', 0.5, ('person',), pick_device())
    os.makedirs(args.frames_dir, exist_ok=True)
    rows, kept, skipped = [], 0, 0

    for clip in clips:
        annotation = annotations[clip.clip_id][0]
        capture = cv2.VideoCapture(clip.video)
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
                box, usable = changing_object_box(annotation, t)
                boxes = list(resting.get(clip.clip_id, []))
                if box is not None:
                    boxes.append((annotation.class_name, box))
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

    with open(args.out, 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['clip_id', 'location', 'time_s', 'frame', 'class_name', 'x1', 'y1', 'x2', 'y2'])
        writer.writerows(rows)
    print('{} frames labeled, {} skipped (carried, blocked, or a person in front), {} boxes -> {}'.format(
        kept, skipped, len(rows), args.out))


if __name__ == '__main__':
    main()
