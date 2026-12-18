'''
Detector recall (IoU >= 0.5, lecture 14) and extra boxes per frame on locations it never trained on.
Compares the stock COCO detector with the one fine-tuned without that location.

    python scripts/evaluate_detector.py
'''
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from scene_memory.boxes import box_iou
from scene_memory.config import CARRIED_CLASSES
from scene_memory.detector import ObjectDetector, pick_device


def parse_args():
    parser = argparse.ArgumentParser(description='Detector recall on held-out locations')
    parser.add_argument('--labels', default='data/detector_boxes.csv')
    parser.add_argument('--frames-dir', default='outputs/detector_frames')
    parser.add_argument('--models-dir', default='models')
    parser.add_argument('--min-score', type=float, default=0.4)
    parser.add_argument('--out', default='outputs/detector_results.json')
    return parser.parse_args()


def score(detector, frames, frames_dir, same_class):
    '''
    Runs one detector on one location's labeled frames

    Arg(s):
        frames : dict frame name -> list of (class name, box)
        same_class : bool whether the class has to match, off for COCO since it has no "our bottle" class
    Returns:
        dict : recall per class and overall, extra boxes per frame
    '''
    found, total, extra = {}, {}, 0
    for name, labeled in frames.items():
        image = cv2.cvtColor(cv2.imread(os.path.join(frames_dir, name)), cv2.COLOR_BGR2RGB)
        detections = detector.detect(image)
        used = set()
        for class_name, box in labeled:
            total[class_name] = total.get(class_name, 0) + 1
            hits = [k for k, d in enumerate(detections) if k not in used and box_iou(d.box, box) >= 0.5
                    and (not same_class or d.class_name == class_name)]
            if hits:
                used.add(max(hits, key=lambda k: detections[k].score))
                found[class_name] = found.get(class_name, 0) + 1
        extra += len(detections) - len(used)
    recall = {c: found.get(c, 0) / total[c] for c in total}
    recall['all'] = sum(found.values()) / sum(total.values())
    return {'recall': recall, 'extra_boxes_per_frame': extra / len(frames), 'frames': len(frames)}


def main():
    args = parse_args()
    by_location = {}
    with open(args.labels, newline='') as handle:
        for row in csv.DictReader(handle):
            frames = by_location.setdefault(row['location'], {})
            frames.setdefault(row['frame'], []).append(
                (row['class_name'], np.array([float(row[k]) for k in ('x1', 'y1', 'x2', 'y2')])))

    # both come from earlier steps that need the videos, so say which step is missing instead of crashing
    for location in sorted(by_location):
        path = os.path.join(args.models_dir, 'detector_test_{}.pt'.format(location))
        if not os.path.exists(path):
            sys.exit('missing {}. Train it first with scripts/finetune_detector.py (see the README).'.format(path))
    frame = next(iter(next(iter(by_location.values()))))
    if not os.path.exists(os.path.join(args.frames_dir, frame)):
        sys.exit('no frames in {}. Run scripts/make_detector_labels.py with the videos in ../clips/ first.'.format(
            args.frames_dir))

    device = pick_device()
    coco = ObjectDetector('fasterrcnn_mobilenet_v3_large_fpn', args.min_score, CARRIED_CLASSES, device, 600.0)
    results = {}
    for location, frames in sorted(by_location.items()):
        tuned = ObjectDetector('fasterrcnn_mobilenet_v3_large_fpn', args.min_score, CARRIED_CLASSES, device, 600.0,
                               checkpoint=os.path.join(args.models_dir, 'detector_test_{}.pt'.format(location)))
        results[location] = {'coco': score(coco, frames, args.frames_dir, same_class=False),
                             'finetuned': score(tuned, frames, args.frames_dir, same_class=True)}

    print('| test location | detector | backpack | bottle | book | all | extra boxes per frame |')
    print('|---|---|---|---|---|---|---|')
    for location, r in results.items():
        for name in ('coco', 'finetuned'):
            rec = r[name]['recall']
            print('| {} | {} | {:.0%} | {:.0%} | {:.0%} | {:.0%} | {:.2f} |'.format(
                location, 'COCO (stock)' if name == 'coco' else 'fine-tuned without this location',
                rec.get('backpack', 0), rec.get('bottle', 0), rec.get('book', 0), rec['all'],
                r[name]['extra_boxes_per_frame']))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as handle:
        json.dump(results, handle, indent=2)


if __name__ == '__main__':
    main()
