'''
How well does each detector find our objects, on locations it never trained on?

For every location L, the detector fine-tuned without L (models/detector_test_L.pt) and the stock COCO detector
both run on L's labeled frames (data/detector_boxes.csv). We count:
    recall          labeled boxes that got a detection with IoU >= 0.5 (lecture 14)
    extra boxes     detections per frame that match no labeled object (junk the memory then has to deal with)

The COCO detector has no "our bottle" class, so for it any carried-object class counts (a bottle called "cup"
still counts as found). The fine-tuned one has to get the class right.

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
    Arg(s):
        frames : dict frame name -> list of (class name, box)
        same_class : bool whether a detection must have the labeled class to count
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
