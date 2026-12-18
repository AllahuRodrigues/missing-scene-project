'''
Detector recall (IoU >= 0.5, lecture 14) and extra boxes per frame on locations it never trained on.
Compares the stock COCO detector with the one fine-tuned without that location (report Table 5), and the two
stock COCO detectors at two confidence cutoffs (the detector table in the README).

Running the detectors needs the labeled frames and the three per-location detectors, which need the videos.
Every detection gets saved, so the tables can be redone from that file alone:

    python scripts/evaluate_detector.py                                              (runs the detectors)
    python scripts/evaluate_detector.py --detections results/detector_detections.json    (no videos or models)
'''
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from scene_memory.boxes import box_iou
from scene_memory.config import CARRIED_CLASSES


# saved at the lowest cutoff we report, higher cutoffs just drop the lower-scored boxes afterwards
SAVE_SCORE = 0.4


def parse_args():
    parser = argparse.ArgumentParser(description='Detector recall on held-out locations')
    parser.add_argument('--labels', default='data/detector_boxes.csv')
    parser.add_argument('--frames-dir', default='outputs/detector_frames')
    parser.add_argument('--models-dir', default='models')
    parser.add_argument('--min-score', type=float, default=0.4)
    parser.add_argument('--detections', default='',
                        help='score saved detections instead of running the detectors, e.g. results/detector_detections.json')
    parser.add_argument('--save-detections', default='outputs/detector_detections.json')
    parser.add_argument('--out', default='outputs/detector_results.json')
    return parser.parse_args()


def load_labels(path):
    '''
    Reads the labeled boxes, grouped by location and frame

    Arg(s):
        path : str detector_boxes.csv
    Returns:
        dict[str, dict[str, list[tuple[str, numpy]]]] : location -> frame name -> (class name, box)
    '''
    by_location = {}
    with open(path, newline='') as handle:
        for row in csv.DictReader(handle):
            frames = by_location.setdefault(row['location'], {})
            frames.setdefault(row['frame'], []).append(
                (row['class_name'], np.array([float(row[k]) for k in ('x1', 'y1', 'x2', 'y2')])))
    return by_location


def run_detectors(by_location, args):
    '''
    Runs every detector we compare on every labeled frame

    Arg(s):
        by_location : from load_labels
        args : namespace with frames_dir and models_dir
    Returns:
        dict : detector name -> frame name -> list of {box, class_name, score}
    '''
    # imported here so scoring saved detections doesn't need opencv or the detector weights
    import cv2
    from scene_memory.detector import ObjectDetector, pick_device

    # both come from earlier steps that need the videos, so say which step is missing instead of crashing
    for location in sorted(by_location):
        path = os.path.join(args.models_dir, 'detector_test_{}.pt'.format(location))
        if not os.path.exists(path):
            sys.exit('missing {}. Train it first with scripts/finetune_detector.py (see the README), or score the '
                     'saved ones with --detections results/detector_detections.json.'.format(path))
    first_frame = next(iter(next(iter(by_location.values()))))
    if not os.path.exists(os.path.join(args.frames_dir, first_frame)):
        sys.exit('no frames in {}. Run scripts/make_detector_labels.py with the videos in ../clips/ first, or score '
                 'the saved detections with --detections results/detector_detections.json.'.format(args.frames_dir))

    device = pick_device()
    detectors = {
        'coco_mobilenet': ObjectDetector('fasterrcnn_mobilenet_v3_large_fpn', SAVE_SCORE, CARRIED_CLASSES, device, 600.0),
        'coco_resnet50': ObjectDetector('fasterrcnn_resnet50_fpn_v2', SAVE_SCORE, CARRIED_CLASSES, device, 600.0)}
    for location in sorted(by_location):
        detectors['finetuned_' + location] = ObjectDetector(
            'fasterrcnn_mobilenet_v3_large_fpn', SAVE_SCORE, CARRIED_CLASSES, device, 600.0,
            checkpoint=os.path.join(args.models_dir, 'detector_test_{}.pt'.format(location)))

    detections = {}
    for name, detector in detectors.items():
        # each fine-tuned detector only gets tested on the location it never trained on
        locations = [name[len('finetuned_'):]] if name.startswith('finetuned_') else sorted(by_location)
        detections[name] = {}
        for location in locations:
            for frame in by_location[location]:
                image = cv2.cvtColor(cv2.imread(os.path.join(args.frames_dir, frame)), cv2.COLOR_BGR2RGB)
                detections[name][frame] = [{'box': [round(float(v), 2) for v in d.box], 'class_name': d.class_name,
                                            'score': round(d.score, 4)} for d in detector.detect(image)]
        print('ran {} on {} frames'.format(name, len(detections[name])))
    return detections


def score(detections, frames, min_score, same_class, iou=0.5):
    '''
    Scores one detector's saved boxes on one location's labeled frames

    Arg(s):
        detections : dict frame name -> list of {box, class_name, score}
        frames : dict frame name -> list of (class name, box)
        min_score : float boxes under this confidence are dropped first
        same_class : bool whether the class has to match, off for COCO since it has no "our bottle" class
        iou : float overlap needed to count as found
    Returns:
        dict : recall per class and overall, extra boxes per frame
    '''
    found, total, extra = {}, {}, 0
    for name, labeled in frames.items():
        kept = [d for d in detections[name] if d['score'] >= min_score]
        used = set()
        for class_name, box in labeled:
            total[class_name] = total.get(class_name, 0) + 1
            hits = [k for k, d in enumerate(kept) if k not in used and box_iou(np.array(d['box']), box) >= iou
                    and (not same_class or d['class_name'] == class_name)]
            if hits:
                used.add(max(hits, key=lambda k: kept[k]['score']))
                found[class_name] = found.get(class_name, 0) + 1
        extra += len(kept) - len(used)
    recall = {c: found.get(c, 0) / total[c] for c in total}
    recall['all'] = sum(found.values()) / sum(total.values())
    return {'recall': recall, 'extra_boxes_per_frame': extra / len(frames), 'frames': len(frames)}


def row(label, r):
    rec = r['recall']
    return '| {} | {:.0%} | {:.0%} | {:.0%} | {:.0%} | {:.2f} |'.format(
        label, rec.get('backpack', 0), rec.get('bottle', 0), rec.get('book', 0), rec['all'], r['extra_boxes_per_frame'])


def main():
    args = parse_args()
    by_location = load_labels(args.labels)
    if args.detections:
        if not os.path.exists(args.detections):
            sys.exit('no saved detections at {}'.format(args.detections))
        with open(args.detections) as handle:
            detections = json.load(handle)
    else:
        detections = run_detectors(by_location, args)
        os.makedirs(os.path.dirname(os.path.abspath(args.save_detections)), exist_ok=True)
        with open(args.save_detections, 'w') as handle:
            json.dump(detections, handle)
        print('saved every detection to {}'.format(args.save_detections))

    results = {}
    for location, frames in sorted(by_location.items()):
        results[location] = {'coco': score(detections['coco_mobilenet'], frames, args.min_score, same_class=False),
                             'finetuned': score(detections['finetuned_' + location], frames, args.min_score,
                                                same_class=True)}
    all_frames = {name: labeled for frames in by_location.values() for name, labeled in frames.items()}
    results['stock_all_locations'] = {
        'mobilenet_0.6': score(detections['coco_mobilenet'], all_frames, 0.6, same_class=False),
        'mobilenet_0.4': score(detections['coco_mobilenet'], all_frames, 0.4, same_class=False),
        'resnet50_0.6': score(detections['coco_resnet50'], all_frames, 0.6, same_class=False),
        'resnet50_0.4': score(detections['coco_resnet50'], all_frames, 0.4, same_class=False)}

    print('\nheld-out recall, IoU 0.5, confidence {} (report Table 5)'.format(args.min_score))
    print('| test location, detector | backpack | bottle | book | all | extra boxes per frame |')
    print('|---|---|---|---|---|---|')
    for location in sorted(by_location):
        print(row('{}, COCO (stock)'.format(location), results[location]['coco']))
        print(row('{}, fine-tuned without {}'.format(location, location), results[location]['finetuned']))
    print('\nstock COCO detectors on all {} labeled frames, IoU 0.5, any carried class counts'.format(len(all_frames)))
    print('| detector, confidence | backpack | bottle | book | all | extra boxes per frame |')
    print('|---|---|---|---|---|---|')
    for name, r in results['stock_all_locations'].items():
        print(row(name.replace('_', ', '), r))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as handle:
        json.dump(results, handle, indent=2)


if __name__ == '__main__':
    main()
