'''
Runs detector, tracker, and rules over every clip once and saves each object's features and labels.
Separate step because the detector is the slow part, and this way rules and GRU see the same tracker output.

    python scripts/extract_sequences.py --clips data/clips.csv --objects data/objects.csv
'''
import argparse
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from scene_memory.annotations import label_at, load_clips, load_object_annotations, match_objects_to_annotations
from scene_memory.config import CARRIED_CLASSES, NO_LABEL, Config
from scene_memory.pipeline import build_pipeline
from scene_memory.video_io import iterate_frames


def parse_args():
    parser = argparse.ArgumentParser(description='Extract per-object feature sequences from annotated clips')
    parser.add_argument('--clips', default='data/clips.csv')
    parser.add_argument('--objects', default='data/objects.csv')
    parser.add_argument('--out-dir', default='outputs/sequences')
    parser.add_argument('--detector-checkpoint', default='',
                        help='detector fine-tuned on our objects (scripts/finetune_detector.py)')
    parser.add_argument('--carried-only', action='store_true',
                        help='remember only things people carry (no chairs / plants) and skip tiny boxes')
    parser.add_argument('--min-score', type=float, default=Config.min_detection_score,
                        help='detector confidence cutoff (lower finds more objects but also more junk)')
    parser.add_argument('--detector', default=Config.detector_name,
                        choices=['fasterrcnn_mobilenet_v3_large_fpn', 'fasterrcnn_resnet50_fpn_v2'])
    parser.add_argument('--device', default='auto')
    parser.add_argument('--no-camera-check', action='store_true')
    parser.add_argument('--only', nargs='*', help='only these clip ids (for quick checks)')
    return parser.parse_args()


def extract_clip(clip, annotations, config, args):
    '''
    Runs the pipeline on one clip and labels every saved object

    Arg(s):
        clip : ClipInfo
        annotations : list[ObjectAnnotation] for this clip
        config : Config
    Returns:
        dict : everything train_gru.py and evaluate.py need for this clip
    '''
    # fresh pipeline per clip so memory starts empty for every recording
    pipeline = build_pipeline(config, args.device, not args.no_camera_check)
    per_object = {}
    scale = 1.0
    n_frames = 0
    last_time = 0.0
    start = time.time()

    for frame, time_s, scale in iterate_frames(clip.video, config.process_fps, config.resize_width):
        result = pipeline.process_frame(frame, time_s)
        n_frames += 1
        last_time = time_s
        for obj in result.objects:
            record = per_object.setdefault(obj.object_id, {
                'object_id': obj.object_id, 'class_name': obj.class_name, 'is_new': obj.is_new,
                'first_seen_time': obj.first_seen_time, 'original_box': obj.original_box,
                'times': [], 'features': [], 'rule_states': [], 'visible': []})
            record['times'].append(time_s)
            record['features'].append(obj.features)
            record['rule_states'].append(obj.rule_state)
            record['visible'].append(obj.visible)
    seconds_processing = time.time() - start

    matched = match_objects_to_annotations(
        [(r['object_id'], r['class_name'], r['original_box'], r['is_new']) for r in per_object.values()], annotations, scale)

    objects = []
    for record in per_object.values():
        annotation = matched.get(record['object_id'])
        times = np.array(record['times'], dtype=np.float64)
        if record['is_new'] and annotation is None:
            # unannotated new object is a false report, evaluate.py counts it but there's no state to learn
            labels = np.full(len(times), NO_LABEL, dtype=np.int64)
        else:
            labels = np.array([label_at(annotation, t) for t in times], dtype=np.int64)
        objects.append({
            'object_id': record['object_id'], 'class_name': record['class_name'], 'is_new': record['is_new'],
            'first_seen_time': record['first_seen_time'], 'original_box': record['original_box'],
            'times': times,
            'features': np.stack(record['features']).astype(np.float32),
            'rule_states': np.array(record['rule_states'], dtype=np.int64),
            'visible': np.array(record['visible'], dtype=bool),
            'labels': labels,
            'annotation_id': annotation.object_id if annotation else None,
            'event': annotation.event if annotation else None,
            'change_time': annotation.change_time if annotation else None})

    # annotations kept so evaluate.py can tell which changes the tracker never saved
    return {
        'clip_id': clip.clip_id, 'location': clip.location, 'setting': clip.setting, 'split': clip.split,
        'process_fps': config.process_fps, 'scale': scale, 'n_frames': n_frames, 'duration': last_time,
        'seconds_processing': seconds_processing,
        'annotations': [{'object_id': a.object_id, 'event': a.event, 'change_time': a.change_time}
                        for a in annotations],
        'objects': objects}


def main():
    args = parse_args()
    config = Config(detector_name=args.detector, min_detection_score=args.min_score)
    config.detector_checkpoint = args.detector_checkpoint
    if args.carried_only:
        config.tracked_classes = CARRIED_CLASSES
        config.min_box_area = 600.0
    clips = load_clips(args.clips)
    annotations = load_object_annotations(args.objects)
    os.makedirs(args.out_dir, exist_ok=True)

    for clip in clips:
        if args.only and clip.clip_id not in args.only:
            continue
        # skip instead of crash, so a partial copy of the videos still runs
        if not os.path.exists(clip.video):
            print('skipping {}: video not found at {}'.format(clip.clip_id, clip.video))
            continue
        data = extract_clip(clip, annotations.get(clip.clip_id, []), config, args)
        with open(os.path.join(args.out_dir, clip.clip_id + '.pkl'), 'wb') as handle:
            pickle.dump(data, handle)
        n_labeled = sum(int((o['labels'] >= 0).sum()) for o in data['objects'])
        print('{:20s} {:5s} {:3d} objects  {:5d} labeled frames  {:.1f} frames/s'.format(
            clip.clip_id, clip.split, len(data['objects']), n_labeled,
            data['n_frames'] / max(data['seconds_processing'], 1e-9)))


if __name__ == '__main__':
    main()
