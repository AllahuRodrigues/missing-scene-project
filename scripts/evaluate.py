'''
Compares the rules and the GRU on held-out clips with the metrics from the proposal.
F1, false alerts per minute, detection delay, new-object precision / recall, and speed.

    python scripts/evaluate.py --sequences-dir outputs/sequences --checkpoint outputs/gru/best.pt
'''
import argparse
import glob
import json
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from scene_memory.config import MOVED, NOT_VISIBLE, STATE_NAMES
from scene_memory.gru_model import load_checkpoint, predict_sequence
from scene_memory.metrics import confusion_matrix, count_alerts, detection_delay, macro_f1, per_state_scores


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate rules vs GRU')
    parser.add_argument('--sequences-dir', default='outputs/sequences')
    parser.add_argument('--split', default='test')
    parser.add_argument('--checkpoint', help='trained GRU; without it only the rules are evaluated')
    parser.add_argument('--out-dir', default='outputs/results')
    return parser.parse_args()


def load_clips(sequences_dir, split):
    clips = []
    for path in sorted(glob.glob(os.path.join(sequences_dir, '*.pkl'))):
        with open(path, 'rb') as handle:
            clip = pickle.load(handle)
        if clip['split'] == split:
            clips.append(clip)
    return clips


def evaluate_method(clips, predict, pickups=None):
    '''
    Computes every metric for one method

    Arg(s):
        clips : list[dict] from extract_sequences.py
        predict : function(object dict) -> numpy[int] predicted states per frame
        pickups : dict[(clip_id, object_id), float] or None, when someone picked each changed object up
    Returns:
        dict : all metrics for one method
    '''
    y_true, y_pred = [], []
    alerts, no_change_minutes = 0, 0.0
    delays, missed = [], 0
    # from set-down alone hides that moves get reported mid-carry (each scores 0 s), so also time it from pick-up
    from_pickup, before_set_down = {'moved': [], 'removed': []}, 0

    for clip in clips:
        # any alert in a no-change clip is false, occlusion clips included on purpose since they trip the rules
        changed = any(a['event'] in ('moved', 'removed', 'new') for a in clip['annotations'])
        if not changed:
            no_change_minutes += clip['duration'] / 60.0

        for obj in clip['objects']:
            predictions = predict(obj)
            y_true.extend(obj['labels'].tolist())
            y_pred.extend(predictions.tolist())

            if not changed:
                alerts += count_alerts(predictions)
            if obj['event'] in ('moved', 'removed'):
                true_state = MOVED if obj['event'] == 'moved' else NOT_VISIBLE
                delay = detection_delay(obj['times'], predictions, true_state, obj['change_time'])
                if delay is None:
                    missed += 1
                else:
                    delays.append(delay)
                pickup = (pickups or {}).get((clip['clip_id'], obj['annotation_id']))
                if pickup is not None:
                    first = detection_delay(obj['times'], predictions, true_state, pickup)
                    if first is not None:
                        from_pickup[obj['event']].append(first)
                        before_set_down += int(pickup + first < obj['change_time'])

        # changes the tracker never saved count as missed so they don't silently drop out of the results
        saved_ids = {obj['annotation_id'] for obj in clip['objects']}
        missed += sum(1 for a in clip['annotations']
                      if a['event'] in ('moved', 'removed') and a['object_id'] not in saved_ids)

    matrix = confusion_matrix(y_true, y_pred)
    return {
        'macro_f1': macro_f1(matrix),
        'per_state': per_state_scores(matrix),
        'confusion_matrix': matrix.tolist(),
        'false_alerts_on_no_change_clips': alerts,
        'false_alerts_per_minute': alerts / no_change_minutes if no_change_minutes > 0 else None,
        'mean_delay_s': float(np.mean(delays)) if delays else None,
        'median_delay_s': float(np.median(delays)) if delays else None,
        'changes_detected': len(delays),
        'changes_missed': missed,
        'delay_from_pickup_s': {event: {'mean': float(np.mean(d)) if d else None,
                                        'median': float(np.median(d)) if d else None, 'changes': len(d)}
                                for event, d in from_pickup.items()},
        'reported_before_set_down': before_set_down}


def new_object_scores(clips):
    reported = sum(1 for clip in clips for obj in clip['objects'] if obj['is_new'])
    correct = sum(1 for clip in clips for obj in clip['objects'] if obj['is_new'] and obj['event'] == 'new')
    annotated = sum(1 for clip in clips for a in clip['annotations'] if a['event'] == 'new')
    return {'reported': reported, 'correct': correct, 'annotated': annotated,
            'precision': correct / reported if reported else None,
            'recall': correct / annotated if annotated else None}


def markdown_table(results):
    lines = ['| method | macro-F1 | ' + ' | '.join('{} P / R / F1'.format(s) for s in STATE_NAMES) +
             ' | false alerts / min | mean delay (s) | missed changes |',
             '|---' * (5 + len(STATE_NAMES)) + '|']
    for name, r in results['methods'].items():
        cells = ['{:.2f} / {:.2f} / {:.2f}'.format(s['precision'], s['recall'], s['f1']) for s in r['per_state']]
        rate = r['false_alerts_per_minute']
        delay = r['mean_delay_s']
        lines.append('| {} | {:.3f} | {} | {} | {} | {} |'.format(
            name, r['macro_f1'], ' | '.join(cells), '-' if rate is None else '{:.2f}'.format(rate),
            '-' if delay is None else '{:.2f}'.format(delay), r['changes_missed']))
    return '\n'.join(lines)


def main():
    args = parse_args()
    clips = load_clips(args.sequences_dir, args.split)
    if not clips:
        sys.exit('no {} clips in {}'.format(args.split, args.sequences_dir))

    # same tracked objects and frames for both so the comparison is only rules vs GRU
    methods = {'rules': lambda obj: obj['rule_states']}
    if args.checkpoint:
        model = load_checkpoint(args.checkpoint)
        methods['gru'] = lambda obj: predict_sequence(model, obj['features'])

    frames = sum(c['n_frames'] for c in clips)
    seconds = sum(c['seconds_processing'] for c in clips)
    results = {
        'split': args.split,
        'clips': len(clips),
        'methods': {name: evaluate_method(clips, predict) for name, predict in methods.items()},
        'new_objects': new_object_scores(clips),
        'processing_frames_per_second': frames / seconds if seconds > 0 else None}

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'results_{}.json'.format(args.split)), 'w') as handle:
        json.dump(results, handle, indent=2)
    table = markdown_table(results)
    with open(os.path.join(args.out_dir, 'results_{}.md'.format(args.split)), 'w') as handle:
        handle.write(table + '\n')

    print(table)
    print('\nnew objects: {}'.format(results['new_objects']))
    print('processing speed: {:.1f} frames/s'.format(results['processing_frames_per_second'] or 0))
    for name, r in results['methods'].items():
        print('{} confusion matrix (rows = truth {}):\n{}'.format(name, STATE_NAMES, np.array(r['confusion_matrix'])))
    print('\nwritten to {}'.format(args.out_dir))


if __name__ == '__main__':
    main()
