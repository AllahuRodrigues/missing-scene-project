'''
Leave-one-location-out evaluation of the rules and the GRU on our recorded clips.
Scores per frame (same as evaluate.py) and per clip (did it get the clip's story right).

    python scripts/crossval.py --sequences-dir outputs/real_sequences --out-dir outputs/crossval

Our final numbers (report Table 4) from the shipped sequences and GRUs, no videos needed:

    python scripts/crossval.py --fold-sequences courtyard=results/sequences/courtyard \
        library=results/sequences/library lounge=results/sequences/lounge --gru-dir results/gru_folds
'''
import argparse
import csv
import glob
import json
import os
import pickle
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from scene_memory.config import MOVED, NO_LABEL, NOT_VISIBLE, UNCHANGED
from scene_memory.metrics import confusion_matrix, count_alerts, macro_f1
from scene_memory.gru_model import load_checkpoint, predict_sequence
from scripts.evaluate import evaluate_method, new_object_scores
from scripts.train_gru import fit


EVENTS = ('none', 'occluded', 'moved', 'removed', 'new', 'camera', 'look-alike')


def parse_args():
    parser = argparse.ArgumentParser(description='Leave-one-location-out evaluation')
    parser.add_argument('--sequences-dir', default='outputs/real_sequences')
    parser.add_argument('--out-dir', default='outputs/crossval')
    parser.add_argument('--fold-sequences', nargs='*', default=[],
                        help='location=folder pairs: test that location on sequences from that folder (made with a '
                             'detector that never saw it), and train its GRU on the other locations from the same folder')
    # same defaults as train_gru.py, picked before we had real clips so nothing is tuned on the test location
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.05)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--hidden-size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=480)
    parser.add_argument('--objects', default='data/objects.csv',
                        help='our labels, only read for the pick-up times behind the delay from pick-up')
    parser.add_argument('--gru-dir', default='',
                        help='load fold_<location>/best.pt from here instead of training, e.g. results/gru_folds')
    return parser.parse_args()


def load_all(sequences_dir):
    clips = []
    for path in sorted(glob.glob(os.path.join(sequences_dir, '*.pkl'))):
        with open(path, 'rb') as handle:
            clips.append(pickle.load(handle))
    return clips


def training_sequences(clips):
    return [(o['features'], o['labels']) for c in clips for o in c['objects'] if (o['labels'] != NO_LABEL).any()]


def object_outcome(event, states):
    '''
    Whether one labeled object ended the clip in the right state

    Arg(s):
        event : str its labeled event
        states : numpy[int] predicted states per frame
    Returns:
        bool
    '''
    if event == 'new':
        return True                             # being saved as a new object is the whole job
    if event in ('none', 'occluded', 'camera'):
        return bool((states == UNCHANGED).all())
    if event == 'moved':
        return bool(states[-1] == MOVED)
    return bool(states[-1] == NOT_VISIBLE)


def clip_story(clip, predict):
    '''
    Checks whether every labeled object in a clip ended in the right state

    Arg(s):
        clip : dict from extract_sequences.py
        predict : function(object dict) -> numpy[int] states per frame
    Returns:
        str : kind of clip, its labeled event, or 'look-alike' when two objects are labeled
        str : 'right', 'wrong', or 'never saw it'
        int : alerts on unlabeled objects that were there from the start
    '''
    annotations = clip['annotations']
    other_alerts = sum(int((predict(o) != UNCHANGED).any()) for o in clip['objects']
                       if o['annotation_id'] is None and not o['is_new'])
    # a clip with nothing labeled is a no-change clip, so every saved object has to stay unchanged
    if not annotations:
        return 'none', 'right' if other_alerts == 0 else 'wrong', 0
    kind = 'look-alike' if len(annotations) > 1 else annotations[0]['event']

    outcomes = []
    for annotation in annotations:
        target = [o for o in clip['objects'] if o['annotation_id'] == annotation['object_id']]
        if not target:
            return kind, 'never saw it', other_alerts
        outcomes.append(object_outcome(annotation['event'], predict(target[0])))
    return kind, 'right' if all(outcomes) else 'wrong', other_alerts


def story_table(stories):
    '''
    Counts right / wrong / missed clips per event

    Arg(s):
        stories : list of (clip_id, event, outcome, other_alerts)
    Returns:
        dict : per event and overall counts
    '''
    table = {}
    for event in EVENTS + ('all',):
        rows = [s for s in stories if event == 'all' or s[1] == event]
        table[event] = {'clips': len(rows),
                        'right': sum(1 for s in rows if s[2] == 'right'),
                        'wrong': sum(1 for s in rows if s[2] == 'wrong'),
                        'never_saw_it': sum(1 for s in rows if s[2] == 'never saw it'),
                        # stricter: right AND no alert on any other object that was there from the start
                        'right_no_clutter_alerts': sum(1 for s in rows if s[2] == 'right' and s[3] == 0),
                        'clutter_alerts': sum(s[3] for s in rows)}
    return table


def load_pickups(path):
    '''
    Reads when someone picked up each moved or removed object

    Arg(s):
        path : str objects.csv
    Returns:
        dict[(clip_id, object_id), float] : empty if the file isn't there
    '''
    if not os.path.exists(path):
        return {}
    with open(path, newline='') as handle:
        return {(row['clip_id'], row['object_id']): float(row['pickup_time'])
                for row in csv.DictReader(handle) if row['pickup_time'].strip()}


def score(clips, predict, pickups=None):
    '''
    Scores one method per frame, per location, and per clip

    Arg(s):
        clips : list[dict]
        predict : function(clip, object) -> numpy[int] states per frame
    Returns:
        dict : per-frame scores, per-location macro-F1, and per-clip stories
    '''
    # evaluate_method only passes the object, so each object carries its clip to pick the right fold's model
    for clip in clips:
        for obj in clip['objects']:
            obj['_clip'] = clip
    by_object = lambda obj: predict(obj['_clip'], obj)
    locations = sorted({c['location'] for c in clips})
    stories = [(c['clip_id'], *clip_story(c, lambda o, c=c: predict(c, o))) for c in clips]
    # only the one object per clip we labeled; every other object is assumed to stay put, which is a guess
    changed_only = [dict(c, objects=[o for o in c['objects'] if o['annotation_id'] is not None]) for c in clips]
    result = {'frames': evaluate_method(clips, by_object, pickups),
              'frames_labeled_objects_only': evaluate_method(changed_only, by_object),
              'macro_f1_by_location': {loc: evaluate_method([c for c in clips if c['location'] == loc],
                                                            by_object)['macro_f1'] for loc in locations},
              'stories': story_table(stories),
              'story_by_clip': {s[0]: s[2] for s in stories}}
    for clip in clips:
        for obj in clip['objects']:
            obj.pop('_clip', None)
    return result


def bootstrap(clips, predicts, n_resamples=2000, seed=480):
    '''
    95% intervals from resampling whole clips, the same resampled clips for every method

    Arg(s):
        clips : list[dict]
        predicts : dict method name -> function(clip, object) -> numpy[int]
        n_resamples : int
        seed : int
    Returns:
        dict : method (and 'rules - gru') -> measure -> [low, high]
    '''
    # every measure is a sum over clips (confusion matrices, alert counts, minutes), so add up per-clip parts
    parts = {}
    for name, predict in predicts.items():
        rows = []
        for clip in clips:
            changed = any(a['event'] in ('moved', 'removed', 'new') for a in clip['annotations'])
            cm_all, cm_labeled, alerts = np.zeros((3, 3), np.int64), np.zeros((3, 3), np.int64), 0
            for obj in clip['objects']:
                states = predict(clip, obj)
                matrix = confusion_matrix(obj['labels'], states)
                cm_all += matrix
                if obj['annotation_id'] is not None:
                    cm_labeled += matrix
                if not changed:
                    alerts += count_alerts(states)
            _, outcome, others = clip_story(clip, lambda o, c=clip: predict(c, o))
            rows.append((cm_all, cm_labeled, alerts, 0.0 if changed else clip['duration'] / 60.0,
                         outcome == 'right', outcome == 'right' and others == 0))
        parts[name] = rows

    rng = np.random.default_rng(seed)
    samples = {name: {m: [] for m in ('clips right', 'clips right, no other alert', 'macro-F1, all objects',
                                      'macro-F1, labeled objects', 'false alerts per minute')} for name in predicts}
    for _ in range(n_resamples):
        picks = rng.integers(0, len(clips), len(clips))
        for name, rows in parts.items():
            chosen = [rows[k] for k in picks]
            minutes = sum(r[3] for r in chosen)
            values = samples[name]
            values['clips right'].append(sum(r[4] for r in chosen))
            values['clips right, no other alert'].append(sum(r[5] for r in chosen))
            values['macro-F1, all objects'].append(macro_f1(sum(r[0] for r in chosen)))
            values['macro-F1, labeled objects'].append(macro_f1(sum(r[1] for r in chosen)))
            values['false alerts per minute'].append(sum(r[2] for r in chosen) / minutes if minutes else np.nan)

    interval = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    result = {name: {m: interval(v) for m, v in values.items()} for name, values in samples.items()}
    if 'rules' in samples and 'gru' in samples:
        result['rules - gru'] = {m: interval(np.array(samples['rules'][m]) - np.array(samples['gru'][m]))
                                 for m in samples['rules']}
    return result


def load_folds(sequences_dir, fold_sequences):
    '''
    Loads the clips to test, each from the folder made by a detector that never saw its location

    Arg(s):
        sequences_dir : str folder used when no fold folders are given
        fold_sequences : list[str] location=folder pairs
    Returns:
        list[dict] : the test clips
        dict[str, list[dict]] : every clip in each fold's folder, to train that fold's GRU
    '''
    for pair in fold_sequences:
        if '=' not in pair or not os.path.isdir(pair.split('=', 1)[1]):
            sys.exit('--fold-sequences wants location=folder with an existing folder, got {}'.format(pair))
    clips = load_all(sequences_dir)
    # each fold has its own sequences when the detector was fine-tuned without that location
    fold_clips = {loc: load_all(folder) for loc, folder in (pair.split('=') for pair in fold_sequences)}
    if fold_clips:
        clips = [c for loc in sorted(fold_clips) for c in fold_clips[loc] if c['location'] == loc]
    if not clips:
        sys.exit('no sequences found in {}. Run scripts/extract_sequences.py first (needs the videos), or use the '
                 'shipped ones: see the README.'.format(sequences_dir))
    return clips, fold_clips


def run(clips, fold_clips, hyper, out_dir, gru_dir='', verbose=True, pickups=None):
    '''
    Trains (or loads) one GRU per held-out location and scores both methods

    Arg(s):
        clips, fold_clips : from load_folds
        hyper : namespace with the GRU training settings, seed included
        out_dir : str where each fold's GRU goes
        gru_dir : str load fold_<location>/best.pt from here instead of training
        verbose : bool print one line per fold
        pickups : dict from load_pickups, for the delay from pick-up
    Returns:
        dict : everything results.json holds
    '''
    locations = sorted({c['location'] for c in clips})
    # one GRU per held-out location so no model is tested on a place it trained on
    model_for_location = {}
    for location in locations:
        source = fold_clips.get(location, clips)
        train = training_sequences([c for c in source if c['location'] != location])
        n_changing = sum(1 for c in source if c['location'] != location for o in c['objects']
                         if o['annotation_id'] is not None and (o['labels'] != NO_LABEL).any())
        if gru_dir:
            checkpoint = os.path.join(gru_dir, 'fold_' + location, 'best.pt')
            if not os.path.exists(checkpoint):
                sys.exit('missing {}'.format(checkpoint))
            message = 'fold {}: loaded {}'.format(location, checkpoint)
        else:
            checkpoint = fit(train, [], hyper, os.path.join(out_dir, 'fold_' + location), verbose=False)
            message = ('fold {}: GRU trained on {} object sequences from the other locations, {} of them the labeled '
                       'object that changes'.format(location, len(train), n_changing))
        if verbose:
            print(message)
        model_for_location[location] = load_checkpoint(checkpoint)

    results = {'locations': locations, 'clips': len(clips), 'seed': hyper.seed, 'gru_dir': gru_dir, 'methods': {
        'rules': score(clips, lambda clip, obj: obj['rule_states'], pickups),
        'gru': score(clips, lambda clip, obj: predict_sequence(model_for_location[clip['location']],
                                                               obj['features']), pickups),
    }}
    results['new_objects'] = new_object_scores(clips)
    results['bootstrap_95'] = bootstrap(clips, {
        'rules': lambda clip, obj: obj['rule_states'],
        'gru': lambda clip, obj: predict_sequence(model_for_location[clip['location']], obj['features'])})
    frames = sum(c['n_frames'] for c in clips)
    seconds = sum(c['seconds_processing'] for c in clips)
    results['frames_per_second'] = frames / seconds if seconds else None
    return results


def hyperparameters(args):
    return SimpleNamespace(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, momentum=args.momentum,
                           weight_decay=args.weight_decay, hidden_size=args.hidden_size, seed=args.seed,
                           no_class_weights=False)


def main():
    args = parse_args()
    clips, fold_clips = load_folds(args.sequences_dir, args.fold_sequences)
    results = run(clips, fold_clips, hyperparameters(args), args.out_dir, args.gru_dir,
                  pickups=load_pickups(args.objects))
    results.update({'sequences_dir': args.sequences_dir, 'fold_sequences': args.fold_sequences})

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'results.json'), 'w') as handle:
        json.dump(results, handle, indent=2)
    table = markdown(results)
    with open(os.path.join(args.out_dir, 'results.md'), 'w') as handle:
        handle.write(table)
    print(table)


def markdown(results):
    # only the clip kinds this data has, so the old 30 clips don't show empty camera / look-alike columns
    first = next(iter(results['methods'].values()))['stories']
    events = [e for e in EVENTS if first[e]['clips'] > 0]
    lines = ['| method | clips right | ' + ' | '.join(events) + ' | never saw it | per-frame macro-F1 | '
             'false alerts / min | mean delay (s) |', '|---' * (6 + len(events)) + '|']
    for name, r in results['methods'].items():
        s, f = r['stories'], r['frames']
        rate, delay = f['false_alerts_per_minute'], f['mean_delay_s']
        lines.append('| {} | {}/{} | {} | {} | {:.3f} | {} | {} |'.format(
            name, s['all']['right'], s['all']['clips'],
            ' | '.join('{}/{}'.format(s[e]['right'], s[e]['clips']) for e in events),
            s['all']['never_saw_it'], f['macro_f1'],
            '-' if rate is None else '{:.2f}'.format(rate), '-' if delay is None else '{:.2f}'.format(delay)))
    lines.append('')
    for name, r in results['methods'].items():
        lines.append('{}: clips right with no alert on any other object {}/{}, per-frame macro-F1 on the labeled '
                     'objects only {:.3f}'.format(name, r['stories']['all']['right_no_clutter_alerts'],
                                                  r['stories']['all']['clips'],
                                                  r['frames_labeled_objects_only']['macro_f1']))
    for name, r in results['methods'].items():
        d = r['frames']['delay_from_pickup_s']
        if d['moved']['mean'] is not None and d['removed']['mean'] is not None:
            lines.append('{}: seconds from pick-up to the first right report, mean (median): moved {:.2f} ({:.2f}), '
                         'removed {:.2f} ({:.2f}); {} changes reported before the set-down'.format(
                             name, d['moved']['mean'], d['moved']['median'], d['removed']['mean'],
                             d['removed']['median'], r['frames']['reported_before_set_down']))
    for name, r in results['methods'].items():
        lines.append('{} macro-F1 by test location: {}'.format(name, ', '.join(
            '{} {:.2f}'.format(k, v) for k, v in r['macro_f1_by_location'].items())))
    if 'bootstrap_95' in results:
        lines.append('95% intervals from resampling clips (2000 resamples):')
        for name, measures in results['bootstrap_95'].items():
            lines.append('  {}: {}'.format(name, '; '.join(
                '{} [{:.2f}, {:.2f}]'.format(m, lo, hi) for m, (lo, hi) in measures.items())))
    lines.append('new objects: {}'.format(results['new_objects']))
    lines.append('processing speed: {:.1f} frames/s'.format(results['frames_per_second'] or 0))
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    main()
