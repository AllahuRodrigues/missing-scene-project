'''
Leave-one-location-out evaluation of the rules and the GRU on our recorded clips.
Scores per frame (same as evaluate.py) and per clip (did it get the clip's story right).

    python scripts/crossval.py --sequences-dir outputs/real_sequences --out-dir outputs/crossval

Our final numbers (report Table 4) from the shipped sequences and GRUs, no videos needed:

    python scripts/crossval.py --fold-sequences courtyard=results/sequences/courtyard \
        library=results/sequences/library lounge=results/sequences/lounge --gru-dir results/gru_folds
'''
import argparse
import glob
import json
import os
import pickle
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scene_memory.config import MOVED, NO_LABEL, NOT_VISIBLE, UNCHANGED
from scene_memory.gru_model import load_checkpoint, predict_sequence
from scripts.evaluate import evaluate_method, new_object_scores
from scripts.train_gru import fit


EVENTS = ('none', 'occluded', 'moved', 'removed', 'new')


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


def clip_story(clip, predict):
    '''
    Checks whether one clip's changed object ended in the right state

    Arg(s):
        clip : dict from extract_sequences.py
        predict : function(object dict) -> numpy[int] states per frame
    Returns:
        str : event type of the clip
        str : 'right', 'wrong', or 'never saw it'
        int : alerts on unannotated clutter objects
    '''
    annotation = clip['annotations'][0]
    event = annotation['event']
    target = [o for o in clip['objects'] if o['annotation_id'] == annotation['object_id']]
    other_alerts = sum(int((predict(o) != UNCHANGED).any()) for o in clip['objects']
                       if o['annotation_id'] is None and not o['is_new'])

    if not target:
        return event, 'never saw it', other_alerts
    states = predict(target[0])
    if event == 'new':
        outcome = 'right'                      # being saved as a new object is the whole job
    elif event in ('none', 'occluded'):
        outcome = 'right' if (states == UNCHANGED).all() else 'wrong'
    elif event == 'moved':
        outcome = 'right' if states[-1] == MOVED else 'wrong'
    else:
        outcome = 'right' if states[-1] == NOT_VISIBLE else 'wrong'
    return event, outcome, other_alerts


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


def score(clips, predict):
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
    result = {'frames': evaluate_method(clips, by_object),
              'frames_labeled_objects_only': evaluate_method(changed_only, by_object),
              'macro_f1_by_location': {loc: evaluate_method([c for c in clips if c['location'] == loc],
                                                            by_object)['macro_f1'] for loc in locations},
              'stories': story_table(stories),
              'story_by_clip': {s[0]: s[2] for s in stories}}
    for clip in clips:
        for obj in clip['objects']:
            obj.pop('_clip', None)
    return result


def main():
    args = parse_args()
    clips = load_all(args.sequences_dir)
    for pair in args.fold_sequences:
        if '=' not in pair or not os.path.isdir(pair.split('=', 1)[1]):
            sys.exit('--fold-sequences wants location=folder with an existing folder, got {}'.format(pair))
    # each fold has its own sequences when the detector was fine-tuned without that location
    fold_clips = {loc: load_all(folder) for loc, folder in (pair.split('=') for pair in args.fold_sequences)}
    if fold_clips:
        clips = [c for loc in sorted(fold_clips) for c in fold_clips[loc] if c['location'] == loc]
    if not clips:
        sys.exit('no sequences found in {}. Run scripts/extract_sequences.py first (needs the videos), or use the '
                 'shipped ones: see the README.'.format(args.sequences_dir))
    locations = sorted({c['location'] for c in clips})
    hyper = SimpleNamespace(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, momentum=args.momentum,
                            weight_decay=args.weight_decay, hidden_size=args.hidden_size, seed=args.seed,
                            no_class_weights=False)

    # one GRU per held-out location so no model is tested on a place it trained on
    model_for_location = {}
    for location in locations:
        source = fold_clips.get(location, clips)
        train = training_sequences([c for c in source if c['location'] != location])
        n_changing = sum(1 for c in source if c['location'] != location for o in c['objects']
                         if o['annotation_id'] is not None and (o['labels'] != NO_LABEL).any())
        if args.gru_dir:
            checkpoint = os.path.join(args.gru_dir, 'fold_' + location, 'best.pt')
            if not os.path.exists(checkpoint):
                sys.exit('missing {}'.format(checkpoint))
            print('fold {}: loaded {}'.format(location, checkpoint))
        else:
            checkpoint = fit(train, [], hyper, os.path.join(args.out_dir, 'fold_' + location), verbose=False)
            print('fold {}: GRU trained on {} object sequences from the other locations, {} of them the labeled '
                  'object that changes'.format(location, len(train), n_changing))
        model_for_location[location] = load_checkpoint(checkpoint)

    results = {'sequences_dir': args.sequences_dir, 'fold_sequences': args.fold_sequences, 'gru_dir': args.gru_dir,
               'locations': locations, 'clips': len(clips), 'methods': {
        'rules': score(clips, lambda clip, obj: obj['rule_states']),
        'gru': score(clips, lambda clip, obj: predict_sequence(model_for_location[clip['location']],
                                                               obj['features'])),
    }}
    results['new_objects'] = new_object_scores(clips)
    frames = sum(c['n_frames'] for c in clips)
    seconds = sum(c['seconds_processing'] for c in clips)
    results['frames_per_second'] = frames / seconds if seconds else None

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'results.json'), 'w') as handle:
        json.dump(results, handle, indent=2)
    table = markdown(results)
    with open(os.path.join(args.out_dir, 'results.md'), 'w') as handle:
        handle.write(table)
    print(table)


def markdown(results):
    lines = ['| method | clips right | ' + ' | '.join(EVENTS) + ' | never saw it | per-frame macro-F1 | '
             'false alerts / min | mean delay (s) |', '|---' * (6 + len(EVENTS)) + '|']
    for name, r in results['methods'].items():
        s, f = r['stories'], r['frames']
        rate, delay = f['false_alerts_per_minute'], f['mean_delay_s']
        lines.append('| {} | {}/{} | {} | {} | {:.3f} | {} | {} |'.format(
            name, s['all']['right'], s['all']['clips'],
            ' | '.join('{}/{}'.format(s[e]['right'], s[e]['clips']) for e in EVENTS),
            s['all']['never_saw_it'], f['macro_f1'],
            '-' if rate is None else '{:.2f}'.format(rate), '-' if delay is None else '{:.2f}'.format(delay)))
    lines.append('')
    for name, r in results['methods'].items():
        lines.append('{}: clips right with no alert on any other object {}/{}, per-frame macro-F1 on the labeled '
                     'objects only {:.3f}'.format(name, r['stories']['all']['right_no_clutter_alerts'],
                                                  r['stories']['all']['clips'],
                                                  r['frames_labeled_objects_only']['macro_f1']))
    for name, r in results['methods'].items():
        lines.append('{} macro-F1 by test location: {}'.format(name, ', '.join(
            '{} {:.2f}'.format(k, v) for k, v in r['macro_f1_by_location'].items())))
    lines.append('new objects: {}'.format(results['new_objects']))
    lines.append('processing speed: {:.1f} frames/s'.format(results['frames_per_second'] or 0))
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    main()
