'''
The held-out test on places recorded after every setting was frozen. Nothing gets trained or tuned here:
it uses the detector fine-tuned on our first 3 places and the GRU trained on our first 30 clips, as shipped,
with the default settings in scene_memory/config.py.

Label the new clips into their own folder first (see the README), then:

    python scripts/fresh_test.py

It refuses to run if a "new" place already shows up in data/clips.csv, since then it wouldn't be held out.
'''
import argparse
import csv
import glob
import json
import os
import pickle
import subprocess
import sys
from dataclasses import asdict
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scene_memory.annotations import load_clips, load_object_annotations
from scene_memory.config import Config
from scene_memory.gru_model import load_checkpoint, predict_sequence
from scripts.crossval import bootstrap, clip_story, load_pickups, markdown, score
from scripts.evaluate import new_object_scores
from scripts.extract_sequences import extract_clip


def parse_args():
    parser = argparse.ArgumentParser(description='Frozen test on newly recorded places')
    parser.add_argument('--data-dir', default='data/fresh', help='clips.csv and objects.csv of the new clips')
    parser.add_argument('--old-clips', default='data/clips.csv', help='the clips everything was tuned on')
    parser.add_argument('--detector-checkpoint', default='models/detector_all_locations.pt')
    parser.add_argument('--gru', default='models/gru_all_clips.pt')
    parser.add_argument('--out-dir', default='outputs/fresh')
    parser.add_argument('--skip-extract', action='store_true', help='score sequences already saved, no videos needed')
    parser.add_argument('--sequences-dir', default='',
                        help='where the sequences are or go; default <out-dir>/sequences. results/fresh_frozen/sequences '
                             'holds the ones behind the report')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--allow-seen-locations', action='store_true',
                        help='only for trying the script out on old clips; the result is then NOT held out')
    return parser.parse_args()


def commit_hash():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip() or None
    except OSError:
        return None


def main():
    args = parse_args()
    clips_path = os.path.join(args.data_dir, 'clips.csv')
    objects_path = os.path.join(args.data_dir, 'objects.csv')
    if not os.path.exists(clips_path):
        sys.exit('no {}. Label the new clips first with scripts/label_clips.py --data-dir {} (see the README).'.format(
            clips_path, args.data_dir))
    # scoring saved sequences only needs the GRU, not the 76 MB detector
    for path in ([args.gru] if args.skip_extract else [args.detector_checkpoint, args.gru]):
        if not os.path.exists(path):
            sys.exit('missing {}. To score the saved sequences instead, no videos or detector needed: '
                     'python scripts/fresh_test.py --skip-extract --sequences-dir results/fresh_frozen/sequences'.format(path))

    clips = load_clips(clips_path)
    annotations = load_object_annotations(objects_path) if os.path.exists(objects_path) else {}
    old_locations = {c.location for c in load_clips(args.old_clips)} if os.path.exists(args.old_clips) else set()
    seen = sorted({c.location for c in clips} & old_locations)
    if seen and not args.allow_seen_locations:
        sys.exit('{} already appear in {}, so this would not be a held-out test.'.format(', '.join(seen),
                                                                                         args.old_clips))

    # the settings as shipped; printing them into the results is the record that nothing was changed
    config = Config(detector_checkpoint=args.detector_checkpoint)
    sequences_dir = args.sequences_dir or os.path.join(args.out_dir, 'sequences')
    os.makedirs(sequences_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    if not args.skip_extract:
        options = SimpleNamespace(device=args.device, no_camera_check=False)
        for clip in clips:
            if not os.path.exists(clip.video):
                print('skipping {}: video not found at {}'.format(clip.clip_id, clip.video))
                continue
            data = extract_clip(clip, annotations.get(clip.clip_id, []), config, options)
            with open(os.path.join(sequences_dir, clip.clip_id + '.pkl'), 'wb') as handle:
                pickle.dump(data, handle)
            print('{:28s} {:12s} {} objects'.format(clip.clip_id, clip.location, len(data['objects'])))

    saved = []
    for path in sorted(glob.glob(os.path.join(sequences_dir, '*.pkl'))):
        with open(path, 'rb') as handle:
            saved.append(pickle.load(handle))
    if not saved:
        sys.exit('no sequences in {}'.format(sequences_dir))

    gru = load_checkpoint(args.gru)
    predicts = {'rules': lambda clip, obj: obj['rule_states'],
                'gru': lambda clip, obj: predict_sequence(gru, obj['features'])}
    pickups = load_pickups(objects_path)
    results = {'held_out': not seen, 'commit': commit_hash(), 'settings': asdict(config),
               'detector': args.detector_checkpoint, 'gru': args.gru, 'locations': sorted({c['location'] for c in saved}),
               'clips': len(saved),
               'methods': {name: score(saved, predict, pickups) for name, predict in predicts.items()},
               'new_objects': new_object_scores(saved),
               'bootstrap_95': bootstrap(saved, predicts)}
    results['per_clip'] = {c['clip_id']: {name: dict(zip(('kind', 'outcome', 'alerts_on_other_objects'),
                                                         clip_story(c, lambda o, c=c, p=predict: p(c, o))))
                                          for name, predict in predicts.items()} for c in saved}
    frames = sum(c['n_frames'] for c in saved)
    seconds = sum(c['seconds_processing'] for c in saved)
    results['frames_per_second'] = frames / seconds if seconds else None

    table = markdown(results)
    lines = ['', '| clip | kind | rules | GRU | alerts on other objects (rules / GRU) |', '|---|---|---|---|---|']
    for clip_id, r in results['per_clip'].items():
        lines.append('| {} | {} | {} | {} | {} / {} |'.format(clip_id, r['rules']['kind'], r['rules']['outcome'],
                                                             r['gru']['outcome'], r['rules']['alerts_on_other_objects'],
                                                             r['gru']['alerts_on_other_objects']))
    table += '\n'.join(lines) + '\n'
    if seen:
        table = 'NOT HELD OUT: {} were seen before. Only use this to try the script.\n\n'.format(', '.join(seen)) + table
    with open(os.path.join(args.out_dir, 'results.json'), 'w') as handle:
        json.dump(results, handle, indent=2, default=str)
    with open(os.path.join(args.out_dir, 'results.md'), 'w') as handle:
        handle.write(table)
    print(table)


if __name__ == '__main__':
    main()
