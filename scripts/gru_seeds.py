'''
Runs the leave-one-location-out test once per GRU seed and reports the mean and standard deviation.
Same sequences, settings, and scoring every time; only the seed (weight init and batch order) changes.
The rules don't depend on a seed, so their numbers come out the same in every run.

    python scripts/gru_seeds.py --fold-sequences courtyard=results/sequences/courtyard \
        library=results/sequences/library lounge=results/sequences/lounge --out-dir outputs/gru_seeds
'''
import argparse
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from scripts.crossval import load_folds, run


# (name in the table, how to read it from one method's results)
MEASURES = [
    ('clips right (of 30)', lambda r: r['stories']['all']['right']),
    ('clips right, no alert on any other object', lambda r: r['stories']['all']['right_no_clutter_alerts']),
    ('per-frame macro-F1, all objects', lambda r: r['frames']['macro_f1']),
    ('per-frame macro-F1, labeled objects only', lambda r: r['frames_labeled_objects_only']['macro_f1']),
    ('not visible precision', lambda r: r['frames']['per_state'][2]['precision']),
    ('not visible recall', lambda r: r['frames']['per_state'][2]['recall']),
    ('false alerts per minute', lambda r: r['frames']['false_alerts_per_minute']),
]


def parse_args():
    parser = argparse.ArgumentParser(description='GRU mean and standard deviation over seeds')
    parser.add_argument('--sequences-dir', default='outputs/real_sequences')
    parser.add_argument('--fold-sequences', nargs='*', default=[])
    parser.add_argument('--seeds', type=int, nargs='+', default=[480, 481, 482, 483, 484])
    parser.add_argument('--out-dir', default='outputs/gru_seeds')
    return parser.parse_args()


def main():
    args = parse_args()
    clips, fold_clips = load_folds(args.sequences_dir, args.fold_sequences)
    per_seed = {}
    for seed in args.seeds:
        # crossval.py's defaults, which we fixed before we had real clips; only the seed changes
        hyper = SimpleNamespace(epochs=60, batch_size=16, lr=0.05, momentum=0.9, weight_decay=5e-4, hidden_size=32,
                                seed=seed, no_class_weights=False)
        results = run(clips, fold_clips, hyper, os.path.join(args.out_dir, 'seed_{}'.format(seed)), verbose=False)
        per_seed[seed] = {method: {name: float(get(results['methods'][method])) for name, get in MEASURES}
                          for method in ('rules', 'gru')}
        print('seed {}: GRU clips right {:.0f}, macro-F1 {:.3f}'.format(
            seed, per_seed[seed]['gru']['clips right (of 30)'], per_seed[seed]['gru']['per-frame macro-F1, all objects']))

    # sample standard deviation (ddof=1), since 5 seeds are a sample of the seeds we could have picked
    summary = {method: {name: {'mean': float(np.mean([per_seed[s][method][name] for s in args.seeds])),
                               'std': float(np.std([per_seed[s][method][name] for s in args.seeds], ddof=1))}
                        for name, _ in MEASURES} for method in ('rules', 'gru')}

    lines = ['| measure | rules | GRU, mean ± std over seeds {} |'.format(', '.join(map(str, args.seeds))),
             '|---|---|---|']
    for name, _ in MEASURES:
        rules, gru = summary['rules'][name], summary['gru'][name]
        digits = 1 if 'clips' in name or 'minute' in name else 3
        lines.append('| {} | {:.{d}f} | {:.{d}f} ± {:.{d}f} |'.format(name, rules['mean'], gru['mean'], gru['std'],
                                                                      d=digits))
    table = '\n'.join(lines) + '\n'

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'results.json'), 'w') as handle:
        json.dump({'seeds': args.seeds, 'fold_sequences': args.fold_sequences, 'per_seed': per_seed,
                   'summary': summary}, handle, indent=2)
    with open(os.path.join(args.out_dir, 'results.md'), 'w') as handle:
        handle.write(table)
    print(table)


if __name__ == '__main__':
    main()
