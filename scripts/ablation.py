'''
Redoes report Table 6 (every setting we tried) from the object sequences we saved for each one.
Each row trains its three fold GRUs again with the same settings and seed as crossval.py, then scores both
methods the same way. The first nine rows were extracted with older code (9 input numbers, no person flag),
which is why their sequences are shipped instead of re-extracted. Takes about 5 minutes on a laptop CPU.

    python scripts/ablation.py
'''
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.crossval import hyperparameters, load_folds, run


def folds(folder):
    return ['{}={}'.format(place, os.path.join(folder, place)) for place in ('courtyard', 'library', 'lounge')]


# (row of Table 6, plain sequences folder or None, per-location folders)
ROWS = [
    ('fast, 0.6, all classes (start)', 'results/ablation/01_fast_0.6_all_classes', []),
    ('fast, 0.4, all classes', 'results/ablation/02_fast_0.4_all_classes', []),
    ('big, 0.6, all classes', 'results/ablation/03_big_0.6_all_classes', []),
    ('big, 0.4, all classes', 'results/ablation/04_big_0.4_all_classes', []),
    ('fast, 0.6, carried only', 'results/ablation/05_fast_0.6_carried', []),
    ('fast, 0.4, carried only', 'results/ablation/06_fast_0.4_carried', []),
    ('big, 0.4, carried only', 'results/ablation/07_big_0.4_carried', []),
    ('+ duplicates merged, 1 s rule', 'results/ablation/08_merged_1s_rule', []),
    ('+ fine-tuned detector', None, folds('results/ablation/09_finetuned')),
    ('+ person check (final)', None, folds('results/sequences')),
]


def main():
    parser = argparse.ArgumentParser(description='Redo report Table 6 from the saved sequences')
    parser.add_argument('--out-dir', default='outputs/ablation')
    args = parser.parse_args()
    # crossval.py's defaults, so every row trains exactly like the final one
    hyper = hyperparameters(argparse.Namespace(epochs=60, batch_size=16, lr=0.05, momentum=0.9, weight_decay=5e-4,
                                               hidden_size=32, seed=480))

    lines = ['| setting | clips right (rules / GRU) | never found | macro-F1 (rules / GRU) | alerts / min (rules / GRU) '
             '| new objects right / reported |', '|---|---|---|---|---|---|']
    table = {}
    for k, (name, folder, fold_sequences) in enumerate(ROWS, start=1):
        clips, fold_clips = load_folds(folder or fold_sequences[0].split('=', 1)[1], fold_sequences)
        results = run(clips, fold_clips, hyper, os.path.join(args.out_dir, 'row_{:02d}'.format(k)), verbose=False)
        rules, gru = results['methods']['rules'], results['methods']['gru']
        table[name] = {method: {'clips_right': r['stories']['all']['right'],
                                'never_found': r['stories']['all']['never_saw_it'],
                                'macro_f1': r['frames']['macro_f1'],
                                'alerts_per_minute': r['frames']['false_alerts_per_minute']}
                       for method, r in (('rules', rules), ('gru', gru))}
        table[name]['new_objects'] = results['new_objects']
        lines.append('| {} | {} / {} | {} | {:.2f} / {:.2f} | {:.1f} / {:.1f} | {} / {} |'.format(
            name, rules['stories']['all']['right'], gru['stories']['all']['right'],
            rules['stories']['all']['never_saw_it'], rules['frames']['macro_f1'], gru['frames']['macro_f1'],
            rules['frames']['false_alerts_per_minute'], gru['frames']['false_alerts_per_minute'],
            results['new_objects']['correct'], results['new_objects']['reported']))
        print(lines[-1])

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'results.json'), 'w') as handle:
        json.dump(table, handle, indent=2)
    with open(os.path.join(args.out_dir, 'results.md'), 'w') as handle:
        handle.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
