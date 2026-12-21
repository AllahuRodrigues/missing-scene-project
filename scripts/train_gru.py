'''
Trains the GRU on the train split and keeps the checkpoint with the best val macro-F1, test is never touched.
Same recipe as Assignment 03, SGD with momentum, weight decay, and cross-entropy.

    python scripts/train_gru.py --sequences-dir outputs/sequences --out-dir outputs/gru
'''
import argparse
import csv
import glob
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn

from scene_memory.config import NO_LABEL, STATE_NAMES
from scene_memory.features import FEATURE_NAMES
from scene_memory.gru_model import ChangeGRU, predict_sequence
from scene_memory.metrics import confusion_matrix, macro_f1


def parse_args():
    parser = argparse.ArgumentParser(description='Train the GRU change detector')
    parser.add_argument('--sequences-dir', default='outputs/sequences')
    parser.add_argument('--out-dir', default='outputs/gru')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.05)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--hidden-size', type=int, default=32)
    parser.add_argument('--no-class-weights', action='store_true')
    parser.add_argument('--seed', type=int, default=480)
    parser.add_argument('--all-clips', action='store_true',
                        help='train on every clip for the full epochs with no val, like each crossval fold; this is '
                             'how the demo GRU models/gru_five_places.pt was made')
    return parser.parse_args()


def load_split(sequences_dir, split):
    '''
    Loads every labeled object sequence from one split

    Arg(s):
        sequences_dir : str folder of .pkl files from extract_sequences.py
        split : str
    Returns:
        list[tuple[numpy, numpy]] : (features T x F, labels T) for every object with at least one label
    '''
    sequences = []
    for path in sorted(glob.glob(os.path.join(sequences_dir, '*.pkl'))):
        with open(path, 'rb') as handle:
            clip = pickle.load(handle)
        if split != 'all' and clip['split'] != split:
            continue
        for obj in clip['objects']:
            if (obj['labels'] != NO_LABEL).any():
                sequences.append((obj['features'], obj['labels']))
    return sequences


def make_batch(sequences):
    '''
    Pads sequences of different lengths to one tensor

    Arg(s):
        sequences : list[tuple[numpy, numpy]]
    Returns:
        torch.Tensor : B x T_max x F features (zeros after the end)
        torch.Tensor : B x T_max labels (NO_LABEL after the end)
    '''
    max_length = max(len(labels) for _, labels in sequences)
    # width from the data, so sequences saved before the person flag (9 numbers, not 10) still train
    features = torch.zeros(len(sequences), max_length, sequences[0][0].shape[1])
    labels = torch.full((len(sequences), max_length), NO_LABEL, dtype=torch.long)
    for i, (x, y) in enumerate(sequences):
        features[i, :len(y)] = torch.from_numpy(x)
        labels[i, :len(y)] = torch.from_numpy(y)
    # pad at the end so the left to right GRU never sees padding before a real step
    return features, labels


def evaluate(model, sequences, loss_function):
    if not sequences:
        return float('nan'), float('nan')
    model.eval()
    with torch.no_grad():
        features, labels = make_batch(sequences)
        logits, _ = model(features)
        loss = loss_function(logits.reshape(-1, len(STATE_NAMES)), labels.reshape(-1)).item()
    y_true, y_pred = [], []
    for x, y in sequences:
        y_true.extend(y.tolist())
        y_pred.extend(predict_sequence(model, x).tolist())
    return loss, macro_f1(confusion_matrix(y_true, y_pred))


def fit(train, val, args, out_dir, verbose=True):
    '''
    Trains one GRU and saves the best checkpoint

    Arg(s):
        train, val : list[tuple[numpy, numpy]] from load_split (val may be empty)
        args : namespace with lr, momentum, weight_decay, batch_size, epochs, hidden_size, seed, no_class_weights
        out_dir : str where best.pt and training_log.csv go
        verbose : bool print progress every 10 epochs
    Returns:
        str : path of the saved checkpoint
    '''
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    counts = np.bincount(np.concatenate([y[y != NO_LABEL] for _, y in train]), minlength=len(STATE_NAMES))
    if verbose:
        print('train frames per state: ' + ', '.join('{} {}'.format(n, c) for n, c in zip(STATE_NAMES, counts)))

    # 1 / frequency weights, otherwise always saying unchanged is the cheapest way to lower the loss
    if args.no_class_weights:
        class_weights = None
    else:
        class_weights = torch.tensor(counts.sum() / (len(STATE_NAMES) * np.maximum(counts, 1)),
                                     dtype=torch.float32)
    loss_function = nn.CrossEntropyLoss(weight=class_weights, ignore_index=NO_LABEL)

    n_features = train[0][0].shape[1]
    model = ChangeGRU(n_features, args.hidden_size, len(STATE_NAMES))
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                                weight_decay=args.weight_decay)

    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, 'training_log.csv')
    best_path = os.path.join(out_dir, 'best.pt')
    best_f1 = -1.0

    with open(log_path, 'w', newline='') as log_file:
        log = csv.writer(log_file)
        log.writerow(['epoch', 'train_loss', 'val_loss', 'val_macro_f1'])

        for epoch in range(1, args.epochs + 1):
            model.train()
            # reshuffle every epoch so the batches differ, same as Assignment 03
            order = rng.permutation(len(train))
            total_loss = 0.0
            for start in range(0, len(order), args.batch_size):
                features, labels = make_batch([train[i] for i in order[start:start + args.batch_size]])
                logits, _ = model(features)
                loss = loss_function(logits.reshape(-1, len(STATE_NAMES)), labels.reshape(-1))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            train_loss = total_loss / int(np.ceil(len(order) / args.batch_size))

            val_loss, val_f1 = evaluate(model, val, loss_function)
            log.writerow([epoch, '{:.4f}'.format(train_loss), '{:.4f}'.format(val_loss), '{:.4f}'.format(val_f1)])

            # no val data means the epoch number wins, so the last epoch is kept
            score = val_f1 if val else epoch
            if score > best_f1:
                best_f1 = score
                torch.save({'model_state': model.state_dict(), 'input_size': n_features,
                            'hidden_size': args.hidden_size, 'num_states': len(STATE_NAMES),
                            'feature_names': FEATURE_NAMES[:n_features], 'epoch': epoch, 'val_macro_f1': val_f1,
                            'hyperparameters': vars(args)}, best_path)

            if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == args.epochs):
                print('epoch {:3d}  train loss {:.4f}  val loss {:.4f}  val macro-F1 {:.3f}'.format(
                    epoch, train_loss, val_loss, val_f1))
    return best_path


def main():
    args = parse_args()
    train = load_split(args.sequences_dir, 'all' if args.all_clips else 'train')
    val = [] if args.all_clips else load_split(args.sequences_dir, 'val')
    if not train:
        sys.exit('no labeled train sequences found in {}'.format(args.sequences_dir))
    print('train objects: {}  val objects: {}'.format(len(train), len(val)))

    best_path = fit(train, val, args, args.out_dir)
    checkpoint = torch.load(best_path)
    print('best checkpoint: epoch {} (val macro-F1 {:.3f}) -> {}'.format(
        checkpoint['epoch'], checkpoint['val_macro_f1'], best_path))
    print('training log -> {}'.format(os.path.join(args.out_dir, 'training_log.csv')))


if __name__ == '__main__':
    main()
