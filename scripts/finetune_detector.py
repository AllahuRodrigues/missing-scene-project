'''
Fine-tunes the fast Faster R-CNN on our own objects (backpack, bottle, book), using the boxes from
scripts/make_detector_labels.py.

Why: on our clips the COCO detector found the labeled object in only 65% of the frames where it sat in plain
view, and our backpack lying flat almost never ("bench", "bed", or nothing). That was the reason 10 of the
30 clips failed. This is transfer learning, same idea as Assignment 03: keep what the network learned on COCO
and retrain the parts that decide what is what.

What gets trained: the backbone (MobileNetV3, the part that finds edges, textures, and parts, lectures 12-13)
stays frozen. The feature pyramid, the region proposal network, and the box head are trained, and the last
classification layer is replaced so it outputs our 3 classes + background instead of COCO's 91.

Training only ever uses the locations given, so for the leave-one-location-out test each held-out location
gets a detector that never saw it:

    python scripts/finetune_detector.py --train-locations library lounge --out models/detector_test_courtyard.pt
'''
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from scene_memory.detector import pick_device


CATEGORIES = ['__background__', 'backpack', 'bottle', 'book']


def parse_args():
    parser = argparse.ArgumentParser(description='Fine-tune the detector on our objects')
    parser.add_argument('--labels', default='data/detector_boxes.csv')
    parser.add_argument('--frames-dir', default='outputs/detector_frames')
    parser.add_argument('--train-locations', nargs='+', required=True)
    parser.add_argument('--out', required=True)
    # picked before seeing any fine-tuning result: about 1,500 steps of batch 4, a standard SGD recipe for
    # torchvision detection fine-tuning
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--seed', type=int, default=480)
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def load_frames(labels_path, frames_dir, locations):
    '''
    Returns:
        list[tuple[str, numpy, numpy]] : (image path, N x 4 boxes, N class ids) for every frame
    '''
    frames = {}
    with open(labels_path, newline='') as handle:
        for row in csv.DictReader(handle):
            if row['location'] not in locations:
                continue
            boxes, labels = frames.setdefault(os.path.join(frames_dir, row['frame']), ([], []))
            boxes.append([float(row[k]) for k in ('x1', 'y1', 'x2', 'y2')])
            labels.append(CATEGORIES.index(row['class_name']))
    return [(path, np.array(b, dtype=np.float32), np.array(l, dtype=np.int64)) for path, (b, l) in frames.items()]


def augment(image, boxes, rng):
    '''
    Data augmentation (lecture 13): a random left-right flip and a random brightness / contrast change, so the
    detector doesn't memorize exactly how one room was lit or which side of the table things sat on

    Arg(s):
        image : torch.Tensor 3 x H x W in [0, 1]
        boxes : torch.Tensor N x 4
    Returns:
        torch.Tensor, torch.Tensor : augmented image and boxes
    '''
    width = image.shape[2]
    if rng.random() < 0.5:
        image = image.flip(2)
        boxes = torch.stack([width - boxes[:, 2], boxes[:, 1], width - boxes[:, 0], boxes[:, 3]], dim=1)
    contrast = rng.uniform(0.75, 1.25)
    brightness = rng.uniform(-0.1, 0.1)
    image = ((image - 0.5) * contrast + 0.5 + brightness).clamp(0.0, 1.0)
    return image, boxes


def build_model():
    model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
        weights=torchvision.models.detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT)
    # swap COCO's 91-way classifier (and its box regressor) for one sized to our classes
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, len(CATEGORIES))
    # 750 frames is far too few to retrain the backbone without overfitting, so it stays as COCO trained it
    for parameter in model.backbone.body.parameters():
        parameter.requires_grad = False
    return model


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = pick_device(args.device)

    frames = load_frames(args.labels, args.frames_dir, set(args.train_locations))
    if not frames:
        sys.exit('no labeled frames for {}'.format(args.train_locations))
    print('{} training frames from {}'.format(len(frames), ', '.join(args.train_locations)))

    model = build_model().to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(parameters, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    # drop the learning rate 10x for the last third, the usual way detection fine-tuning settles in
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[int(args.epochs * 2 / 3)], gamma=0.1)

    images = {path: torch.from_numpy(cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0
              for path, _, _ in frames}
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(frames))
        total = 0.0
        for first in range(0, len(order), args.batch_size):
            batch_images, targets = [], []
            for k in order[first:first + args.batch_size]:
                path, boxes, labels = frames[k]
                image, box_tensor = augment(images[path], torch.from_numpy(boxes), rng)
                batch_images.append(image.to(device))
                targets.append({'boxes': box_tensor.to(device), 'labels': torch.from_numpy(labels).to(device)})
            # in train mode torchvision's Faster R-CNN returns its losses: RPN objectness + box, and the
            # head's classification (cross-entropy) + box regression
            losses = model(batch_images, targets)
            loss = sum(losses.values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        scheduler.step()
        print('epoch {:2d}  loss {:.3f}  ({:.0f} s)'.format(epoch, total / int(np.ceil(len(order) / args.batch_size)),
                                                          time.time() - start))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({'model_state': model.cpu().state_dict(), 'categories': CATEGORIES,
                'base': 'fasterrcnn_mobilenet_v3_large_fpn', 'train_locations': args.train_locations,
                'hyperparameters': vars(args)}, args.out)
    print('saved {}'.format(args.out))


if __name__ == '__main__':
    main()
