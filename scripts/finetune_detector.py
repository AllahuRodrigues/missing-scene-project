'''
Fine-tunes the fast Faster R-CNN on our backpack, bottle, and book (transfer learning like Assignment 03).
Trains only on the given locations so each held-out location gets a detector that never saw it.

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
    # standard torchvision fine-tuning recipe, picked before seeing any result
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--seed', type=int, default=480)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--zoom-out', type=float, default=0.0,
                        help='if > 0, half the frames get shrunk to between this fraction and full size and pasted on a '
                             'plain canvas, so far-away objects show up in training too (0.4 in the report, off by default)')
    return parser.parse_args()


def load_frames(labels_path, frames_dir, locations):
    '''
    Loads the labeled boxes for the given locations, grouped by frame

    Arg(s):
        labels_path : str
            path to detector_boxes.csv
        frames_dir : str
            folder with the saved frames
        locations : set[str]
            locations to keep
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
    Random flip and brightness / contrast change (lecture 13)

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


def zoom_out(image, boxes, rng, smallest):
    '''
    Shrinks the frame onto a plain canvas of the same size, a scale augmentation (lecture 13)

    Arg(s):
        image : torch.Tensor 3 x H x W in [0, 1]
        boxes : torch.Tensor N x 4
        smallest : float smallest scale to draw
    Returns:
        torch.Tensor, torch.Tensor : augmented image and boxes
    '''
    if rng.random() < 0.5:
        return image, boxes
    scale = rng.uniform(smallest, 1.0)
    height, width = image.shape[1:]
    new_height, new_width = int(height * scale), int(width * scale)
    small = torch.nn.functional.interpolate(image[None], size=(new_height, new_width), mode='bilinear',
                                            align_corners=False)[0]
    # mean color instead of black so the border doesn't look like an edge the detector should care about
    canvas = image.mean(dim=(1, 2), keepdim=True).expand(3, height, width).clone()
    left = int(rng.integers(0, width - new_width + 1))
    top = int(rng.integers(0, height - new_height + 1))
    canvas[:, top:top + new_height, left:left + new_width] = small
    shift = torch.tensor([left, top, left, top], dtype=boxes.dtype)
    return canvas, boxes * scale + shift


def build_model():
    model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
        weights=torchvision.models.detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT)
    # our 3 classes + background instead of COCO's 91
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
    # the frames come from make_detector_labels.py, which needs the 30 videos (not in the zip, too big)
    missing = [path for path, _, _ in frames if not os.path.exists(path)]
    if missing:
        sys.exit('{} of {} training frames are missing (first: {}). Run scripts/make_detector_labels.py with the '
                 'videos in ../clips/ first.'.format(len(missing), len(frames), missing[0]))
    print('{} training frames from {}'.format(len(frames), ', '.join(args.train_locations)))

    model = build_model().to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(parameters, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    # 10x lower lr for the last third so the fine-tuning settles in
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
                if args.zoom_out > 0:
                    image, box_tensor = zoom_out(image, box_tensor, rng, args.zoom_out)
                batch_images.append(image.to(device))
                targets.append({'boxes': box_tensor.to(device), 'labels': torch.from_numpy(labels).to(device)})
            # in train mode it returns the RPN and head losses instead of detections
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
