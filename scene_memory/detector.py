'''
Pretrained torchvision Faster R-CNN on COCO, the two-stage detector from lecture 14.
We don't train one from scratch (proposal: start with public data).
'''
from dataclasses import dataclass

import numpy as np
import torch
import torchvision


@dataclass
class Detection:
    box: np.ndarray        # pixels of the frame given to the detector, not the original video
    class_name: str
    score: float


def pick_device(name='auto'):
    '''
    Picks the torch device, a gpu when there is one

    Arg(s):
        name : str
            'auto', 'cpu', 'cuda', or 'mps'
    Returns:
        torch.device : device to run on
    '''
    if name != 'auto':
        return torch.device(name)
    # gpu is about 8x faster with the same detections (0.06 s vs 0.43 s per frame on an M-series mac)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def load_finetuned(path):
    '''
    Loads a detector fine-tuned by scripts/finetune_detector.py

    Arg(s):
        path : str
            checkpoint path
    Returns:
        torch.nn.Module : Faster R-CNN with a box head for our classes
        list[str] : class names, index 0 is background
    '''
    checkpoint = torch.load(path, map_location='cpu')
    if checkpoint['base'] != 'fasterrcnn_mobilenet_v3_large_fpn':
        raise ValueError('unknown base detector: {}'.format(checkpoint['base']))
    # weights=None since the checkpoint has them, so nothing gets downloaded
    model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
        weights=None, weights_backbone=None, num_classes=len(checkpoint['categories']))
    model.load_state_dict(checkpoint['model_state'])
    return model, checkpoint['categories']


class ObjectDetector:

    def __init__(self, model_name, min_score, tracked_classes, device, min_box_area=0.0, checkpoint=''):
        '''
        Loads the detector and the filters for its output

        Arg(s):
            model_name : str
                'fasterrcnn_mobilenet_v3_large_fpn' or 'fasterrcnn_resnet50_fpn_v2'
            min_score : float
                detections below this confidence are dropped
            tracked_classes : tuple[str]
                COCO class names we keep
            device : torch.device
                device to run on
            min_box_area : float
                detections with a smaller box (in pixels) are dropped
            checkpoint : str
                optional fine-tuned detector, its class list replaces COCO's
        '''
        detection = torchvision.models.detection
        if checkpoint:
            self.model, self.categories = load_finetuned(checkpoint)
        elif model_name == 'fasterrcnn_mobilenet_v3_large_fpn':
            weights = detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
            self.model = detection.fasterrcnn_mobilenet_v3_large_fpn(weights=weights)
        elif model_name == 'fasterrcnn_resnet50_fpn_v2':
            weights = detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
            self.model = detection.fasterrcnn_resnet50_fpn_v2(weights=weights)
        else:
            raise ValueError('unknown detector: {}'.format(model_name))
        if not checkpoint:
            # the model only outputs class indices, the names come from the weights in the same order
            self.categories = weights.meta['categories']

        # eval mode since we never train the detector here
        self.model.eval().to(device)
        self.device = device
        self.min_score = min_score
        self.min_box_area = min_box_area
        self.tracked_classes = set(tracked_classes)

    @torch.no_grad()
    def detect(self, frame_rgb):
        '''
        Runs the detector on one frame and keeps only what we track

        Arg(s):
            frame_rgb : numpy[uint8]
                H x W x 3, RGB order
        Returns:
            list[Detection] : detections past the score, class and area filters
        '''
        # only scale to [0, 1], torchvision detectors resize and normalize inside
        image = torch.from_numpy(frame_rgb).permute(2, 0, 1).float().div(255.0).to(self.device)
        output = self.model([image])[0]

        # no NMS here, the model already ran it per class (lecture 14)
        detections = []
        for box, label, score in zip(output['boxes'].cpu().numpy(),
                                     output['labels'].cpu().numpy(),
                                     output['scores'].cpu().numpy()):
            class_name = self.categories[int(label)]
            area = (box[2] - box[0]) * (box[3] - box[1])
            if score >= self.min_score and class_name in self.tracked_classes and area >= self.min_box_area:
                detections.append(Detection(box.astype(np.float64), class_name, float(score)))
        return detections
