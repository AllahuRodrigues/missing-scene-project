'''
Appearance features for object crops. When an object is moved its new box does not overlap the old one,
so IoU alone cannot tell us it is the same object; we compare what the crops look like instead.

We use a ResNet18 pretrained on ImageNet (lecture 13; same network as Exercise 05 and Assignment 03)
with the last classification layer removed, so each crop becomes a 512-number description. Early layers
respond to edges and blobs, later ones to object parts (lecture 12), which is a much more stable
"fingerprint" of a bag than raw pixels when the lighting or viewing angle changes a little.
'''
import numpy as np
import torch
import torch.nn.functional as F
import torchvision


# ImageNet mean and std, the same normalization the network saw during its training
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
CROP_SIZE = 224


class AppearanceEncoder:

    def __init__(self, device):
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
        network = torchvision.models.resnet18(weights=weights)
        # replacing the final fully connected layer with identity gives us the 512-d pooled feature
        # instead of 1000 ImageNet class scores
        network.fc = torch.nn.Identity()
        self.network = network.eval().to(device)
        self.device = device

    @torch.no_grad()
    def encode(self, frame_rgb, boxes):
        '''
        Arg(s):
            frame_rgb : numpy[uint8] H x W x 3
            boxes : list[numpy[float]] [x1, y1, x2, y2]
        Returns:
            numpy[float32] : N x 512, each row has length 1
        '''
        if len(boxes) == 0:
            return np.zeros((0, 512), dtype=np.float32)

        height, width = frame_rgb.shape[:2]
        image = torch.from_numpy(frame_rgb).permute(2, 0, 1).float().div(255.0)
        crops = []
        for box in boxes:
            # clip to the image and keep at least 2 pixels, a box hanging off the edge would crash the slice
            x1 = int(np.clip(np.floor(box[0]), 0, width - 2))
            y1 = int(np.clip(np.floor(box[1]), 0, height - 2))
            x2 = int(np.clip(np.ceil(box[2]), x1 + 2, width))
            y2 = int(np.clip(np.ceil(box[3]), y1 + 2, height))
            crop = image[:, y1:y2, x1:x2].unsqueeze(0)
            # every crop is resized to the size the network was trained on, so all features are comparable
            crop = F.interpolate(crop, size=(CROP_SIZE, CROP_SIZE), mode='bilinear', align_corners=False)
            crops.append((crop[0] - IMAGENET_MEAN) / IMAGENET_STD)

        features = self.network(torch.stack(crops).to(self.device))
        # unit length means the dot product of two features is their cosine similarity in [-1, 1]
        features = F.normalize(features, dim=1)
        return features.cpu().numpy().astype(np.float32)


def cosine_similarity(feature_a, feature_b):
    '''
    Arg(s):
        feature_a, feature_b : numpy[float32] unit-length vectors
    Returns:
        float : similarity, 1 means identical direction
    '''
    # like normalized cross correlation for matching SIFT (lecture 8): higher score, better match
    return float(np.dot(feature_a, feature_b))
