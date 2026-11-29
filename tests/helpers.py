'''
Fake detector and encoder so the tests exercise the real memory / rules / pipeline code without
downloading pretrained weights.
'''
import numpy as np

from scene_memory.detector import Detection


class ScriptedDetector:
    '''Returns a pre-written list of detections for each call, one entry per frame.'''

    def __init__(self, frames):
        self.frames = frames
        self.calls = 0

    def detect(self, frame_rgb):
        detections = self.frames[self.calls] if self.calls < len(self.frames) else []
        self.calls += 1
        return [Detection(np.array(box, dtype=np.float64), name, score) for box, name, score in detections]


class ClassNameEncoder:
    '''Every object gets the same unit feature, like a perfect appearance model for one object.'''

    def encode(self, frame_rgb, boxes):
        features = np.zeros((len(boxes), 512), dtype=np.float32)
        features[:, 0] = 1.0
        return features


def unit_feature(index):
    feature = np.zeros(512, dtype=np.float32)
    feature[index] = 1.0
    return feature


def textured_image(height=240, width=320, seed=0):
    '''Random smoothed noise: lots of SIFT keypoints, like a cluttered room.'''
    import cv2
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 255, (height // 4, width // 4, 3), dtype=np.uint8)
    return cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)
