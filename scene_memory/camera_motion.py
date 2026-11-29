'''
Did the camera move since the first frame? Positions are only comparable if the camera stayed put, so
before saying "the backpack moved" we check the background with SIFT features (lecture 8), match them
to the first frame, and fit an affine transform with RANSAC (lectures 9 and 11).

A phone on a tripod that gets bumped or panned a little shifts and slightly rotates/scales the whole
picture, which an affine transform describes (geometry.py explains why we use affine instead of a
homography). Bigger moves (walking with the camera) break that assumption, which is why a frame with too
few RANSAC inliers is marked uncertain instead of trusted.
'''
from dataclasses import dataclass

import cv2
import numpy as np

from scene_memory.geometry import ransac_affine, transform_points


@dataclass
class CameraCheck:
    # maps points in the current frame to the reference (first) frame, so everything in memory can
    # live in one coordinate system
    to_reference: np.ndarray
    # enough RANSAC inliers to trust the transform
    ok: bool
    # the camera moved more than the "noise" threshold
    moved: bool
    n_inliers: int


def background_mask(image_shape, object_boxes):
    '''
    Mask that lets SIFT look only at the background

    Arg(s):
        image_shape : tuple (height, width)
        object_boxes : list[numpy[float]] [x1, y1, x2, y2]
    Returns:
        numpy[uint8] : 255 where keypoints are allowed, 0 inside object boxes
    '''
    # we are asking "did the camera move?", and the objects are exactly the things that might move on their
    # own. a textured bag carried across the room has more SIFT matches than a plain wall, so without this
    # mask RANSAC can pick the bag's motion as the winning consensus and call it camera motion
    height, width = image_shape
    mask = np.full((height, width), 255, dtype=np.uint8)
    for box in object_boxes:
        x1, y1 = max(int(box[0]), 0), max(int(box[1]), 0)
        x2, y2 = min(int(np.ceil(box[2])), width), min(int(np.ceil(box[3])), height)
        mask[y1:y2, x1:x2] = 0
    return mask


class CameraMotionChecker:

    def __init__(self, config):
        self.config = config
        self.sift = cv2.SIFT_create(nfeatures=config.sift_features)
        # crossCheck keeps a match only if A's best match is B and B's best match is A. it's a cheap
        # way to throw out many wrong matches before RANSAC has to deal with them
        self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
        self.reference_keypoints = None
        self.reference_descriptors = None
        self.image_corners = None

    def set_reference(self, frame_bgr, object_boxes=()):
        '''
        Remembers the first frame's background features

        Arg(s):
            frame_bgr : numpy[uint8] H x W x 3
            object_boxes : list[numpy[float]] detected objects, whose keypoints are left out
        '''
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        self.reference_keypoints, self.reference_descriptors = self.sift.detectAndCompute(
            gray, background_mask(gray.shape, object_boxes))
        height, width = gray.shape
        self.image_corners = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                                      dtype=np.float64)

    def check(self, frame_bgr, object_boxes=()):
        '''
        Estimates how the current frame relates to the reference frame

        Arg(s):
            frame_bgr : numpy[uint8] H x W x 3
            object_boxes : list[numpy[float]] detected objects, whose keypoints are left out
        Returns:
            CameraCheck
        '''
        identity = np.eye(3)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self.sift.detectAndCompute(gray, background_mask(gray.shape, object_boxes))

        # a blank wall or a dark frame has almost no SIFT features, nothing to align with
        if descriptors is None or self.reference_descriptors is None or len(keypoints) < 4:
            return CameraCheck(identity, ok=False, moved=False, n_inliers=0)

        matches = self.matcher.match(descriptors, self.reference_descriptors)
        if len(matches) < self.config.min_inliers:
            return CameraCheck(identity, ok=False, moved=False, n_inliers=len(matches))

        current_points = np.array([keypoints[m.queryIdx].pt for m in matches], dtype=np.float64)
        reference_points = np.array([self.reference_keypoints[m.trainIdx].pt for m in matches],
                                    dtype=np.float64)

        # matches on objects that moved, or on people walking by, disagree with the background's motion,
        # so RANSAC treats them as outliers. that is exactly why we use it here
        transform, inliers = ransac_affine(current_points, reference_points,
                                           threshold=self.config.ransac_threshold,
                                           n_iterations=self.config.ransac_iterations)
        n_inliers = int(inliers.sum())
        if n_inliers < self.config.min_inliers:
            return CameraCheck(identity, ok=False, moved=False, n_inliers=n_inliers)

        # how far do the image corners move under the transform? a few pixels is just noise in the fit
        corner_shift = np.linalg.norm(transform_points(self.image_corners, transform) - self.image_corners, axis=1)
        if not np.all(np.isfinite(corner_shift)):
            return CameraCheck(identity, ok=False, moved=False, n_inliers=n_inliers)

        moved = float(corner_shift.mean()) > self.config.camera_moved_pixels
        return CameraCheck(transform if moved else identity, ok=True, moved=moved, n_inliers=n_inliers)
