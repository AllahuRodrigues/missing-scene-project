'''
Bounding box helpers. A box is a numpy array [x1, y1, x2, y2] (top left, bottom right), the same
convention torchvision's detectors return, so we never convert between formats (lecture 14 slide on
box parameterizations: all equivalent, we just pick one and stick to it).
'''
import numpy as np

from scene_memory.geometry import transform_points


def box_area(box):
    '''
    Arg(s):
        box : numpy[float] [x1, y1, x2, y2]
    Returns:
        float : area, 0 for a degenerate box
    '''
    # max with 0 so a flipped or empty box has no area instead of a negative one
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def box_iou(box_a, box_b):
    '''
    Intersection over union (lecture 14)

    Arg(s):
        box_a, box_b : numpy[float] [x1, y1, x2, y2]
    Returns:
        float : IoU in [0, 1]
    '''
    # the intersection is the box between the larger top-left and the smaller bottom-right corner
    intersection = box_area(np.array([max(box_a[0], box_b[0]), max(box_a[1], box_b[1]),
                                      min(box_a[2], box_b[2]), min(box_a[3], box_b[3])]))
    union = box_area(box_a) + box_area(box_b) - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def box_center(box):
    return np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0])


def box_diagonal(box):
    return float(np.hypot(box[2] - box[0], box[3] - box[1]))


def center_shift_ratio(original_box, current_box):
    '''
    How far the center moved, measured in "original box diagonals"

    Arg(s):
        original_box, current_box : numpy[float] [x1, y1, x2, y2]
    Returns:
        float : center distance / original diagonal
    '''
    # dividing by the object's own size makes the threshold mean the same thing for a cup far away
    # and a chair right in front of the camera
    distance = np.linalg.norm(box_center(current_box) - box_center(original_box))
    return float(distance / max(box_diagonal(original_box), 1.0))


def transform_box(box, H):
    '''
    Maps a box through a 3 x 3 transform (lecture 9) and returns the box around the result

    Arg(s):
        box : numpy[float] [x1, y1, x2, y2]
        H : numpy[float64] 3 x 3
    Returns:
        numpy[float] : axis-aligned [x1, y1, x2, y2] around the 4 warped corners
    '''
    corners = np.array([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]])
    warped = transform_points(corners, H)

    # an affine transform can turn the rectangle into a parallelogram, so we take the tightest
    # axis-aligned box around it; if a corner went off to infinity we keep the original box
    if not np.all(np.isfinite(warped)):
        return np.array(box, dtype=np.float64)
    return np.array([warped[:, 0].min(), warped[:, 1].min(), warped[:, 0].max(), warped[:, 1].max()])


def scale_box(box, scale):
    # annotations are drawn on the full-size video, the pipeline runs on a resized copy
    return np.asarray(box, dtype=np.float64) * scale
