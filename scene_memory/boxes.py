'''
Box helpers. A box is [x1, y1, x2, y2], what torchvision's detectors return, so we never convert
between formats (lecture 14: all box parameterizations are equivalent, pick one).
'''
import numpy as np

from scene_memory.geometry import transform_points


def box_area(box):
    '''
    Area of a box

    Arg(s):
        box : numpy[float]
            [x1, y1, x2, y2]
    Returns:
        float : area, 0 for a degenerate box
    '''
    # max with 0 so a flipped box has no area instead of a negative one
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def box_iou(box_a, box_b):
    '''
    Intersection over union (lecture 14)

    Arg(s):
        box_a, box_b : numpy[float]
            [x1, y1, x2, y2]
    Returns:
        float : IoU in [0, 1]
    '''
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
    How far the center moved, in original box diagonals

    Arg(s):
        original_box, current_box : numpy[float]
            [x1, y1, x2, y2]
    Returns:
        float : center distance / original diagonal
    '''
    # relative to its own size so the threshold means the same for a far cup and a near chair
    distance = np.linalg.norm(box_center(current_box) - box_center(original_box))
    return float(distance / max(box_diagonal(original_box), 1.0))


def transform_box(box, H):
    '''
    Maps a box through a 3 x 3 transform (lecture 9) and boxes the result

    Arg(s):
        box : numpy[float]
            [x1, y1, x2, y2]
        H : numpy[float64]
            3 x 3 transform
    Returns:
        numpy[float] : axis-aligned [x1, y1, x2, y2] around the 4 warped corners
    '''
    corners = np.array([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]])
    warped = transform_points(corners, H)

    # a corner sent off to infinity makes the warped box meaningless, so keep the original
    if not np.all(np.isfinite(warped)):
        return np.array(box, dtype=np.float64)
    return np.array([warped[:, 0].min(), warped[:, 1].min(), warped[:, 0].max(), warped[:, 1].max()])


def scale_box(box, scale):
    # annotations are on the full-size video, the pipeline runs on a resized copy
    return np.asarray(box, dtype=np.float64) * scale
