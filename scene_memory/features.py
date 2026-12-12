'''
Per-frame observation x_t for one saved object, the list from the proposal.
Rules and GRU see the same features, so any difference comes from how they use them over time.
'''
import numpy as np

from scene_memory.boxes import box_center


FEATURE_NAMES = ['box_x1', 'box_y1', 'box_x2', 'box_y2', 'shift_x', 'shift_y',
                 'appearance_similarity', 'detector_score', 'visible', 'covered_by_person']
NUM_FEATURES = len(FEATURE_NAMES)

# 5 object widths is already clearly moved, clipping stops one far re-id from dominating the GRU's sums
MAX_SHIFT = 5.0


def build_features(saved, image_width, image_height):
    '''
    Builds the feature vector x_t for one saved object

    Arg(s):
        saved : SavedObject
            with this frame's observation filled in
        image_width, image_height : int
            size of the processed frames
    Returns:
        numpy[float32] : NUM_FEATURES values
    '''
    box = saved.last_box
    original = saved.original_box

    # divide by image size so coordinates are in [0, 1] at any video resolution
    normalized_box = [box[0] / image_width, box[1] / image_height, box[2] / image_width, box[3] / image_height]

    # in object widths / heights, same reason the rule threshold is relative to box size
    original_width = max(original[2] - original[0], 1.0)
    original_height = max(original[3] - original[1], 1.0)
    shift = (box_center(box) - box_center(original)) / np.array([original_width, original_height])
    shift = np.clip(shift, -MAX_SHIFT, MAX_SHIFT)

    return np.array(normalized_box + [shift[0], shift[1], saved.similarity, saved.score,
                                      1.0 if saved.visible else 0.0,
                                      1.0 if saved.covered else 0.0], dtype=np.float32)
