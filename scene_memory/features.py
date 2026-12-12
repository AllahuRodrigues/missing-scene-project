'''
The per-frame observation x_t for one saved object, exactly the list in the proposal:
normalized box coordinates, displacement from the saved position, appearance similarity, detector
confidence, and a visible / missing flag. The rule-based detector and the GRU see the same evidence,
so any difference between them comes from how they use it over time.
'''
import numpy as np

from scene_memory.boxes import box_center


FEATURE_NAMES = ['box_x1', 'box_y1', 'box_x2', 'box_y2', 'shift_x', 'shift_y',
                 'appearance_similarity', 'detector_score', 'visible', 'covered_by_person']
NUM_FEATURES = len(FEATURE_NAMES)

# a shift of 5 object-widths is already "clearly moved"; clipping keeps one far re-identification from
# producing a huge input value that dominates the GRU's weighted sums
MAX_SHIFT = 5.0


def build_features(saved, image_width, image_height):
    '''
    Arg(s):
        saved : SavedObject (with this frame's observation filled in)
        image_width, image_height : int size of the processed frames
    Returns:
        numpy[float32] : NUM_FEATURES values
    '''
    box = saved.last_box
    original = saved.original_box

    # dividing by the image size puts every box coordinate in [0, 1] no matter the video resolution
    normalized_box = [box[0] / image_width, box[1] / image_height, box[2] / image_width, box[3] / image_height]

    # displacement measured in object widths / heights, for the same reason the rule threshold is
    # relative to box size: a far small object and a near big one moving the same real distance
    original_width = max(original[2] - original[0], 1.0)
    original_height = max(original[3] - original[1], 1.0)
    shift = (box_center(box) - box_center(original)) / np.array([original_width, original_height])
    shift = np.clip(shift, -MAX_SHIFT, MAX_SHIFT)

    return np.array(normalized_box + [shift[0], shift[1], saved.similarity, saved.score,
                                      1.0 if saved.visible else 0.0,
                                      1.0 if saved.covered else 0.0], dtype=np.float32)
