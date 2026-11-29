'''
Drawing the before-and-after boxes on the video (proposal: "display before-and-after boxes on the video").
'''
import cv2
import numpy as np

from scene_memory.boxes import box_center
from scene_memory.config import MOVED, NOT_VISIBLE, STATE_NAMES, UNCHANGED


# OpenCV colors are (blue, green, red)
STATE_COLORS = {UNCHANGED: (0, 200, 0), MOVED: (0, 140, 255), NOT_VISIBLE: (0, 0, 255)}
NEW_COLOR = (255, 128, 0)
ORIGINAL_COLOR = (170, 170, 170)


def _rectangle(image, box, color, thickness):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)


def text_on_dark(image, text, x, y, color, scale=0.45):
    '''
    Writes text on a small dark box so it stays readable on bright and dark backgrounds

    Arg(s):
        image : numpy[uint8] drawn on in place
        text : str
        x, y : int bottom-left corner of the text
        color : tuple BGR
        scale : float font size
    '''
    # a filled box instead of a thick black outline: with this OpenCV's font a thick and a thin copy of the
    # same text come out different widths, so an outline smears instead of lining up
    (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(image, (x - 2, y - height - 3), (x + width + 2, y + baseline), (0, 0, 0), -1)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _label(image, text, box, color):
    text_on_dark(image, text, int(box[0]), max(14, int(box[1]) - 4), color)


def chosen_state(result, method):
    # the gru answer when the demo runs the GRU, otherwise the rules
    if method == 'gru' and result.gru_state is not None:
        return result.gru_state
    return result.rule_state


def draw_frame(frame_bgr, frame_result, method='rules'):
    '''
    Arg(s):
        frame_bgr : numpy[uint8] H x W x 3
        frame_result : FrameResult
        method : str 'rules' or 'gru'
    Returns:
        numpy[uint8] : annotated copy of the frame
    '''
    image = frame_bgr.copy()
    for result in frame_result.objects:
        state = chosen_state(result, method)
        color = STATE_COLORS[state]
        name = STATE_NAMES[state].replace('_', ' ')
        if result.is_new and state == UNCHANGED:
            color, name = NEW_COLOR, 'NEW'
        text = '#{} {} {}'.format(result.object_id, result.class_name, name)

        if state == NOT_VISIBLE:
            # gone: one red box on the spot where it belonged is the whole story (the demo's ghost sits
            # in it too); a second box at the last place we glimpsed it just clutters the picture
            _rectangle(image, result.original_box_image, color, 2)
            _label(image, text, result.original_box_image, color)
            continue

        # the earlier position is only interesting when something changed
        if state != UNCHANGED:
            _rectangle(image, result.original_box_image, ORIGINAL_COLOR, 1)
            _label(image, '#{} was here'.format(result.object_id), result.original_box_image, ORIGINAL_COLOR)

        if result.visible and result.current_box_image is not None:
            _rectangle(image, result.current_box_image, color, 2)
            _label(image, text, result.current_box_image, color)
            if state == MOVED:
                start = tuple(int(v) for v in box_center(result.original_box_image))
                end = tuple(int(v) for v in box_center(result.current_box_image))
                cv2.arrowedLine(image, start, end, color, 2, tipLength=0.05)
        else:
            # not seen this frame: thin box where we last saw it
            _rectangle(image, result.last_box_image, color, 1)
            _label(image, text, result.last_box_image, color)

    status = 't={:.1f}s  method={}  camera={}'.format(
        frame_result.time_s, method,
        'uncertain' if not frame_result.camera_ok else ('moved' if frame_result.camera_moved else 'fixed'))
    cv2.rectangle(image, (0, 0), (image.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(image, status, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.ascontiguousarray(image)
