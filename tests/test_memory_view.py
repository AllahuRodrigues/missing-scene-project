import numpy as np

from scene_memory.config import MOVED, NOT_VISIBLE, UNCHANGED
from scene_memory.memory_view import PANEL_WIDTH, MemoryView
from scene_memory.pipeline import FrameResult, ObjectResult


BOX = np.array([20, 20, 60, 70.])


def frame_result(state, time_s, visible=True):
    obj = ObjectResult(object_id=0, class_name='cup', is_new=False, visible=visible, first_seen_time=0.0,
                       last_seen_time=time_s if visible else 0.0, original_box=BOX, original_box_image=BOX,
                       last_box_image=BOX, current_box_image=BOX + 40 if visible else None,
                       features=np.zeros(9, dtype=np.float32), rule_state=state, gru_state=None)
    return FrameResult(time_s, [obj], True, False, 0)


def test_each_change_is_one_event_and_every_output_has_the_right_size():
    view = MemoryView('rules')
    frame = np.full((240, 320, 3), 90, dtype=np.uint8)
    events = []
    for k, state in enumerate([UNCHANGED, UNCHANGED, MOVED, MOVED, MOVED, NOT_VISIBLE, NOT_VISIBLE]):
        result = frame_result(state, k * 0.5, visible=state != NOT_VISIBLE)
        events += [name for _, _, name in view.update(frame, result)]
        rendered = view.render(frame, result)
        assert rendered.shape == (240, 320 + PANEL_WIDTH, 3)

    # the feed reports a change when it happens, not on every frame it stays true
    assert events == ['moved', 'not_visible']
    assert 0 in view.thumbnails

    poster = view.summary(frame, result)
    assert poster.shape[1] == 2 * 320


def test_short_frames_do_not_crash_the_panel():
    view = MemoryView('rules')
    frame = np.zeros((90, 160, 3), dtype=np.uint8)
    result = frame_result(MOVED, 1.0)
    view.update(frame, result)
    assert view.render(frame, result).shape == (90, 160 + PANEL_WIDTH, 3)
