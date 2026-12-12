import numpy as np

from scene_memory.config import MOVED, NOT_VISIBLE, UNCHANGED, Config
from scene_memory.detector import Detection
from scene_memory.memory import SceneMemory
from scene_memory.rules import RuleBasedChangeDetector
from tests.helpers import unit_feature


BAG_A = np.array([100, 100, 150, 160.])
BAG_B = np.array([300, 100, 350, 160.])     # far from A, no overlap


def step(memory, rules, time_s, boxes, feature_index=0, camera_ok=True):
    detections = [Detection(box, 'backpack', 0.9) for box in boxes]
    features = np.stack([unit_feature(feature_index) for _ in boxes]) if boxes else np.zeros((0, 512))
    objects = memory.update(detections, [d.box for d in detections], features, time_s)
    return [(obj, rules.update(obj, time_s, camera_ok)) for obj in objects]


def make(config=None):
    config = config or Config()
    return SceneMemory(config), RuleBasedChangeDetector(config), config


def test_object_saved_only_after_confirm_frames():
    memory, rules, config = make()
    for k in range(config.confirm_frames - 1):
        assert step(memory, rules, k * 0.1, [BAG_A]) == []
    saved = step(memory, rules, 0.3, [BAG_A])
    assert len(saved) == 1 and not saved[0][0].is_new


def test_one_frame_false_detection_is_never_saved():
    memory, rules, _ = make()
    step(memory, rules, 0.0, [BAG_A])
    for k in range(1, 5):
        assert step(memory, rules, k * 0.1, []) == []


def test_moved_object_keeps_original_box_and_is_reported_moved():
    memory, rules, config = make()
    for k in range(3):
        step(memory, rules, k * 0.1, [BAG_A])
    # the bag reappears far away; it is re-identified by appearance since the boxes don't overlap
    states = [step(memory, rules, 1.0 + k * 0.1, [BAG_B])[0] for k in range(config.confirm_frames)]
    obj, state = states[-1]
    assert len(memory.objects) == 1
    assert np.allclose(obj.original_box, BAG_A) and np.allclose(obj.last_box, BAG_B)
    assert state == MOVED
    # the first far frames are not enough on their own
    assert states[0][1] == UNCHANGED


def test_short_gap_is_not_a_disappearance_but_long_gap_is():
    memory, rules, config = make()
    for k in range(3):
        step(memory, rules, k * 0.1, [BAG_A])
    assert step(memory, rules, 1.0, [])[0][1] == UNCHANGED                       # 0.8 s missing
    assert step(memory, rules, 0.2 + config.missing_seconds + 0.1, [])[0][1] == NOT_VISIBLE


def test_uncertain_camera_keeps_previous_answer():
    memory, rules, config = make()
    for k in range(3):
        step(memory, rules, k * 0.1, [BAG_A])
    result = step(memory, rules, 10.0, [], camera_ok=False)
    assert result[0][1] == UNCHANGED


def test_object_appearing_after_setup_is_new():
    memory, rules, config = make()
    for k in range(3):
        step(memory, rules, k * 0.1, [BAG_A])
    t = config.setup_seconds + 1.0
    # after the setup period a new object has to stay in view for new_object_seconds
    for k in range(int(config.new_object_seconds * config.process_fps)):
        result = step(memory, rules, t + k * 0.1, [BAG_A, BAG_B], feature_index=0)
    assert len(result) == 2
    assert result[0][0].is_new is False and result[1][0].is_new is True


def test_different_looking_object_is_not_matched_far_away():
    memory, rules, config = make()
    for k in range(3):
        step(memory, rules, k * 0.1, [BAG_A], feature_index=0)
    # a different-looking backpack at B: no overlap and low similarity -> pending, not a match to #0
    result = step(memory, rules, 1.0, [BAG_B], feature_index=1)
    assert result[0][0].visible is False


def test_detector_renaming_the_same_object_still_matches():
    memory, rules, _ = make()
    for k in range(3):
        step(memory, rules, k * 0.1, [BAG_A])
    # same place, same look, but this frame the detector calls it a handbag
    detection = Detection(BAG_A + 2, 'handbag', 0.8)
    objects = memory.update([detection], [detection.box], np.stack([unit_feature(0)]), 0.4)
    assert len(objects) == 1 and objects[0].visible


def test_different_name_far_away_is_not_matched():
    memory, rules, _ = make()
    for k in range(3):
        step(memory, rules, k * 0.1, [BAG_A])
    # looks the same but is somewhere else AND has another name: too weak to call it the same object
    detection = Detection(BAG_B, 'handbag', 0.8)
    objects = memory.update([detection], [detection.box], np.stack([unit_feature(0)]), 0.4)
    assert not objects[0].visible


def test_same_object_under_two_class_names_is_not_a_new_object():
    memory, rules, config = make()
    for k in range(3):
        step(memory, rules, k * 0.1, [BAG_A])
    # the detector also boxes the bag as a "suitcase" on top of the backpack box, every frame after setup
    t = config.setup_seconds + 1.0
    for k in range(5):
        detections = [Detection(BAG_A, 'backpack', 0.9), Detection(BAG_A + 3, 'suitcase', 0.5)]
        features = np.stack([unit_feature(0), unit_feature(1)])
        objects = memory.update(detections, [d.box for d in detections], features, t + k * 0.1)
    assert len(objects) == 1


def test_something_carried_through_the_frame_is_not_a_new_object():
    memory, rules, config = make()
    t = config.setup_seconds + 1.0
    # seen for 5 frames (0.5 s) while being carried past, then gone
    for k in range(5):
        step(memory, rules, t + k * 0.1, [BAG_B])
    assert memory.objects == []
    # something put down and left there for a full second does count
    for k in range(int(config.new_object_seconds * config.process_fps)):
        result = step(memory, rules, t + 1.0 + k * 0.1, [BAG_A])
    assert len(result) == 1 and result[0][0].is_new


def test_missing_clock_pauses_while_a_person_stands_in_the_spot():
    memory, rules, config = make()
    for k in range(3):
        step(memory, rules, k * 0.1, [BAG_A])
    # someone stands in front of the bag for 5 seconds: blocked, not gone
    for k in range(50):
        objects = memory.update([], [], np.zeros((0, 512)), 0.3 + k * 0.1)
        objects[0].covered = True
        state = rules.update(objects[0], 0.3 + k * 0.1)
        assert state == UNCHANGED
    # they walk away and the bag really isn't there: the clock runs again and it's gone after missing_seconds
    t = 5.3
    while t < 5.3 + config.missing_seconds + 0.2:
        objects = memory.update([], [], np.zeros((0, 512)), t)
        state = rules.update(objects[0], t)
        t += 0.1
    assert state == NOT_VISIBLE
