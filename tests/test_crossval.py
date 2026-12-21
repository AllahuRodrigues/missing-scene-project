import numpy as np

from scene_memory.config import MOVED, NOT_VISIBLE, UNCHANGED
from scripts.crossval import clip_story, story_table


def clip(event, states, saved=True, clutter_states=None):
    objects = []
    if saved:
        objects.append({'annotation_id': 'obj', 'is_new': event == 'new', 'states': np.array(states)})
    if clutter_states is not None:
        objects.append({'annotation_id': None, 'is_new': False, 'states': np.array(clutter_states)})
    return {'clip_id': event, 'annotations': [{'object_id': 'obj', 'event': event}], 'objects': objects}


predict = lambda o: o['states']


def test_story_outcomes():
    assert clip_story(clip('moved', [0, 0, 1, 1]), predict)[1] == 'right'
    assert clip_story(clip('moved', [0, 1, 1, 0]), predict)[1] == 'wrong'           # has to END moved
    assert clip_story(clip('removed', [0, 0, 2]), predict)[1] == 'right'
    assert clip_story(clip('occluded', [0, 2, 0]), predict)[1] == 'wrong'         # any alert is a false alarm
    assert clip_story(clip('none', [0, 0, 0]), predict)[1] == 'right'
    assert clip_story(clip('new', [0, 0]), predict)[1] == 'right'
    assert clip_story(clip('moved', [], saved=False), predict)[1] == 'never saw it'


def test_clutter_alerts_are_counted_separately():
    event, outcome, clutter = clip_story(clip('none', [0, 0], clutter_states=[0, 2]), predict)
    assert outcome == 'right' and clutter == 1
    table = story_table([('a', 'none', 'right', 1), ('b', 'moved', 'never saw it', 0)])
    assert table['all'] == {'clips': 2, 'right': 1, 'wrong': 0, 'never_saw_it': 1, 'right_no_clutter_alerts': 0,
                            'clutter_alerts': 1}


def test_strict_count_drops_clips_with_clutter_alerts():
    # a clip whose own object is right still fails the strict count if anything else raised an alert
    table = story_table([('a', 'none', 'right', 0), ('b', 'occluded', 'right', 2), ('c', 'moved', 'wrong', 0)])
    assert table['all']['right'] == 2 and table['all']['right_no_clutter_alerts'] == 1


def test_delay_from_pickup_counts_reports_made_mid_carry():
    from scripts.evaluate import evaluate_method
    times = np.arange(10) * 1.0
    obj = {'annotation_id': 'obj', 'is_new': False, 'event': 'moved', 'change_time': 6.0, 'times': times,
           'labels': np.array([0] * 4 + [-1] * 2 + [1] * 4), 'states': np.array([0] * 5 + [1] * 5)}
    clip_data = {'clip_id': 'c', 'duration': 10.0, 'annotations': [{'object_id': 'obj', 'event': 'moved'}],
                 'objects': [obj]}
    result = evaluate_method([clip_data], lambda o: o['states'], {('c', 'obj'): 4.0})
    # reported at 5 s: 1 s after pick-up, before the 6 s set-down, which the set-down delay can only call 0
    assert result['delay_from_pickup_s']['moved']['mean'] == 1.0
    assert result['reported_before_set_down'] == 1
    assert result['mean_delay_s'] == 0.0


def test_look_alike_clip_needs_both_objects_right():
    states = {'a': np.array([0, 0, 1, 1]), 'b': np.array([0, 0, 0, 0])}
    objects = [{'annotation_id': k, 'is_new': False, 'states': v} for k, v in states.items()]
    clip_data = {'clip_id': 'x', 'objects': objects,
                 'annotations': [{'object_id': 'a', 'event': 'moved'}, {'object_id': 'b', 'event': 'none'}]}
    assert clip_story(clip_data, predict)[:2] == ('look-alike', 'right')
    # the twin that stayed put getting called moved, the mix-up we filmed this clip to catch
    states['b'][2:] = 1
    assert clip_story(clip_data, predict)[:2] == ('look-alike', 'wrong')


def test_camera_bump_clip_must_stay_unchanged():
    assert clip_story(clip('camera', [0, 0, 0]), predict)[:2] == ('camera', 'right')
    assert clip_story(clip('camera', [0, 1, 1]), predict)[:2] == ('camera', 'wrong')


def test_clip_with_nothing_labeled_counts_alerts_on_everything():
    clip_data = {'clip_id': 'x', 'annotations': [],
                 'objects': [{'annotation_id': None, 'is_new': False, 'states': np.array([0, 2])}]}
    assert clip_story(clip_data, predict)[:2] == ('none', 'wrong')
