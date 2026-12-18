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
