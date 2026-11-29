import cv2
import numpy as np
import pytest

from scene_memory.annotations import label_at, load_clips, load_object_annotations
from scene_memory.config import MOVED, NO_LABEL, UNCHANGED
from scripts.label_clips import Labeler, location_info, save_clip


def tiny_video(path, frames=30, fps=30):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (160, 120))
    for k in range(frames):
        writer.write(np.full((120, 160, 3), k * 8 % 255, dtype=np.uint8))
    writer.release()


def scripted(items):
    items = list(items)

    def next_item(*_):
        if not items:
            raise AssertionError('the labeler asked for more input than the script had')
        return items.pop(0)
    return next_item


def test_labeling_a_moved_object_writes_rows_the_pipeline_can_read(tmp_path):
    video = tmp_path / 'videos' / 'desk_bag_moved.mp4'
    video.parent.mkdir()
    tiny_video(video)
    data_dir = tmp_path / 'data'

    labeler = Labeler(str(video), show=False,
                      # start box, then 2 frames forward + t (pickup), 1 second forward + t (set down), final box
                      read_key=scripted(['b', 'd', 'd', 't', 'l', 't', 'b']),
                      select_box=scripted([(10, 10, 20, 30), (50, 50, 20, 20)]),
                      # a typo in the event is asked again instead of crashing
                      ask=scripted(['bag1', 'Backpack', 'jumped', 'moved', '']))
    rows = labeler.label_objects('desk_bag_moved')

    assert len(rows) == 1
    row = rows[0]
    assert row['class_name'] == 'backpack' and row['event'] == 'moved'
    assert [row['x1'], row['y1'], row['x2'], row['y2']] == [10, 10, 30, 40]
    assert [row['final_x1'], row['final_y1'], row['final_x2'], row['final_y2']] == [50, 50, 70, 70]
    assert row['pickup_time'] == round(2 / 30, 2)
    assert row['change_time'] == round(29 / 30, 2)       # one second past frame 2 is clamped to the last frame

    setting, split = location_info(str(data_dir / 'locations.csv'), 'desk', 'indoor', 'train')
    save_clip(str(video), 'desk', setting, split, rows, str(data_dir))

    clips = load_clips(str(data_dir / 'clips.csv'))
    assert clips[0].clip_id == 'desk_bag_moved' and clips[0].split == 'train'
    assert clips[0].video == str(video)
    annotation = load_object_annotations(str(data_dir / 'objects.csv'))['desk_bag_moved'][0]
    assert label_at(annotation, 0.0) == UNCHANGED
    assert label_at(annotation, 0.5) == NO_LABEL       # being carried
    assert label_at(annotation, 0.97) == MOVED


def test_times_in_the_wrong_order_are_rejected_and_asked_again(tmp_path):
    video = tmp_path / 'clip.mp4'
    tiny_video(video)
    labeler = Labeler(str(video), show=False,
                      # first try: pickup at 0.97 s, set down at 0.93 s (wrong); second try: correct order
                      read_key=scripted(['b', 'l', 't', 'a', 't', 'b',
                                         'b', 'd', 't', 'l', 't', 'b']),
                      select_box=scripted([(1, 1, 5, 5), (9, 9, 5, 5), (1, 1, 5, 5), (9, 9, 5, 5)]),
                      ask=scripted(['cup1', 'cup', 'moved', 'cup1', 'cup', 'moved', '']))
    rows = labeler.label_objects('clip')
    assert len(rows) == 1 and rows[0]['pickup_time'] < rows[0]['change_time']


def test_relabeling_a_clip_replaces_its_rows(tmp_path):
    video = tmp_path / 'clip.mp4'
    tiny_video(video)
    row = {'clip_id': 'clip', 'object_id': 'bag1', 'class_name': 'backpack', 'event': 'none',
           'pickup_time': '', 'change_time': '', 'x1': 1, 'y1': 1, 'x2': 5, 'y2': 5, 'final_x1': '',
           'final_y1': '', 'final_x2': '', 'final_y2': '', 'block_start': '', 'block_end': ''}
    save_clip(str(video), 'desk', 'indoor', 'train', [row], str(tmp_path))
    save_clip(str(video), 'desk', 'indoor', 'train', [dict(row, object_id='bag2')], str(tmp_path))
    objects = load_object_annotations(str(tmp_path / 'objects.csv'))['clip']
    assert [o.object_id for o in objects] == ['bag2']
    assert len(load_clips(str(tmp_path / 'clips.csv'))) == 1


def test_a_location_keeps_its_split(tmp_path):
    path = str(tmp_path / 'locations.csv')
    with pytest.raises(SystemExit):
        location_info(path, 'library', None, None)          # new location needs setting and split
    assert location_info(path, 'library', 'indoor', 'test') == ('indoor', 'test')
    assert location_info(path, 'library', None, None) == ('indoor', 'test')
    with pytest.raises(SystemExit):
        location_info(path, 'library', 'indoor', 'train')    # would leak a test location into training
