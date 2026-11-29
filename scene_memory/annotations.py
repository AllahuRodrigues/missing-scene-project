'''
Reading our clip annotations and turning them into a ground-truth state for every frame.

Two CSV files (format documented in data/README.md):
    clips.csv    clip_id, video, location, setting, split
    objects.csv  clip_id, object_id, class_name, event, pickup_time, change_time,
                 x1, y1, x2, y2, final_x1, final_y1, final_x2, final_y2, block_start, block_end

event is one of: none, moved, removed, occluded, new
'''
import csv
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

from scene_memory.boxes import box_iou, scale_box
from scene_memory.config import MOVED, NO_LABEL, NOT_VISIBLE, UNCHANGED


EVENTS = ('none', 'moved', 'removed', 'occluded', 'new')


@dataclass
class ClipInfo:
    clip_id: str
    video: str
    location: str
    setting: str        # indoor / outdoor
    split: str          # train / val / test, decided by location (proposal: held-out locations)


@dataclass
class ObjectAnnotation:
    clip_id: str
    object_id: str
    class_name: str
    event: str
    pickup_time: Optional[float]     # someone starts carrying it (moved / removed)
    change_time: Optional[float]     # it is set down at the new spot (moved), out of view (removed), appears (new)
    box: Optional[np.ndarray]        # where it starts, in original video pixels
    final_box: Optional[np.ndarray]  # where it ends up (moved / new)
    block_start: Optional[float]     # temporary obstruction (occluded)
    block_end: Optional[float]


def _number(text):
    # empty cells mean "not applicable" for this event type
    text = (text or '').strip()
    return float(text) if text else None


def _box(row, prefix=''):
    values = [_number(row.get(prefix + key)) for key in ('x1', 'y1', 'x2', 'y2')]
    if any(v is None for v in values):
        return None
    return np.array(values, dtype=np.float64)


def load_clips(path):
    '''
    Arg(s):
        path : str clips.csv
    Returns:
        list[ClipInfo] with video paths made relative to the csv's folder
    '''
    folder = os.path.dirname(os.path.abspath(path))
    clips = []
    with open(path, newline='') as handle:
        for row in csv.DictReader(handle):
            video = row['video'].strip()
            if not os.path.isabs(video):
                video = os.path.normpath(os.path.join(folder, video))
            clips.append(ClipInfo(row['clip_id'].strip(), video, row['location'].strip(),
                                  row['setting'].strip(), row['split'].strip()))
    return clips


def load_object_annotations(path):
    '''
    Arg(s):
        path : str objects.csv
    Returns:
        dict[str, list[ObjectAnnotation]] : annotations grouped by clip_id
    '''
    by_clip = {}
    with open(path, newline='') as handle:
        for row in csv.DictReader(handle):
            event = row['event'].strip()
            if event not in EVENTS:
                raise ValueError('unknown event "{}" for object {} in clip {}'.format(
                    event, row['object_id'], row['clip_id']))
            annotation = ObjectAnnotation(
                clip_id=row['clip_id'].strip(),
                object_id=row['object_id'].strip(),
                class_name=row['class_name'].strip(),
                event=event,
                pickup_time=_number(row.get('pickup_time')),
                change_time=_number(row.get('change_time')),
                box=_box(row),
                final_box=_box(row, 'final_'),
                block_start=_number(row.get('block_start')),
                block_end=_number(row.get('block_end')))
            by_clip.setdefault(annotation.clip_id, []).append(annotation)
    return by_clip


def label_at(annotation, time_s):
    '''
    Ground-truth state of an annotated object at one moment

    Arg(s):
        annotation : ObjectAnnotation or None (None = an object nobody annotated)
        time_s : float
    Returns:
        int : UNCHANGED, MOVED, NOT_VISIBLE, or NO_LABEL
    '''
    # every staged clip has all of its changes annotated, so an object nobody annotated stayed where it was
    if annotation is None:
        return UNCHANGED
    # occluded objects never left; "not visible" means taken away, so a person standing in front of the
    # bag is exactly the case the system should NOT report. that is the point of the occlusion clips
    if annotation.event in ('none', 'occluded'):
        return UNCHANGED
    # new objects are judged by the matching stage, not the GRU (proposal: evaluated separately)
    if annotation.event == 'new':
        return NO_LABEL

    # while someone is carrying it, the object is neither in its old place nor settled anywhere,
    # so we don't grade those frames at all
    if annotation.pickup_time is not None and annotation.pickup_time <= time_s < annotation.change_time:
        return NO_LABEL
    if time_s < annotation.change_time:
        return UNCHANGED
    return MOVED if annotation.event == 'moved' else NOT_VISIBLE


def match_objects_to_annotations(objects, annotations, scale, min_iou=0.3):
    '''
    Decides which saved object each annotation refers to, by box overlap

    Arg(s):
        objects : list of (object_id, class_name, original_box, is_new); boxes in processed-frame pixels
        annotations : list[ObjectAnnotation]; boxes in original video pixels
        scale : float original pixels -> processed pixels
        min_iou : float
    Returns:
        dict[int, ObjectAnnotation] : saved object id -> its annotation
    '''
    candidates = []
    for object_id, class_name, original_box, is_new in objects:
        for k, annotation in enumerate(annotations):
            # objects from the start of the clip are compared with where the annotation says it starts;
            # objects that appeared later are compared with where the new object ends up
            if annotation.event == 'new':
                if not is_new or annotation.final_box is None:
                    continue
                target = annotation.final_box
            else:
                if is_new or annotation.box is None:
                    continue
                target = annotation.box
            overlap = box_iou(original_box, scale_box(target, scale))
            # we don't require the same class name, since the detector may call our backpack a "handbag".
            # but when the detector found both a cup and the saucer under it ("bowl") on the annotated box,
            # the one with the annotated name should win, so a matching name adds 1 to the score
            if overlap >= min_iou:
                same_name = 1.0 if class_name == annotation.class_name else 0.0
                candidates.append((overlap + same_name, object_id, k))

    # same greedy one-to-one assignment as the tracker
    candidates.sort(reverse=True)
    used_objects, used_annotations, assignment = set(), set(), {}
    for _, object_id, k in candidates:
        if object_id in used_objects or k in used_annotations:
            continue
        used_objects.add(object_id)
        used_annotations.add(k)
        assignment[object_id] = annotations[k]
    return assignment
