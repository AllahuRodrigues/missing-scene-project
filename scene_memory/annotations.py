'''
Loads our clip annotations (clips.csv, objects.csv, columns in data/README.md) and turns them into a
ground-truth state for every frame. event is one of none, moved, removed, occluded, new, camera.
'''
import csv
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

from scene_memory.boxes import box_iou, scale_box
from scene_memory.config import MOVED, NO_LABEL, NOT_VISIBLE, UNCHANGED


# camera: nothing moves but Murad bumps the camera, so every object should stay unchanged
EVENTS = ('none', 'moved', 'removed', 'occluded', 'new', 'camera')


@dataclass
class ClipInfo:
    clip_id: str
    video: str
    location: str
    setting: str
    split: str          # by location, so test locations are never seen in training (proposal)


@dataclass
class ObjectAnnotation:
    clip_id: str
    object_id: str
    class_name: str
    event: str
    pickup_time: Optional[float]
    change_time: Optional[float]     # set down (moved), out of view (removed), or first seen (new)
    box: Optional[np.ndarray]        # original video pixels, not the resized frame
    final_box: Optional[np.ndarray]
    block_start: Optional[float]
    block_end: Optional[float]


def _number(text):
    # empty cells mean not applicable for this event type, not zero
    text = (text or '').strip()
    return float(text) if text else None


def _box(row, prefix=''):
    values = [_number(row.get(prefix + key)) for key in ('x1', 'y1', 'x2', 'y2')]
    if any(v is None for v in values):
        return None
    return np.array(values, dtype=np.float64)


def load_clips(path):
    '''
    Reads clips.csv

    Arg(s):
        path : str
            path to clips.csv
    Returns:
        list[ClipInfo] : clips, video paths resolved against the csv's folder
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
    Reads objects.csv

    Arg(s):
        path : str
            path to objects.csv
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
        annotation : ObjectAnnotation or None
            None for an object we didn't annotate
        time_s : float
            time in the clip, in seconds
    Returns:
        int : UNCHANGED, MOVED, NOT_VISIBLE, or NO_LABEL
    '''
    # every staged change is annotated, so an object we didn't annotate stayed put
    if annotation is None:
        return UNCHANGED
    # occluded objects never left, a person standing in front of the bag is exactly what we should not report
    if annotation.event in ('none', 'occluded', 'camera'):
        return UNCHANGED
    # new objects are graded by the matching stage, not the GRU (proposal: evaluated separately)
    if annotation.event == 'new':
        return NO_LABEL

    # mid-carry it is neither in its old spot nor settled anywhere, so those frames aren't graded
    if annotation.pickup_time is not None and annotation.pickup_time <= time_s < annotation.change_time:
        return NO_LABEL
    if time_s < annotation.change_time:
        return UNCHANGED
    return MOVED if annotation.event == 'moved' else NOT_VISIBLE


def match_objects_to_annotations(objects, annotations, scale, min_iou=0.3):
    '''
    Decides which saved object each annotation refers to, by box overlap

    Arg(s):
        objects : list
            (object_id, class_name, original_box, is_new), boxes in processed-frame pixels
        annotations : list[ObjectAnnotation]
            boxes in original video pixels
        scale : float
            original pixels -> processed pixels
        min_iou : float
            least overlap to count as a match
    Returns:
        dict[int, ObjectAnnotation] : saved object id -> its annotation
    '''
    candidates = []
    for object_id, class_name, original_box, is_new in objects:
        for k, annotation in enumerate(annotations):
            # a late object can only be a "new" annotation, and that one is only known where it ends up
            if annotation.event == 'new':
                if not is_new or annotation.final_box is None:
                    continue
                target = annotation.final_box
            else:
                if is_new or annotation.box is None:
                    continue
                target = annotation.box
            overlap = box_iou(original_box, scale_box(target, scale))
            # no hard name check since the detector may call our backpack a handbag, but a matching name
            # adds 1 so the cup beats the saucer ("bowl") under it on the same box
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
