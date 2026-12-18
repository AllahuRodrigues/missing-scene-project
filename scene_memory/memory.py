'''
Scene memory: one record per object, plus the matching that ties each frame's detections to them.
All boxes are in first (reference) frame coordinates, so "moved" means the object moved, not the camera.
'''
from dataclasses import dataclass
from typing import Optional

import numpy as np

from scene_memory.appearance import cosine_similarity
from scene_memory.boxes import box_iou


@dataclass
class SavedObject:
    object_id: int
    class_name: str
    original_box: np.ndarray        # never updated, so a move can't overwrite where it used to be
    last_box: np.ndarray
    appearance: np.ndarray
    first_seen_time: float
    last_seen_time: float
    is_new: bool
    # reset every frame so last frame's observation can't leak into this one
    visible: bool = True
    score: float = 0.0
    similarity: float = 0.0
    current_box_image: Optional[np.ndarray] = None
    covered: bool = False           # a person in front means hidden, not gone


@dataclass
class PendingObject:
    # held back until seen confirm_frames in a row so one-frame false detections never get saved
    class_name: str
    box: np.ndarray                 # reference coordinates
    box_image: np.ndarray           # image coordinates
    appearance: np.ndarray
    score: float
    count: int
    first_time: float


def match_detections(objects, detections, reference_boxes, appearances, config):
    '''
    Greedy matching of detections to saved objects

    Arg(s):
        objects : list[SavedObject]
        detections : list[Detection]
        reference_boxes : list[numpy[float]] detection boxes in reference coordinates
        appearances : numpy[float32] N x 512
        config : Config
    Returns:
        list[tuple[int, int, float]] : (object index, detection index, similarity) pairs
        list[int] : indices of detections that matched nothing
    '''
    candidates = []
    for i, saved in enumerate(objects):
        for j, detection in enumerate(detections):
            overlap = box_iou(saved.last_box, reference_boxes[j])
            similarity = cosine_similarity(saved.appearance, appearances[j])

            if detection.class_name == saved.class_name:
                # same object if it barely moved (overlap) or moved but still looks the same (re-id)
                same_object = overlap >= config.match_iou or similarity >= config.reid_similarity
            else:
                # the detector flips names (cup / bowl), so a new name needs overlap AND same look
                same_object = overlap >= config.match_iou and similarity >= config.reid_similarity
            if same_object:
                candidates.append((overlap + similarity, i, j, similarity))

    # greedy instead of optimal assignment, with a handful of objects per scene they almost always agree
    candidates.sort(reverse=True)
    used_objects = set()
    used_detections = set()
    matches = []
    for _, i, j, similarity in candidates:
        if i in used_objects or j in used_detections:
            continue
        used_objects.add(i)
        used_detections.add(j)
        matches.append((i, j, similarity))

    unmatched = [j for j in range(len(detections)) if j not in used_detections]
    return matches, unmatched


def suppress_duplicates(unmatched, matched, detections, reference_boxes, duplicate_iou):
    '''
    Cross-class non-maximal suppression (lecture 14) on the detections that matched nothing

    Arg(s):
        unmatched : list[int] detection indices that matched no saved object
        matched : list[int] detection indices that did
        detections : list[Detection]
        reference_boxes : list[numpy[float]]
        duplicate_iou : float overlap above which two boxes are the same thing
    Returns:
        list[int] : the unmatched detections that are really something else
    '''
    kept = []
    for j in sorted(unmatched, key=lambda j: -detections[j].score):
        if any(box_iou(reference_boxes[j], reference_boxes[k]) >= duplicate_iou for k in matched + kept):
            continue
        kept.append(j)
    return kept


class SceneMemory:

    def __init__(self, config):
        self.config = config
        self.objects = []
        self.pending = []
        self.next_id = 0

    def update(self, detections, reference_boxes, appearances, time_s):
        '''
        Updates the memory with one frame of detections

        Arg(s):
            detections : list[Detection] boxes in image coordinates
            reference_boxes : list[numpy[float]] the same boxes in reference coordinates
            appearances : numpy[float32] N x 512
            time_s : float seconds since the start of the video
        Returns:
            list[SavedObject] : every saved object, with this frame's observation filled in
        '''
        # start everything as not seen, matching turns the seen ones back on
        for saved in self.objects:
            saved.visible = False
            saved.covered = False
            saved.score = 0.0
            saved.similarity = 0.0
            saved.current_box_image = None

        matches, unmatched = match_detections(self.objects, detections, reference_boxes, appearances,
                                              self.config)
        for i, j, similarity in matches:
            saved = self.objects[i]
            saved.visible = True
            saved.last_box = np.array(reference_boxes[j])
            saved.last_seen_time = time_s
            saved.score = detections[j].score
            saved.similarity = similarity
            saved.current_box_image = np.array(detections[j].box)
            momentum = self.config.appearance_momentum
            updated = momentum * saved.appearance + (1.0 - momentum) * appearances[j]
            # re-normalize so the dot product stays a cosine similarity
            saved.appearance = updated / max(np.linalg.norm(updated), 1e-12)

        unmatched = suppress_duplicates(unmatched, [j for _, j, _ in matches], detections, reference_boxes,
                                        self.config.duplicate_iou)
        self._update_pending([detections[j] for j in unmatched],
                             [reference_boxes[j] for j in unmatched],
                             [appearances[j] for j in unmatched], time_s)
        return self.objects

    def _update_pending(self, detections, reference_boxes, appearances, time_s):
        '''
        Continues or starts pending candidates and saves the ones seen long enough

        Arg(s):
            detections : list[Detection] that matched no saved object
            reference_boxes : list[numpy[float]]
            appearances : list[numpy[float32]]
            time_s : float
        '''
        still_pending = []
        used = set()
        for detection, box, appearance in zip(detections, reference_boxes, appearances):
            best_index = None
            best_overlap = self.config.pending_iou
            for k, candidate in enumerate(self.pending):
                if k in used or candidate.class_name != detection.class_name:
                    continue
                overlap = box_iou(candidate.box, box)
                if overlap >= best_overlap:
                    best_index = k
                    best_overlap = overlap

            if best_index is None:
                still_pending.append(PendingObject(detection.class_name, np.array(box), np.array(detection.box),
                                                   appearance, detection.score, count=1, first_time=time_s))
            else:
                used.add(best_index)
                candidate = self.pending[best_index]
                candidate.box = np.array(box)
                candidate.box_image = np.array(detection.box)
                candidate.appearance = appearance
                candidate.score = detection.score
                candidate.count += 1
                still_pending.append(candidate)

        # has to be consecutive frames, so a candidate missed this frame is dropped
        self.pending = []
        for candidate in still_pending:
            # most fake new objects on our clips were things carried past, seen for a few frames and then gone,
            # so mid-clip objects need new_object_seconds in view (with duplicate merging, fake new objects went 37 -> 14)
            needed = self.config.confirm_frames
            if candidate.first_time >= self.config.setup_seconds:
                needed = max(needed, int(round(self.config.new_object_seconds * self.config.process_fps)))
            if candidate.count >= needed:
                self.objects.append(SavedObject(
                    object_id=self.next_id,
                    class_name=candidate.class_name,
                    original_box=candidate.box.copy(),
                    last_box=candidate.box.copy(),
                    appearance=candidate.appearance.copy(),
                    first_seen_time=candidate.first_time,
                    last_seen_time=time_s,
                    is_new=candidate.first_time >= self.config.setup_seconds,
                    visible=True,
                    score=candidate.score,
                    similarity=1.0,
                    current_box_image=candidate.box_image.copy()))
                self.next_id += 1
            else:
                self.pending.append(candidate)
