'''
The scene memory: one record per object we have seen, plus the matching (tracking) that connects
this frame's detections to those records.

The key design choice from the proposal: the saved record keeps the ORIGINAL box separately from the
last observed box, so moving an object never overwrites where it used to be. That is what lets us
report "it was here, now it is there" instead of just following the object around like a tracker.

All boxes in memory are in the coordinates of the first (reference) frame. If the camera shifts, the
pipeline maps detections back into reference coordinates first (camera_motion.py), so "moved" always
means the object moved, not the camera.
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
    original_box: np.ndarray        # where it was when first saved, never changes
    last_box: np.ndarray            # where it was last seen
    appearance: np.ndarray          # 512-d ResNet feature, slowly updated
    first_seen_time: float
    last_seen_time: float
    is_new: bool                    # first appeared after the setup period
    # what this frame observed, reset every frame
    visible: bool = True
    score: float = 0.0              # detector confidence this frame, 0 if not seen
    similarity: float = 0.0         # appearance similarity of this frame's match, 0 if not seen
    current_box_image: Optional[np.ndarray] = None   # this frame's box in image pixels (for drawing)
    covered: bool = False           # missing this frame, and a person is standing where it was


@dataclass
class PendingObject:
    # a detection we have not confirmed yet (see Config.confirm_frames)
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
                # two ways to be the same object: it barely moved (boxes overlap), or it moved somewhere
                # else but still looks the same (re-identification by appearance)
                same_object = overlap >= config.match_iou or similarity >= config.reid_similarity
            else:
                # the detector sometimes changes its mind about the name of the same thing from one frame
                # to the next (cup / bowl, backpack / handbag). we accept a different name only when the
                # box overlaps AND the crop looks the same, otherwise the object would go "missing"
                same_object = overlap >= config.match_iou and similarity >= config.reid_similarity
            if same_object:
                candidates.append((overlap + similarity, i, j, similarity))

    # best pairs first, and each object / detection can be used once. this greedy version is simple and,
    # with only a handful of objects per scene, it almost always gives the same answer an optimal
    # assignment would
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
    Non-maximal suppression across classes (lecture 14) for the detections that matched nothing

    The detector runs NMS separately for each class, so one bottle can come back as a "bottle" box and a
    "vase" box on top of each other. On our clips that second box turned into a fake "new object" every time.
    A leftover box sitting on a box that already matched a remembered object is that object again, and of
    several leftover boxes on top of each other we keep the most confident one.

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
        # start every object as "not seen this frame"; matching turns the seen ones back on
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
        Detections that matched no saved object either continue a pending candidate or start a new one.
        A candidate seen confirm_frames times in a row becomes a saved object.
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

        # candidates that were not seen this frame are dropped: they must be seen in consecutive frames
        self.pending = []
        for candidate in still_pending:
            # something showing up mid-clip has to stay in view for new_object_seconds before we call it new:
            # on our clips most fake "new objects" were things a person carried through the frame, detected
            # for 3 frames as they walked past and then gone (visible in ~11% of the frames after)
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
