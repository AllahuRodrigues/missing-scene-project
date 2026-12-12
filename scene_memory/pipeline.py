'''
One frame in, one decision per remembered object out:

    frame -> camera check (SIFT + RANSAC) -> detector -> appearance features -> memory matching
          -> features x_t -> rule-based state (and GRU state if a model is loaded)

The detector and appearance encoder are passed in rather than created here, so the tests can run the
whole pipeline with fake detections and no network downloads.
'''
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from scene_memory.boxes import transform_box
from scene_memory.camera_motion import CameraMotionChecker
from scene_memory.features import build_features
from scene_memory.memory import SceneMemory
from scene_memory.rules import RuleBasedChangeDetector


@dataclass
class ObjectResult:
    object_id: int
    class_name: str
    is_new: bool
    visible: bool
    first_seen_time: float
    last_seen_time: float
    original_box: np.ndarray            # reference coordinates (for evaluation against annotations)
    original_box_image: np.ndarray      # the original position as it appears in the current frame
    last_box_image: np.ndarray          # where it was last seen, in the current frame
    current_box_image: Optional[np.ndarray]
    features: np.ndarray
    rule_state: int
    gru_state: Optional[int]


@dataclass
class FrameResult:
    time_s: float
    objects: list
    camera_ok: bool
    camera_moved: bool
    n_inliers: int


def covered_by(box, people, fraction):
    '''
    Arg(s):
        box : numpy[float] where the object was, in image pixels
        people : list[numpy[float]] person boxes
        fraction : float how much of the box a person has to cover
    Returns:
        bool : a person is standing in front of that spot
    '''
    area = max((box[2] - box[0]) * (box[3] - box[1]), 1.0)
    for person in people:
        overlap = (max(0.0, min(box[2], person[2]) - max(box[0], person[0])) *
                   max(0.0, min(box[3], person[3]) - max(box[1], person[1])))
        if overlap / area >= fraction:
            return True
    return False


class ScenePipeline:

    def __init__(self, config, detector, encoder, use_camera_check=True, gru_detector=None, person_detector=None):
        '''
        Arg(s):
            config : Config
            detector : object with detect(frame_rgb) -> list[Detection]
            encoder : object with encode(frame_rgb, boxes) -> N x 512 features
            use_camera_check : bool turn off for a camera we know is fixed (it is the slowest step)
            gru_detector : GRUChangeDetector or None
            person_detector : object with detect(frame_rgb) -> person detections, or None to skip the
                blocked-or-gone check
        '''
        self.config = config
        self.detector = detector
        self.encoder = encoder
        self.gru_detector = gru_detector
        self.person_detector = person_detector
        self.memory = SceneMemory(config)
        self.rules = RuleBasedChangeDetector(config)
        self.camera = CameraMotionChecker(config) if use_camera_check else None
        self.frame_count = 0
        self.image_size = None
        # until the first check, assume the camera has not moved
        self.to_reference = np.eye(3)
        self.camera_ok = True
        self.camera_moved = False
        self.n_inliers = 0

    def process_frame(self, frame_bgr, time_s):
        '''
        Arg(s):
            frame_bgr : numpy[uint8] H x W x 3 (OpenCV's channel order)
            time_s : float seconds since the start
        Returns:
            FrameResult
        '''
        # detect first, so the camera check can ignore the objects (see camera_motion.background_mask)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        detections = self.detector.detect(frame_rgb)
        image_boxes = [d.box for d in detections]

        if self.frame_count == 0:
            self.image_size = (frame_bgr.shape[1], frame_bgr.shape[0])
            if self.camera is not None:
                self.camera.set_reference(frame_bgr, image_boxes)
        elif self.camera is not None and self.frame_count % self.config.camera_check_every == 0:
            check = self.camera.check(frame_bgr, image_boxes)
            self.camera_ok = check.ok
            self.n_inliers = check.n_inliers
            # only replace the transform with a trustworthy one; an uncertain frame keeps the last good
            # estimate rather than snapping back to "camera never moved"
            if check.ok:
                self.to_reference = check.to_reference
                self.camera_moved = check.moved
        self.frame_count += 1

        H = self.to_reference
        H_inverse = np.linalg.inv(H)

        appearances = self.encoder.encode(frame_rgb, image_boxes)
        reference_boxes = [transform_box(d.box, H) for d in detections]
        saved_objects = self.memory.update(detections, reference_boxes, appearances, time_s)

        # only when something is missing do we look for people, so frames where everything is in place
        # don't pay for a second detector pass
        missing = [s for s in saved_objects if not s.visible]
        if missing and self.person_detector is not None:
            people = [d.box for d in self.person_detector.detect(frame_rgb)]
            for saved in missing:
                saved.covered = covered_by(transform_box(saved.last_box, H_inverse), people,
                                           self.config.person_cover_fraction)

        width, height = self.image_size
        results = []
        for saved in saved_objects:
            features = build_features(saved, width, height)
            rule_state = self.rules.update(saved, time_s, self.camera_ok)
            gru_state = None
            if self.gru_detector is not None:
                gru_state = self.gru_detector.update(saved.object_id, features)
            results.append(ObjectResult(
                object_id=saved.object_id,
                class_name=saved.class_name,
                is_new=saved.is_new,
                visible=saved.visible,
                first_seen_time=saved.first_seen_time,
                last_seen_time=saved.last_seen_time,
                original_box=saved.original_box.copy(),
                original_box_image=transform_box(saved.original_box, H_inverse),
                last_box_image=transform_box(saved.last_box, H_inverse),
                current_box_image=saved.current_box_image,
                features=features,
                rule_state=rule_state,
                gru_state=gru_state))

        return FrameResult(time_s, results, self.camera_ok, self.camera_moved, self.n_inliers)


def build_pipeline(config, device='auto', use_camera_check=True, checkpoint=None):
    '''
    Creates the real detector, appearance encoder, and (optionally) GRU, used by all scripts

    Arg(s):
        config : Config
        device : str 'auto', 'cpu', 'cuda', or 'mps'
        use_camera_check : bool
        checkpoint : str or None path to a trained GRU
    Returns:
        ScenePipeline
    '''
    # imported here so the tests, which use fake detectors, don't need to load torchvision models
    from scene_memory.appearance import AppearanceEncoder
    from scene_memory.detector import ObjectDetector, pick_device
    from scene_memory.gru_model import GRUChangeDetector

    torch_device = pick_device(device)
    detector = ObjectDetector(config.detector_name, config.min_detection_score, config.tracked_classes,
                              torch_device, config.min_box_area, config.detector_checkpoint)
    encoder = AppearanceEncoder(torch_device)
    gru_detector = GRUChangeDetector(checkpoint) if checkpoint else None
    # the stock COCO detector knows people; our fine-tuned one only knows our three objects
    person_detector = None
    if config.occlusion_check:
        person_detector = ObjectDetector('fasterrcnn_mobilenet_v3_large_fpn', 0.5, ('person',), torch_device)
    return ScenePipeline(config, detector, encoder, use_camera_check, gru_detector, person_detector)
