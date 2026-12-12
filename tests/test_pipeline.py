import cv2
import numpy as np

from scene_memory.camera_motion import CameraMotionChecker
from scene_memory.config import MOVED, Config
from scene_memory.pipeline import ScenePipeline
from tests.helpers import ClassNameEncoder, ScriptedDetector, textured_image


def shifted(image, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(image, M, (image.shape[1], image.shape[0]), borderMode=cv2.BORDER_REFLECT)


def test_camera_shift_is_measured_with_sift_and_ransac():
    config = Config()
    checker = CameraMotionChecker(config)
    image = textured_image()
    checker.set_reference(image)

    still = checker.check(image)
    assert still.ok and not still.moved

    moved = checker.check(shifted(image, 12, -8))
    assert moved.ok and moved.moved
    # the transform maps current -> reference, so it undoes the shift
    assert np.allclose(moved.to_reference[:2, 2], [-12, 8], atol=1.0)


def test_camera_pan_alone_is_not_reported_as_a_move():
    # the camera pans 30 px right over the clip and the bag stays put in the world, so it slides 30 px
    # left in the image. without the camera check this would look like the bag moving
    config = Config(camera_check_every=1, move_threshold=0.2)
    image = textured_image(seed=1)
    bag = np.array([100, 100, 150, 160.])
    frames, scripted = [], []
    for k in range(30):
        dx = -30 * k / 29
        frames.append(shifted(image, dx, 0))
        scripted.append([(bag + [dx, 0, dx, 0], 'backpack', 0.9)])

    pipeline = ScenePipeline(config, ScriptedDetector(scripted), ClassNameEncoder(), use_camera_check=True)
    results = [pipeline.process_frame(frame, k * 0.1) for k, frame in enumerate(frames)]
    assert all(obj.rule_state != MOVED for r in results for obj in r.objects)

    pipeline = ScenePipeline(config, ScriptedDetector(scripted), ClassNameEncoder(), use_camera_check=False)
    results = [pipeline.process_frame(frame, k * 0.1) for k, frame in enumerate(frames)]
    assert results[-1].objects[0].rule_state == MOVED


def test_moving_textured_object_is_not_mistaken_for_camera_motion():
    # a big textured patch moves across a plain-ish background; with its box masked out, the camera check
    # must still say the camera did not move
    config = Config()
    background = (textured_image(seed=2) // 4 + 96).astype(np.uint8)   # low-contrast background
    patch = textured_image(height=120, width=120, seed=3)              # high-contrast "bag"
    reference = background.copy()
    reference[40:160, 20:140] = patch
    moved = background.copy()
    moved[60:180, 180:300] = patch

    checker = CameraMotionChecker(config)
    checker.set_reference(reference, [np.array([20, 40, 140, 160.])])
    result = checker.check(moved, [np.array([180, 60, 300, 180.])])
    assert not result.moved


def test_person_over_the_spot_counts_as_covered():
    from scene_memory.pipeline import covered_by
    spot = np.array([100, 100, 200, 200.])
    assert covered_by(spot, [np.array([150, 0, 400, 480.])], 0.25)        # covers half of it
    assert not covered_by(spot, [np.array([190, 0, 400, 480.])], 0.25)    # only a sliver
    assert not covered_by(spot, [], 0.25)
