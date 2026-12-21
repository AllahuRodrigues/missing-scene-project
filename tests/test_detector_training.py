import numpy as np

from scene_memory.annotations import ObjectAnnotation
from scripts.make_detector_labels import changing_object_box


def annotation(event, pickup=None, change=None, final=None):
    return ObjectAnnotation('clip', 'obj', 'bottle', event, pickup, change, np.array([10, 10, 50, 90.]),
                            final, None, None)


def test_camera_bump_stops_labels_from_the_bump_on():
    bumped = annotation('camera', change=5.0)
    box, usable = changing_object_box(bumped, 2.0)
    assert usable and np.allclose(box, [10, 10, 50, 90])
    assert not changing_object_box(bumped, 5.0)[1]
    assert not changing_object_box(bumped, 12.0)[1]


def test_carried_object_has_no_box_until_set_down():
    moved = annotation('moved', pickup=4.0, change=6.0, final=np.array([100, 10, 140, 90.]))
    assert np.allclose(changing_object_box(moved, 1.0)[0], [10, 10, 50, 90])
    assert not changing_object_box(moved, 5.0)[1]
    assert np.allclose(changing_object_box(moved, 8.0)[0], [100, 10, 140, 90])


def test_zoom_out_keeps_each_box_on_its_object():
    import torch
    from scripts.finetune_detector import zoom_out
    image = torch.zeros(3, 360, 640)
    image[:, 100:200, 300:400] = 1.0                   # a white square where the box says it is
    box = torch.tensor([[300.0, 100.0, 400.0, 200.0]])
    rng = np.random.default_rng(0)
    for _ in range(10):
        shrunk, new_box = zoom_out(image, box, rng, 0.4)
        x1, y1, x2, y2 = new_box[0].round().int().tolist()
        assert shrunk[:, y1 + 2:y2 - 2, x1 + 2:x2 - 2].min() > 0.9
