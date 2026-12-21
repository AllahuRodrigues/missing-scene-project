import numpy as np
import torch

from scene_memory.annotations import ObjectAnnotation, label_at, match_objects_to_annotations
from scene_memory.config import MOVED, NO_LABEL, NOT_VISIBLE, UNCHANGED
from scene_memory.features import NUM_FEATURES
from scene_memory.gru_model import ChangeGRU
from scene_memory.metrics import confusion_matrix, count_alerts, detection_delay, macro_f1, per_state_scores


def annotation(event, pickup=None, change=None, box=(0, 0, 10, 10), final=None):
    return ObjectAnnotation('c', 'o', 'backpack', event, pickup, change, np.array(box, dtype=float),
                            None if final is None else np.array(final, dtype=float), None, None)


def test_precision_recall_like_practice_quiz():
    # practice quiz 08: TP 60, FP 20, FN 15 -> precision 0.75, recall 0.80 for the positive state (1)
    y_true = [1] * 60 + [0] * 20 + [1] * 15 + [0] * 105
    y_pred = [1] * 60 + [1] * 20 + [0] * 15 + [0] * 105
    scores = per_state_scores(confusion_matrix(y_true, y_pred))
    assert np.isclose(scores[1]['precision'], 0.75) and np.isclose(scores[1]['recall'], 0.80)


def test_no_label_frames_are_skipped_and_macro_f1_ignores_absent_states():
    matrix = confusion_matrix([0, 0, 1, NO_LABEL], [0, 0, 1, 2])
    assert matrix.sum() == 3
    assert macro_f1(matrix) == 1.0


def test_alerts_and_delay():
    assert count_alerts([0, 0, 1, 1, 0, 2, 2]) == 2
    times = np.arange(10) * 0.5
    assert detection_delay(times, [0] * 6 + [1] * 4, 1, 2.0) == 1.0
    assert detection_delay(times, [0] * 10, 1, 2.0) is None


def test_labels_over_time():
    moved = annotation('moved', pickup=3.0, change=3.5)
    assert label_at(moved, 2.9) == UNCHANGED
    assert label_at(moved, 3.2) == NO_LABEL           # being carried
    assert label_at(moved, 3.5) == MOVED
    assert label_at(annotation('removed', change=4.0), 5.0) == NOT_VISIBLE
    assert label_at(annotation('occluded'), 5.0) == UNCHANGED
    assert label_at(annotation('camera', change=4.0), 5.0) == UNCHANGED   # a bumped camera moves nothing
    assert label_at(None, 5.0) == UNCHANGED


def test_annotation_matching_scales_boxes():
    ann = annotation('moved', change=1.0, box=(100, 100, 200, 200))
    matched = match_objects_to_annotations([(7, 'backpack', np.array([50, 50, 100, 100.]), False)], [ann], scale=0.5)
    assert matched[7] is ann


def test_gru_step_by_step_equals_whole_sequence():
    # the demo feeds one frame at a time and evaluation the whole sequence, so both have to agree
    torch.manual_seed(0)
    model = ChangeGRU(NUM_FEATURES, 8, 3).eval()
    x = torch.randn(1, 12, NUM_FEATURES)
    with torch.no_grad():
        full, _ = model(x)
        hidden, steps = None, []
        for t in range(12):
            out, hidden = model(x[:, t:t + 1], hidden)
            steps.append(out)
    assert torch.allclose(full, torch.cat(steps, dim=1), atol=1e-6)


def test_annotation_prefers_object_with_the_annotated_name():
    # the detector found the cup and the saucer under it ("bowl"); the saucer box overlaps the annotation more
    ann = ObjectAnnotation('c', 'o', 'cup', 'moved', None, 1.0, np.array([0, 0, 100, 100.]), None, None, None)
    objects = [(0, 'cup', np.array([20, 0, 80, 70.]), False), (1, 'bowl', np.array([0, 10, 100, 100.]), False)]
    assert match_objects_to_annotations(objects, [ann], scale=1.0) == {0: ann}
