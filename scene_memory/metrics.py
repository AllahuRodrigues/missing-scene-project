'''
Evaluation measures from the proposal's Measure of success: precision, recall, and macro-F1 for the three
states, false change alerts on no-change clips, and the delay between a change and its detection.
Precision and recall are the same definitions as the classification practice quiz: TP / (TP + FP) and
TP / (TP + FN).
'''
import numpy as np

from scene_memory.config import NO_LABEL, STATE_NAMES, UNCHANGED


def confusion_matrix(y_true, y_pred, num_states=len(STATE_NAMES)):
    '''
    Arg(s):
        y_true, y_pred : sequences of int states (NO_LABEL entries in y_true are skipped)
    Returns:
        numpy[int64] : num_states x num_states, rows = truth, columns = prediction
    '''
    matrix = np.zeros((num_states, num_states), dtype=np.int64)
    for truth, prediction in zip(y_true, y_pred):
        if truth == NO_LABEL:
            continue
        matrix[int(truth), int(prediction)] += 1
    return matrix


def per_state_scores(matrix):
    '''
    Arg(s):
        matrix : numpy[int64] confusion matrix
    Returns:
        list[dict] : precision, recall, f1, support for each state
    '''
    scores = []
    for k in range(matrix.shape[0]):
        true_positive = matrix[k, k]
        predicted_k = matrix[:, k].sum()     # TP + FP
        actually_k = matrix[k, :].sum()      # TP + FN
        precision = true_positive / predicted_k if predicted_k > 0 else 0.0
        recall = true_positive / actually_k if actually_k > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        scores.append({'state': STATE_NAMES[k], 'precision': float(precision), 'recall': float(recall),
                       'f1': float(f1), 'support': int(actually_k)})
    return scores


def macro_f1(matrix):
    '''
    Mean F1 over the states that appear in the ground truth

    Arg(s):
        matrix : numpy[int64]
    Returns:
        float
    '''
    # macro (plain average over states) instead of accuracy: "unchanged" is most of the frames, so a
    # detector that never reports anything would get high accuracy but a low macro-F1
    scores = [s['f1'] for s in per_state_scores(matrix) if s['support'] > 0]
    return float(np.mean(scores)) if scores else 0.0


def count_alerts(states):
    '''
    Number of times the reported state switches into a change (moved or not visible)

    Arg(s):
        states : sequence of int, one per frame for one object
    Returns:
        int
    '''
    alerts = 0
    previous = UNCHANGED
    for state in states:
        if state != UNCHANGED and state != previous:
            alerts += 1
        previous = state
    return alerts


def detection_delay(times, predictions, true_state, change_time):
    '''
    Seconds between the annotated change and the first frame that reports it

    Arg(s):
        times : numpy[float] frame timestamps
        predictions : numpy[int] predicted states
        true_state : int state the object is in after the change
        change_time : float
    Returns:
        float or None : None if the change was never reported
    '''
    for t, prediction in zip(times, predictions):
        if t >= change_time and prediction == true_state:
            return float(t - change_time)
    return None
