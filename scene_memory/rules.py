'''
The rule-based change detector: the baseline the GRU has to beat. It uses fixed thresholds, the
same way Canny's double threshold or Harris' corner threshold are fixed rules on a measured response.
'''
from scene_memory.boxes import center_shift_ratio
from scene_memory.config import MOVED, NOT_VISIBLE, UNCHANGED


class RuleBasedChangeDetector:

    def __init__(self, config):
        self.config = config
        self.previous_state = {}
        # how many processed frames in a row each object has been far from its original position
        self.far_count = {}

    def update(self, saved, time_s, camera_ok=True):
        '''
        Arg(s):
            saved : SavedObject (with this frame's observation filled in)
            time_s : float
            camera_ok : bool False when the camera alignment could not be trusted this frame
        Returns:
            int : UNCHANGED, MOVED, or NOT_VISIBLE
        '''
        object_id = saved.object_id
        previous = self.previous_state.get(object_id, UNCHANGED)

        if not camera_ok:
            # positions can't be compared if we don't know where the camera is, so we make no new claim
            # (proposal: treat difficult camera movement as uncertain, not as a change)
            state = previous

        elif not saved.visible:
            # a short gap is usually a person walking in front or the detector missing a frame, so we
            # wait missing_seconds before saying the object is gone, and keep the last answer until then
            missing_for = time_s - saved.last_seen_time
            state = NOT_VISIBLE if missing_for >= self.config.missing_seconds else previous

        else:
            shift = center_shift_ratio(saved.original_box, saved.last_box)
            if shift > self.config.move_threshold:
                self.far_count[object_id] = self.far_count.get(object_id, 0) + 1
            else:
                self.far_count[object_id] = 0

            if self.far_count[object_id] >= self.config.confirm_frames:
                # far away for several frames in a row, not a one-frame box jitter
                state = MOVED
            elif shift <= self.config.move_threshold:
                state = UNCHANGED
            else:
                # far, but not for long enough yet: hold the previous answer
                state = previous

        self.previous_state[object_id] = state
        return state
