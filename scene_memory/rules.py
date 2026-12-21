'''
Rule-based change detector, the fixed-threshold baseline the GRU has to beat.
'''
from scene_memory.boxes import center_shift_ratio
from scene_memory.config import MOVED, NOT_VISIBLE, UNCHANGED


class RuleBasedChangeDetector:

    def __init__(self, config):
        self.config = config
        self.previous_state = {}
        # counted in a row so one jittery box can't set off a move
        self.far_count = {}
        # only counts time with no person in the spot, a person in front means hidden, not gone
        self.uncovered_missing = {}
        self.last_time = {}

    def update(self, saved, time_s, camera_ok=True):
        '''
        Updates one object's state for this frame

        Arg(s):
            saved : SavedObject (with this frame's observation filled in)
            time_s : float
            camera_ok : bool False when the camera alignment could not be trusted this frame
        Returns:
            int : UNCHANGED, MOVED, or NOT_VISIBLE
        '''
        object_id = saved.object_id
        previous = self.previous_state.get(object_id, UNCHANGED)
        step = time_s - self.last_time.get(object_id, time_s)
        self.last_time[object_id] = time_s

        if not camera_ok:
            # can't compare positions without knowing where the camera is, so no new claim (proposal)
            state = previous

        elif not saved.visible:
            # short gaps are usually a missed detection or a person walking past, so wait missing_seconds
            if not saved.covered:
                self.uncovered_missing[object_id] = self.uncovered_missing.get(object_id, 0.0) + step
            missing_for = self.uncovered_missing.get(object_id, 0.0)
            state = NOT_VISIBLE if missing_for >= self.config.missing_seconds else previous

        else:
            self.uncovered_missing[object_id] = 0.0
            shift = center_shift_ratio(saved.original_box, saved.last_box)
            if shift > self.config.move_threshold:
                self.far_count[object_id] = self.far_count.get(object_id, 0) + 1
            else:
                self.far_count[object_id] = 0

            if self.far_count[object_id] >= self.config.confirm_frames:
                # far for several frames in a row, so it's not one frame of box jitter
                state = MOVED
            elif shift <= self.config.move_threshold:
                state = UNCHANGED
            else:
                # far but not for long enough yet, so hold the previous answer
                state = previous

        self.previous_state[object_id] = state
        return state
