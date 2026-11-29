'''
What the demo shows on screen. The whole project is about memory, so the demo makes the memory visible:

- a "ghost": when an object moves or disappears, a faded picture of how it looked stays where it used to be
- a memory panel on the right: every object the system remembers, with its picture, its state, and when it
  was last seen
- an event feed: the last few changes with their timestamps
- a summary poster at the end: the scene at the start next to the scene now, with every change marked

None of this changes any decision. It only draws what memory.py and the rules / GRU already know.
'''
import cv2
import numpy as np

from scene_memory.config import STATE_NAMES, UNCHANGED
from scene_memory.drawing import NEW_COLOR, STATE_COLORS, chosen_state, draw_frame


PANEL_WIDTH = 290
THUMB_SIZE = 50
ROW_HEIGHT = 60
EVENTS_SHOWN = 5
# half see-through: clearly a picture of the object, clearly not the real thing
GHOST_ALPHA = 0.45
PANEL_COLOR = (30, 30, 30)
TEXT_COLOR = (235, 235, 235)
DIM_COLOR = (150, 150, 150)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def crop(frame, box):
    '''
    Arg(s):
        frame : numpy[uint8] H x W x 3
        box : numpy[float] [x1, y1, x2, y2]
    Returns:
        numpy[uint8] or None : the pixels inside the box, None if the box is off the image
    '''
    height, width = frame.shape[:2]
    x1, y1 = max(int(box[0]), 0), max(int(box[1]), 0)
    x2, y2 = min(int(np.ceil(box[2])), width), min(int(np.ceil(box[3])), height)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return frame[y1:y2, x1:x2].copy()


def blend_patch(image, patch, box, alpha):
    '''
    Draws a faded copy of patch into the box (in place)

    Arg(s):
        image : numpy[uint8] H x W x 3
        patch : numpy[uint8] h x w x 3
        box : numpy[float] [x1, y1, x2, y2] where the patch goes, may hang off the image
        alpha : float how much of the patch shows, 0 to 1
    '''
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    resized = cv2.resize(patch, (x2 - x1, y2 - y1))
    height, width = image.shape[:2]
    # only the part of the box that is inside the image gets drawn
    cx1, cy1, cx2, cy2 = max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)
    if cx1 >= cx2 or cy1 >= cy2:
        return
    region = image[cy1:cy2, cx1:cx2]
    piece = resized[cy1 - y1:cy2 - y1, cx1 - x1:cx2 - x1]
    image[cy1:cy2, cx1:cx2] = cv2.addWeighted(piece, alpha, region, 1.0 - alpha, 0)


def put_text(image, text, xy, color=TEXT_COLOR, scale=0.45, thickness=1):
    cv2.putText(image, text, (int(xy[0]), int(xy[1])), FONT, scale, color, thickness, cv2.LINE_AA)


class MemoryView:

    def __init__(self, method='rules'):
        '''
        Arg(s):
            method : str 'rules' or 'gru', whose answer to show
        '''
        self.method = method
        self.thumbnails = {}       # object id -> picture of the object when it was first saved
        self.last_state = {}
        self.events = []           # (time_s, object_id, class_name, event)
        self.first_frame = None

    def update(self, frame_bgr, frame_result):
        '''
        Remembers pictures of new objects and finds this frame's events

        Arg(s):
            frame_bgr : numpy[uint8] H x W x 3
            frame_result : FrameResult
        Returns:
            list[tuple[float, ObjectResult, str]] : (time, object, event name) for every new event
        '''
        if self.first_frame is None:
            self.first_frame = frame_bgr.copy()

        new_events = []
        for obj in frame_result.objects:
            # the picture is taken the moment the object is saved, so the ghost shows how it looked
            # before anything happened to it
            if obj.object_id not in self.thumbnails and obj.visible and obj.current_box_image is not None:
                picture = crop(frame_bgr, obj.current_box_image)
                if picture is not None:
                    self.thumbnails[obj.object_id] = picture

            state = chosen_state(obj, self.method)
            if obj.object_id not in self.last_state:
                self.last_state[obj.object_id] = UNCHANGED
                if obj.is_new:
                    new_events.append((frame_result.time_s, obj, 'new_object'))
            # an event is a change of the reported state, so the feed doesn't repeat itself every frame
            if state != self.last_state[obj.object_id]:
                new_events.append((frame_result.time_s, obj, STATE_NAMES[state]))
                self.last_state[obj.object_id] = state

        self.events.extend((t, obj.object_id, obj.class_name, event) for t, obj, event in new_events)
        return new_events

    def draw_scene(self, frame_bgr, frame_result):
        '''
        The camera image with ghosts, boxes, and arrows (no panel)
        '''
        image = frame_bgr.copy()
        for obj in frame_result.objects:
            if chosen_state(obj, self.method) != UNCHANGED and obj.object_id in self.thumbnails:
                blend_patch(image, self.thumbnails[obj.object_id], obj.original_box_image, GHOST_ALPHA)
        # boxes go on top of the ghosts so the labels stay readable
        return draw_frame(image, frame_result, self.method)

    def render(self, frame_bgr, frame_result):
        '''
        Arg(s):
            frame_bgr : numpy[uint8] H x W x 3
            frame_result : FrameResult
        Returns:
            numpy[uint8] : H x (W + PANEL_WIDTH) x 3, the scene with the memory panel on the right
        '''
        scene = self.draw_scene(frame_bgr, frame_result)
        return np.hstack([scene, self._panel(scene.shape[0], frame_result)])

    def _state_label(self, obj):
        state = chosen_state(obj, self.method)
        if obj.is_new and state == UNCHANGED:
            return 'NEW', NEW_COLOR
        return STATE_NAMES[state].replace('_', ' ').upper(), STATE_COLORS[state]

    def _panel(self, height, frame_result):
        panel = np.full((height, PANEL_WIDTH, 3), PANEL_COLOR, dtype=np.uint8)
        put_text(panel, 'SCENE MEMORY', (12, 24), TEXT_COLOR, 0.6, 2)
        put_text(panel, '{} objects remembered'.format(len(frame_result.objects)), (12, 44), DIM_COLOR)

        events_height = 30 + 18 * EVENTS_SHOWN
        max_rows = max(1, (height - 56 - events_height) // ROW_HEIGHT)
        # objects with something to report go first, so they are never pushed off the panel
        ordered = sorted(frame_result.objects,
                         key=lambda o: (chosen_state(o, self.method) == UNCHANGED and not o.is_new, o.object_id))

        y = 56
        for obj in ordered[:max_rows]:
            label, color = self._state_label(obj)
            picture = self.thumbnails.get(obj.object_id)
            # a very short video (e.g. a wide phone clip shrunk to 640 px) may not fit a full row
            if picture is not None and y + THUMB_SIZE <= height:
                panel[y:y + THUMB_SIZE, 12:12 + THUMB_SIZE] = cv2.resize(picture, (THUMB_SIZE, THUMB_SIZE))
            cv2.rectangle(panel, (11, y - 1), (12 + THUMB_SIZE, y + THUMB_SIZE), color, 2)

            x = 24 + THUMB_SIZE
            put_text(panel, '#{} {}'.format(obj.object_id, obj.class_name), (x, y + 14))
            put_text(panel, label, (x, y + 32), color, 0.5, 2)
            if obj.visible:
                seen = 'in view'
            else:
                seen = 'last seen {:.1f}s ago'.format(frame_result.time_s - obj.last_seen_time)
            put_text(panel, seen, (x, y + 48), DIM_COLOR, 0.4)
            y += ROW_HEIGHT

        if len(ordered) > max_rows:
            put_text(panel, '+{} more'.format(len(ordered) - max_rows), (12, y + 4), DIM_COLOR)

        y = height - events_height + 8
        cv2.line(panel, (12, y - 8), (PANEL_WIDTH - 12, y - 8), (80, 80, 80), 1)
        put_text(panel, 'RECENT CHANGES', (12, y + 10), TEXT_COLOR, 0.5, 1)
        for time_s, object_id, class_name, event in reversed(self.events[-EVENTS_SHOWN:]):
            y += 18
            put_text(panel, '{:5.1f}s  #{} {} {}'.format(time_s, object_id, class_name, event.replace('_', ' ')),
                     (12, y + 10), DIM_COLOR, 0.4)
        if not self.events:
            put_text(panel, 'nothing yet', (12, y + 28), DIM_COLOR, 0.4)
        return panel

    def summary(self, last_frame, last_result):
        '''
        One picture of the whole clip: how the scene started, how it is now, and the list of changes

        Arg(s):
            last_frame : numpy[uint8] H x W x 3
            last_result : FrameResult
        Returns:
            numpy[uint8] : the poster
        '''
        # memory boxes are in the first frame's coordinates, so they line up with the first frame exactly
        before = self.first_frame.copy()
        for obj in last_result.objects:
            if not obj.is_new:
                x1, y1, x2, y2 = [int(round(v)) for v in obj.original_box]
                cv2.rectangle(before, (x1, y1), (x2, y2), (255, 255, 255), 2)
                put_text(before, '#{} {}'.format(obj.object_id, obj.class_name), (x1, max(14, y1 - 5)),
                         (255, 255, 255))
        after = self.draw_scene(last_frame, last_result)
        if after.shape[:2] != before.shape[:2]:
            after = cv2.resize(after, (before.shape[1], before.shape[0]))

        captions = np.full((30, before.shape[1] * 2, 3), PANEL_COLOR, dtype=np.uint8)
        put_text(captions, 'START', (10, 21), TEXT_COLOR, 0.6, 2)
        put_text(captions, 'NOW  (t = {:.1f}s)'.format(last_result.time_s), (before.shape[1] + 10, 21),
                 TEXT_COLOR, 0.6, 2)

        lines = ['{:6.1f}s   #{} {}  ->  {}'.format(t, object_id, name, event.replace('_', ' '))
                 for t, object_id, name, event in self.events] or ['no changes detected']
        listing = np.full((24 + 22 * len(lines), before.shape[1] * 2, 3), PANEL_COLOR, dtype=np.uint8)
        put_text(listing, 'WHAT CHANGED', (10, 18), TEXT_COLOR, 0.5, 1)
        for k, line in enumerate(lines):
            put_text(listing, line, (10, 40 + 22 * k), TEXT_COLOR, 0.5)

        return np.vstack([captions, np.hstack([before, after]), listing])
