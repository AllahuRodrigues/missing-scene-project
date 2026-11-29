'''
Labeling helper for our clips. It opens a video, walks you through each object one step at a time, and
writes data/clips.csv and data/objects.csv in the exact format annotations.py reads (data/README.md).

    python scripts/label_clips.py --video data/videos/library_bag_moved_1.mp4 --location library --setting indoor --split train

--setting and --split are only needed the first time you label a location. They get saved in
data/locations.csv, so every clip from that location lands in the same split automatically (the proposal
splits train / val / test by location, and mixing one location across splits would leak the test scenes).

Controls in the video window:
    a / d      back / forward one frame
    j / l      back / forward one second
    space      play / pause
    b          draw a box on the current frame (drag, then Enter or space to accept, c to cancel)
    t          mark the current time
    q          quit this clip without saving
The object's name, what it is, and what happens to it are typed in the terminal.

Labeling the same clip again replaces its old rows, so mistakes are fixed by just re-running.
'''
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from scene_memory.annotations import EVENTS, load_clips, load_object_annotations
from scene_memory.drawing import text_on_dark


CLIP_COLUMNS = ['clip_id', 'video', 'location', 'setting', 'split']
OBJECT_COLUMNS = ['clip_id', 'object_id', 'class_name', 'event', 'pickup_time', 'change_time',
                  'x1', 'y1', 'x2', 'y2', 'final_x1', 'final_y1', 'final_x2', 'final_y2',
                  'block_start', 'block_end']
LOCATION_COLUMNS = ['location', 'setting', 'split']

# each event only needs some of the columns; these are the steps, in the order you'll do them.
# ('box', column prefix, instruction) or ('time', column, instruction)
EVENT_STEPS = {
    'none': [
        ('box', '', 'near the START, press b and drag around the object')],
    'occluded': [
        ('box', '', 'near the START, press b and drag around the object'),
        ('time', 'block_start', 'go to when something STARTS covering it, press t'),
        ('time', 'block_end', 'go to when it is fully visible AGAIN, press t')],
    'moved': [
        ('box', '', 'near the START, press b and drag around the object'),
        ('time', 'pickup_time', 'go to when someone PICKS IT UP, press t'),
        ('time', 'change_time', 'go to when it is SET DOWN at the new spot, press t'),
        ('box', 'final_', 'at its NEW spot, press b and drag around it')],
    'removed': [
        ('box', '', 'near the START, press b and drag around the object'),
        ('time', 'pickup_time', 'go to when someone PICKS IT UP, press t'),
        ('time', 'change_time', 'go to when it is completely OUT OF VIEW, press t')],
    'new': [
        ('time', 'change_time', 'go to when it FIRST APPEARS, press t'),
        ('box', 'final_', 'once it is in place, press b and drag around it')],
}

WINDOW = 'label clip'
# big enough to draw accurate boxes, small enough to fit on a laptop screen
MAX_DISPLAY_WIDTH = 1280


class QuitClip(Exception):
    pass


class VideoFrames:
    '''Random access to frames, reading forward when possible since seeking in an mp4 is slow.'''

    def __init__(self, path):
        self.capture = cv2.VideoCapture(path)
        if not self.capture.isOpened():
            raise FileNotFoundError('could not open video: {}'.format(path))
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 30.0
        self.count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.position = 0
        self.cache = {}

    def get(self, index):
        index = max(0, min(index, self.count - 1))
        if index in self.cache:
            return self.cache[index]
        if index != self.position:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.capture.read()
        if not ok:
            # some phone videos report one or two more frames than they really have
            self.count = index
            return self.get(index - 1)
        self.position = index + 1
        # keep a small cache so stepping back a frame or two doesn't seek
        if len(self.cache) > 90:
            self.cache.pop(next(iter(self.cache)))
        self.cache[index] = frame
        return frame


def cv2_key():
    key = cv2.waitKey(30)
    return None if key == -1 else chr(key & 0xFF)


def cv2_box(image):
    x, y, w, h = cv2.selectROI(WINDOW, image, showCrosshair=True, fromCenter=False)
    return None if w == 0 or h == 0 else (x, y, w, h)


class Labeler:
    '''
    The step-by-step labeling. Keys, boxes, and typed answers come from functions passed in, so the
    tests can drive the whole thing without a screen.
    '''

    def __init__(self, video_path, read_key=cv2_key, select_box=cv2_box, ask=input, show=True):
        self.frames = VideoFrames(video_path)
        self.read_key = read_key
        self.select_box = select_box
        self.ask = ask
        self.show = show
        self.index = 0
        self.playing = False
        self.scale = 1.0
        self.done_boxes = []        # boxes already labeled in this clip, drawn so you can see them

    def time(self):
        return self.index / self.frames.fps

    def display(self, instruction):
        frame = self.frames.get(self.index)
        self.scale = min(1.0, MAX_DISPLAY_WIDTH / frame.shape[1])
        image = cv2.resize(frame, None, fx=self.scale, fy=self.scale) if self.scale < 1.0 else frame.copy()
        for name, box in self.done_boxes:
            x1, y1, x2, y2 = [int(v * self.scale) for v in box]
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 0), 2)
            text_on_dark(image, name, x1, max(15, y1 - 5), (0, 220, 0), 0.5)
        status = 't = {:.2f}s   frame {}/{}   {}'.format(self.time(), self.index, self.frames.count - 1,
                                                        'playing' if self.playing else '')
        for row, text in enumerate([status, instruction,
                                    'a/d frame   j/l second   space play   b box   t time   q quit']):
            text_on_dark(image, text, 8, 22 + 24 * row, (255, 255, 255), 0.55)
        if self.show:
            cv2.imshow(WINDOW, image)
        return image

    def run_step(self, kind, instruction):
        '''
        Lets you move around the video until you mark what the step asks for

        Arg(s):
            kind : str 'box' or 'time'
            instruction : str shown on the video
        Returns:
            list[float] : [x1, y1, x2, y2] in original video pixels, or float : seconds
        '''
        one_second = int(round(self.frames.fps))
        while True:
            image = self.display(instruction)
            key = self.read_key()
            if self.playing and key is None:
                self.index = min(self.index + 1, self.frames.count - 1)
                continue
            if key == 'q':
                raise QuitClip()
            if key == ' ':
                self.playing = not self.playing
            elif key == 'a':
                self.index = max(0, self.index - 1)
            elif key == 'd':
                self.index = min(self.frames.count - 1, self.index + 1)
            elif key == 'j':
                self.index = max(0, self.index - one_second)
            elif key == 'l':
                self.index = min(self.frames.count - 1, self.index + one_second)
            elif key == 't' and kind == 'time':
                self.playing = False
                return round(self.time(), 2)
            elif key == 'b' and kind == 'box':
                self.playing = False
                box = self.select_box(image)
                if box is not None:
                    x, y, w, h = box
                    # the window shows a shrunk frame, the CSV needs original video pixels
                    return [round(v / self.scale, 1) for v in (x, y, x + w, y + h)]

    def ask_event(self):
        while True:
            event = self.ask('what happens to it? {}: '.format(' / '.join(EVENTS))).strip().lower()
            if event in EVENTS:
                return event
            print('  please type one of: {}'.format(', '.join(EVENTS)))

    def label_objects(self, clip_id):
        '''
        Returns:
            list[dict] : one objects.csv row per object
        '''
        rows = []
        print('\nlabel every object that changes in this clip. for a clip where nothing happens, just press Enter.')
        while True:
            object_id = self.ask('\nobject name (e.g. bag1), or Enter if done: ').strip()
            if not object_id:
                return rows
            class_name = self.ask('what is it (backpack, bottle, laptop, ...): ').strip().lower()
            event = self.ask_event()

            row = {column: '' for column in OBJECT_COLUMNS}
            row.update({'clip_id': clip_id, 'object_id': object_id, 'class_name': class_name, 'event': event})
            for kind, column, instruction in EVENT_STEPS[event]:
                print('  -> ' + instruction)
                if kind == 'box':
                    # every object's start box is drawn near the start, so jump back there for it
                    if column == '':
                        self.index = 0
                    box = self.run_step('box', '{}: {}'.format(object_id, instruction))
                    for name, value in zip(('x1', 'y1', 'x2', 'y2'), box):
                        row[column + name] = value
                    self.done_boxes.append((object_id if column == '' else object_id + ' new spot', box))
                else:
                    row[column] = self.run_step('time', '{}: {}'.format(object_id, instruction))

            problems = check_row(row)
            if problems:
                print('  that object looks off: ' + '; '.join(problems) + '. it was NOT saved, please label it again.')
                continue
            rows.append(row)
            print('  saved {} ({}, {})'.format(object_id, class_name, event))


def check_row(row):
    '''
    Catches the easy mistakes (times in the wrong order) before they turn into wrong ground truth

    Arg(s):
        row : dict an objects.csv row
    Returns:
        list[str] : problems, empty if the row is fine
    '''
    problems = []
    if row['pickup_time'] != '' and row['change_time'] != '' and row['pickup_time'] > row['change_time']:
        problems.append('pick-up time is after the change time')
    if row['block_start'] != '' and row['block_end'] != '' and row['block_start'] >= row['block_end']:
        problems.append('the covering ends before it starts')
    return problems


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline='') as handle:
        return list(csv.DictReader(handle))


def write_rows(path, columns, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def replace_clip_rows(path, columns, clip_id, new_rows):
    '''
    Writes new_rows for clip_id, dropping whatever that clip had before (so re-labeling fixes mistakes)
    '''
    kept = [row for row in read_rows(path) if row['clip_id'] != clip_id]
    write_rows(path, columns, kept + new_rows)


def location_info(path, location, setting, split):
    '''
    Looks up (or the first time, records) a location's setting and split

    Returns:
        tuple[str, str] : setting, split
    '''
    rows = read_rows(path)
    for row in rows:
        if row['location'] == location:
            if (setting and setting != row['setting']) or (split and split != row['split']):
                raise SystemExit('{} is already saved as {} / {} in {}. every clip from one location has to '
                                 'stay in the same split.'.format(location, row['setting'], row['split'], path))
            return row['setting'], row['split']
    if setting not in ('indoor', 'outdoor') or split not in ('train', 'val', 'test'):
        raise SystemExit('{} is a new location, so give --setting indoor|outdoor and --split train|val|test '
                         '(only needed this first time)'.format(location))
    write_rows(path, LOCATION_COLUMNS, rows + [{'location': location, 'setting': setting, 'split': split}])
    return setting, split


def save_clip(video, location, setting, split, object_rows, data_dir):
    clip_id = os.path.splitext(os.path.basename(video))[0]
    clips_path = os.path.join(data_dir, 'clips.csv')
    objects_path = os.path.join(data_dir, 'objects.csv')
    # video paths are stored relative to clips.csv, so the data folder can move to another computer
    relative_video = os.path.relpath(os.path.abspath(video), os.path.dirname(os.path.abspath(clips_path)))
    replace_clip_rows(clips_path, CLIP_COLUMNS, clip_id, [{
        'clip_id': clip_id, 'video': relative_video, 'location': location, 'setting': setting, 'split': split}])
    replace_clip_rows(objects_path, OBJECT_COLUMNS, clip_id, object_rows)

    # read both files back with the same code the pipeline uses, so a format problem shows up now and
    # not halfway through extract_sequences.py
    load_clips(clips_path)
    load_object_annotations(objects_path)
    return clip_id


def main():
    parser = argparse.ArgumentParser(description='Label one clip')
    parser.add_argument('--video', required=True)
    parser.add_argument('--location', required=True, help='e.g. library, sterling_courtyard')
    parser.add_argument('--setting', choices=['indoor', 'outdoor'], help='only needed for a new location')
    parser.add_argument('--split', choices=['train', 'val', 'test'], help='only needed for a new location')
    parser.add_argument('--data-dir', default='data')
    args = parser.parse_args()

    setting, split = location_info(os.path.join(args.data_dir, 'locations.csv'), args.location,
                                   args.setting, args.split)
    clip_id = os.path.splitext(os.path.basename(args.video))[0]
    print('labeling {} ({}, {}, {} split)'.format(clip_id, args.location, setting, split))

    labeler = Labeler(args.video)
    try:
        rows = labeler.label_objects(clip_id)
    except QuitClip:
        cv2.destroyAllWindows()
        print('quit, nothing saved for {}'.format(clip_id))
        return
    cv2.destroyAllWindows()

    save_clip(args.video, args.location, setting, split, rows, args.data_dir)
    print('\nsaved {} with {} labeled object(s) to {}/clips.csv and {}/objects.csv'.format(
        clip_id, len(rows), args.data_dir, args.data_dir))
    for row in rows:
        times = ', '.join('{} {}s'.format(k, row[k]) for k in ('pickup_time', 'change_time', 'block_start', 'block_end')
                          if row[k] != '')
        print('  {} ({}): {}{}'.format(row['object_id'], row['class_name'], row['event'],
                                       '  [' + times + ']' if times else ''))


if __name__ == '__main__':
    main()
