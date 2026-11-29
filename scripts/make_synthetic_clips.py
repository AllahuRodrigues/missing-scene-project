'''
Makes small fake clips (a coffee cup photo pasted on a wooden table) with matching clips.csv and
objects.csv, so the whole pipeline (extract -> train -> evaluate -> demo) can be checked end to end
before the real campus clips are recorded.

These are a SMOKE TEST only. The numbers they produce say nothing about real scenes and must not be
reported as results.

    python scripts/make_synthetic_clips.py --out-dir data/synthetic
'''
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import skimage.data


WIDTH, HEIGHT, FPS, SECONDS = 640, 480, 30, 8.0
SCENARIOS = ('none', 'moved', 'removed', 'occluded', 'new')
# one location per split so the smoke test also exercises the "split by location" rule
LOCATIONS = {'synth_a': 'train', 'synth_b': 'val', 'synth_c': 'test'}


# scikit-image's coffee photo, shrunk to 280 px wide. we checked the pretrained detector on it: cropped to
# just the cup it says "toilet", the whole photo at this size it calls "cup" with 0.86 confidence
PATCH_WIDTH, PATCH_HEIGHT = 280, 187
# where the cup and saucer sit inside the photo (fractions of its width and height), for the annotation box
CUP_IN_PATCH = (70 / 600, 15 / 400, 480 / 600, 390 / 400)


def cup_image():
    photo = cv2.cvtColor(skimage.data.coffee(), cv2.COLOR_RGB2BGR)
    return cv2.resize(photo, (PATCH_WIDTH, PATCH_HEIGHT), interpolation=cv2.INTER_AREA)


def background(seed):
    # the right edge of the coffee photo is plain wooden table, stretched to fill the frame. the detector
    # needs a table-like context: on pure noise it did not call the photo a cup at all. fine random noise
    # on top gives SIFT plenty of keypoints for the camera check, and unlike a tiled texture no pattern
    # repeats, so each background keypoint has only one true match
    rng = np.random.default_rng(seed)
    wood = cv2.cvtColor(skimage.data.coffee()[:, 480:600], cv2.COLOR_RGB2BGR)
    if seed % 2:
        wood = wood[::-1]
    fine = rng.integers(0, 50, (HEIGHT // 4, WIDTH // 4, 3), dtype=np.uint8)
    image = (cv2.resize(wood, (WIDTH, HEIGHT)).astype(np.int32)
             + cv2.resize(fine, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC).astype(np.int32) - 25)
    return np.clip(image, 0, 255).astype(np.uint8)


def cup_box(x, y):
    return [x + CUP_IN_PATCH[0] * PATCH_WIDTH, y + CUP_IN_PATCH[1] * PATCH_HEIGHT,
            x + CUP_IN_PATCH[2] * PATCH_WIDTH, y + CUP_IN_PATCH[3] * PATCH_HEIGHT]


def paste(frame, patch, x, y):
    x, y = int(round(x)), int(round(y))
    h, w = patch.shape[:2]
    # clip the patch to the frame so an object sliding out of view doesn't crash the slice
    x1, y1, x2, y2 = max(x, 0), max(y, 0), min(x + w, WIDTH), min(y + h, HEIGHT)
    if x1 < x2 and y1 < y2:
        frame[y1:y2, x1:x2] = patch[y1 - y:y2 - y, x1 - x:x2 - x]


def make_clip(path, scenario, seed, pan_pixels):
    '''
    Returns:
        dict : the annotation row for the cup
    '''
    rng = np.random.default_rng(seed)
    base = background(seed)
    cup = cup_image()
    # start on the left, end on the right, so the moved cup's box never overlaps where it started
    start = np.array([rng.uniform(10, 60), rng.uniform(40, 260)])
    end = np.array([rng.uniform(330, 350), rng.uniform(40, 260)])
    pickup, change = 3.0, 3.6

    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (WIDTH, HEIGHT))
    for index in range(int(SECONDS * FPS)):
        t = index / FPS
        frame = base.copy()
        position = start
        visible = True
        if scenario == 'moved' and t >= pickup:
            alpha = min(1.0, (t - pickup) / (change - pickup))
            position = start + alpha * (end - start)
        elif scenario == 'removed' and t >= pickup:
            # slides off the left edge
            alpha = min(1.0, (t - pickup) / (change - pickup))
            position = start + alpha * np.array([-start[0] - PATCH_WIDTH - 10, 0])
        elif scenario == 'new':
            position = end
            visible = t >= change
        if visible:
            paste(frame, cup, *position)
        if scenario == 'occluded' and 3.0 <= t < 4.2:
            # a gray "person" walks across in front of the cup
            x = start[0] - 160 + (t - 3.0) / 1.2 * (PATCH_WIDTH + 200)
            cv2.rectangle(frame, (int(x), 0), (int(x) + 180, HEIGHT), (70, 70, 80), -1)

        # a slow camera pan: the whole picture slides, the cup does not move in the world
        shift = pan_pixels * t / SECONDS
        M = np.float32([[1, 0, -shift], [0, 1, 0]])
        writer.write(cv2.warpAffine(frame, M, (WIDTH, HEIGHT), borderMode=cv2.BORDER_REFLECT))
    writer.release()

    box = cup_box(*start)
    final = cup_box(*end)
    has_start = scenario != 'new'
    has_final = scenario in ('moved', 'new')
    return {
        'object_id': 'cup', 'class_name': 'cup', 'event': scenario,
        'pickup_time': pickup if scenario in ('moved', 'removed') else '',
        'change_time': change if scenario in ('moved', 'removed', 'new') else '',
        'x1': round(box[0], 1) if has_start else '', 'y1': round(box[1], 1) if has_start else '',
        'x2': round(box[2], 1) if has_start else '', 'y2': round(box[3], 1) if has_start else '',
        'final_x1': round(final[0], 1) if has_final else '', 'final_y1': round(final[1], 1) if has_final else '',
        'final_x2': round(final[2], 1) if has_final else '', 'final_y2': round(final[3], 1) if has_final else '',
        'block_start': 3.0 if scenario == 'occluded' else '', 'block_end': 4.2 if scenario == 'occluded' else ''}


def main():
    parser = argparse.ArgumentParser(description='Make synthetic smoke-test clips')
    parser.add_argument('--out-dir', default='data/synthetic')
    args = parser.parse_args()
    os.makedirs(os.path.join(args.out_dir, 'videos'), exist_ok=True)

    clip_rows, object_rows = [], []
    seed = 0
    for location, split in LOCATIONS.items():
        for scenario in SCENARIOS:
            clip_id = '{}_{}'.format(location, scenario)
            video = os.path.join('videos', clip_id + '.mp4')
            # the test location also has a camera pan, to exercise the camera-motion check
            pan = 25 if location == 'synth_c' else 0
            row = make_clip(os.path.join(args.out_dir, video), scenario, seed, pan)
            seed += 1
            clip_rows.append({'clip_id': clip_id, 'video': video, 'location': location, 'setting': 'indoor',
                              'split': split})
            object_rows.append({'clip_id': clip_id, **row})

    with open(os.path.join(args.out_dir, 'clips.csv'), 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(clip_rows[0]))
        writer.writeheader()
        writer.writerows(clip_rows)
    with open(os.path.join(args.out_dir, 'objects.csv'), 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(object_rows[0]))
        writer.writeheader()
        writer.writerows(object_rows)
    print('wrote {} clips to {}'.format(len(clip_rows), args.out_dir))

    demo_path = os.path.join(args.out_dir, 'videos', 'demo_scene.mp4')
    make_demo_clip(demo_path)
    print('wrote the demo clip with every kind of change to {}'.format(demo_path))


def make_demo_clip(path, seconds=16.0):
    '''
    One clip that shows everything the system does, for trying the demo:
        0-3 s     cup 1 sits top left
        3-4.2 s   a "person" walks in front of it (should NOT be reported)
        6-6.6 s   cup 1 is moved to the bottom right (moved)
        9 s       cup 2 shows up bottom left (new)
        12-12.6 s cup 1 slides out of view (not visible about 2 s later)
    '''
    base = background(11)
    cup = cup_image()
    # mirrored so the second cup does not look exactly like the first one
    second_cup = cup[:, ::-1].copy()
    top_left = np.array([20.0, 30.0])
    bottom_right = np.array([340.0, 270.0])
    bottom_left = np.array([20.0, 270.0])

    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (WIDTH, HEIGHT))
    for index in range(int(seconds * FPS)):
        t = index / FPS
        frame = base.copy()

        if t < 6.0:
            position = top_left
        elif t < 6.6:
            position = top_left + (t - 6.0) / 0.6 * (bottom_right - top_left)
        elif t < 12.0:
            position = bottom_right
        else:
            position = bottom_right + min(1.0, (t - 12.0) / 0.6) * np.array([WIDTH - bottom_right[0] + 10, 0])
        paste(frame, cup, *position)

        if t >= 9.0:
            paste(frame, second_cup, *bottom_left)
        if 3.0 <= t < 4.2:
            x = (t - 3.0) / 1.2 * (PATCH_WIDTH + 200) - 160
            cv2.rectangle(frame, (int(x), 0), (int(x) + 180, HEIGHT), (70, 70, 80), -1)
        writer.write(frame)
    writer.release()


if __name__ == '__main__':
    main()
