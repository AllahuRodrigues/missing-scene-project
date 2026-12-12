'''
Runs the system on a video (or a webcam) and saves:
    annotated.mp4   the video with ghosts where things used to be, boxes colored by state, and the memory panel
    summary.png     start vs now side by side, plus the list of every change (made for the slides)
    states.csv      every object's state in every processed frame
    events.csv      only the moments something changed

Examples:
    python scripts/run_demo.py --video data/videos/classroom_moved.mp4
    python scripts/run_demo.py --video 0 --show                         (webcam, live window)
    python scripts/run_demo.py --before before.mp4 --after after.mp4    (two separate recordings)
    python scripts/run_demo.py --video clip.mp4 --method gru --checkpoint outputs/gru/best.pt
'''
import argparse
import csv
import os
import sys
import time

# lets "python scripts/run_demo.py" find the scene_memory package one folder up
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from scene_memory.config import Config, STATE_NAMES
from scene_memory.drawing import chosen_state
from scene_memory.memory_view import MemoryView
from scene_memory.pipeline import build_pipeline
from scene_memory.video_io import iterate_frames, video_duration


def parse_args():
    parser = argparse.ArgumentParser(description='Remember a scene and report changes')
    parser.add_argument('--video', help='video path, or webcam index like 0')
    parser.add_argument('--before', help='video of the scene before (use with --after)')
    parser.add_argument('--after', help='video of the scene after (use with --before)')
    parser.add_argument('--method', choices=['rules', 'gru'], default='rules')
    parser.add_argument('--checkpoint', help='trained GRU (needed for --method gru)')
    parser.add_argument('--out-dir', default='outputs/demo')
    parser.add_argument('--detector', default=Config.detector_name,
                        choices=['fasterrcnn_mobilenet_v3_large_fpn', 'fasterrcnn_resnet50_fpn_v2'])
    parser.add_argument('--detector-checkpoint', default='',
                        help='detector fine-tuned on our objects, e.g. models/detector_all_locations.pt')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--process-fps', type=float, default=Config.process_fps)
    parser.add_argument('--no-camera-check', action='store_true',
                        help='skip SIFT + RANSAC when the camera is known to be fixed (faster)')
    parser.add_argument('--show', action='store_true', help='show a live window (press q to stop)')
    args = parser.parse_args()

    if not args.video and not (args.before and args.after):
        parser.error('give --video, or both --before and --after')
    if args.method == 'gru' and not args.checkpoint:
        parser.error('--method gru needs --checkpoint')
    return args


def frame_source(args, config):
    if args.video:
        return iterate_frames(args.video, config.process_fps, config.resize_width)

    # before/after mode: play the "after" video right after the "before" one, so the memory built from the
    # before video is what the after video is compared against
    def chained():
        yield from iterate_frames(args.before, config.process_fps, config.resize_width)
        yield from iterate_frames(args.after, config.process_fps, config.resize_width,
                                  time_offset=video_duration(args.before))
    return chained()


def main():
    args = parse_args()
    config = Config(detector_name=args.detector, process_fps=args.process_fps,
                    detector_checkpoint=args.detector_checkpoint)
    if args.before:
        # everything in the before video is "the scene as it was"
        config.setup_seconds = video_duration(args.before)

    pipeline = build_pipeline(config, args.device, not args.no_camera_check,
                              args.checkpoint if args.method == 'gru' else None)
    os.makedirs(args.out_dir, exist_ok=True)

    writer = None
    states_file = open(os.path.join(args.out_dir, 'states.csv'), 'w', newline='')
    events_file = open(os.path.join(args.out_dir, 'events.csv'), 'w', newline='')
    states_csv = csv.writer(states_file)
    events_csv = csv.writer(events_file)
    states_csv.writerow(['time_s', 'object_id', 'class_name', 'is_new', 'visible', 'rule_state', 'gru_state',
                         'x1', 'y1', 'x2', 'y2'])
    events_csv.writerow(['time_s', 'object_id', 'class_name', 'event', 'original_box', 'current_box'])

    view = MemoryView(args.method)
    final_frame, final_results = None, None
    n_frames = 0
    start = time.time()
    for frame, time_s, _ in frame_source(args, config):
        result = pipeline.process_frame(frame, time_s)
        final_frame, final_results = frame, result
        n_frames += 1

        for obj in result.objects:
            box = obj.current_box_image if obj.current_box_image is not None else obj.last_box_image
            states_csv.writerow(['{:.2f}'.format(time_s), obj.object_id, obj.class_name, int(obj.is_new),
                                 int(obj.visible), STATE_NAMES[obj.rule_state],
                                 STATE_NAMES[obj.gru_state] if obj.gru_state is not None else '',
                                 *['{:.1f}'.format(v) for v in box]])

        for event_time, obj, event in view.update(frame, result):
            box = obj.current_box_image if obj.current_box_image is not None else obj.last_box_image
            original = '' if event == 'new_object' else [round(v) for v in obj.original_box_image]
            events_csv.writerow(['{:.2f}'.format(event_time), obj.object_id, obj.class_name, event, original,
                                 [round(v) for v in box]])
            print('{:7.2f}s  #{} {} -> {}'.format(event_time, obj.object_id, obj.class_name, event.replace('_', ' ')))

        drawn = view.render(frame, result)
        if writer is None:
            height, width = drawn.shape[:2]
            writer = cv2.VideoWriter(os.path.join(args.out_dir, 'annotated.mp4'),
                                     cv2.VideoWriter_fourcc(*'mp4v'), config.process_fps, (width, height))
        writer.write(drawn)
        if args.show:
            cv2.imshow('scene memory', drawn)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    elapsed = time.time() - start
    if writer is not None:
        writer.release()
    states_file.close()
    events_file.close()
    if args.show:
        cv2.destroyAllWindows()

    print('\nprocessed {} frames in {:.1f}s ({:.1f} frames/s)'.format(
        n_frames, elapsed, n_frames / max(elapsed, 1e-9)))
    if final_results is not None:
        # the one picture for the slides / report: start vs now, with every change listed
        cv2.imwrite(os.path.join(args.out_dir, 'summary.png'), view.summary(final_frame, final_results))
        print('final state of every remembered object:')
        for obj in final_results.objects:
            print('  #{} {}{}: {}'.format(obj.object_id, obj.class_name, ' (new)' if obj.is_new else '',
                                          STATE_NAMES[chosen_state(obj, args.method)]))
    print('outputs written to {}'.format(args.out_dir))


if __name__ == '__main__':
    main()
