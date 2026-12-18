'''
Times each step of the pipeline on one real clip, for report Table 7. Prints a markdown table.
The first few runs of every model are dropped, since a GPU warms up on them.

    python scripts/benchmark_speed.py --detector-checkpoint models/detector_all_locations.pt
'''
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import torch

from scene_memory.appearance import AppearanceEncoder
from scene_memory.camera_motion import CameraMotionChecker
from scene_memory.config import CARRIED_CLASSES, Config
from scene_memory.detector import ObjectDetector, pick_device
from scene_memory.video_io import iterate_frames


WARMUP = 3


def parse_args():
    parser = argparse.ArgumentParser(description='Time each pipeline step')
    parser.add_argument('--video', default='sample_clips/library_backpack_removed_1.MOV')
    parser.add_argument('--detector-checkpoint', default='models/detector_all_locations.pt')
    parser.add_argument('--frames', type=int, default=30, help='frames timed per step, after the warm-up')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--skip-cpu', action='store_true', help='skip the slow CPU-only detector timings')
    return parser.parse_args()


def sync(device):
    # GPU calls return before the work is done, so wait for it or the times come out too small
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elif device.type == 'mps':
        torch.mps.synchronize()


def time_each(frames, step, device):
    '''
    Median milliseconds of step(frame) over the frames, after WARMUP untimed calls

    Arg(s):
        frames : list[numpy] RGB frames
        step : function(frame) -> anything
        device : torch.device
    Returns:
        float : median time in ms
    '''
    for frame in frames[:WARMUP]:
        step(frame)
    sync(device)
    times = []
    for frame in frames:
        start = time.perf_counter()
        step(frame)
        sync(device)
        times.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(times))


def main():
    args = parse_args()
    if not os.path.exists(args.video):
        sys.exit('no video at {}'.format(args.video))
    config = Config()
    device = pick_device(args.device)

    # decoding is timed on full 1080p frames, every one of the 30 per second gets decoded
    capture = cv2.VideoCapture(args.video)
    decode = []
    for _ in range(args.frames):
        start = time.perf_counter()
        ok, _ = capture.read()
        decode.append((time.perf_counter() - start) * 1000.0)
        if not ok:
            break
    capture.release()

    frames_bgr = [f for f, _, _ in iterate_frames(args.video, config.process_fps, config.resize_width)][:args.frames]
    frames = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr]

    rows = [('decode one 1080p frame', float(np.median(decode)), 'ms')]
    detectors = [('stock detector (MobileNetV3), {}'.format(device.type),
                  ObjectDetector('fasterrcnn_mobilenet_v3_large_fpn', 0.4, CARRIED_CLASSES, device, 600.0)),
                 ('fine-tuned detector, {}'.format(device.type),
                  ObjectDetector('fasterrcnn_mobilenet_v3_large_fpn', 0.4, CARRIED_CLASSES, device, 600.0,
                                 checkpoint=args.detector_checkpoint)),
                 ('big detector (ResNet50), {}'.format(device.type),
                  ObjectDetector('fasterrcnn_resnet50_fpn_v2', 0.4, CARRIED_CLASSES, device, 600.0)),
                 ('person check detector, {}'.format(device.type),
                  ObjectDetector('fasterrcnn_mobilenet_v3_large_fpn', 0.5, ('person',), device))]
    if not args.skip_cpu and device.type != 'cpu':
        cpu = torch.device('cpu')
        detectors.append(('stock detector, CPU only',
                          ObjectDetector('fasterrcnn_mobilenet_v3_large_fpn', 0.4, CARRIED_CLASSES, cpu, 600.0)))
    for name, detector in detectors:
        rows.append((name, time_each(frames, detector.detect, detector.device), 'ms'))
        print('timed {}'.format(name))

    # two boxes, like a scene with two objects, in the middle of the frame
    encoder = AppearanceEncoder(device)
    height, width = frames[0].shape[:2]
    boxes = [np.array([0.2 * width, 0.4 * height, 0.35 * width, 0.7 * height]),
             np.array([0.6 * width, 0.4 * height, 0.75 * width, 0.7 * height])]
    rows.append(('ResNet18 features for two objects, {}'.format(device.type),
                 time_each(frames, lambda f: encoder.encode(f, boxes), device), 'ms'))

    camera = CameraMotionChecker(config)
    camera.set_reference(frames_bgr[0])
    rows.append(('camera check (SIFT, matching, RANSAC)',
                 time_each(frames_bgr, camera.check, torch.device('cpu')), 'ms'))

    print('\n| step (median over {} frames, {} input at {} px wide) | time |'.format(
        args.frames, os.path.basename(args.video), config.resize_width))
    print('|---|---|')
    for name, value, unit in rows:
        print('| {} | {:.1f} {} |'.format(name, value, unit))


if __name__ == '__main__':
    main()
