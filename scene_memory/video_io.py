'''
Reading videos (or a webcam for the classroom demo) at the processing frame rate.
'''
import cv2


def open_capture(source):
    '''
    Arg(s):
        source : str video path, or a digit like '0' for a webcam
    Returns:
        cv2.VideoCapture
    '''
    capture = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))
    if not capture.isOpened():
        raise FileNotFoundError('could not open video source: {}'.format(source))
    return capture


def iterate_frames(source, process_fps, resize_width, time_offset=0.0):
    '''
    Yields every k-th frame so we process about process_fps frames per second of video

    Arg(s):
        source : str
        process_fps : float
        resize_width : int frames wider than this are shrunk to it
        time_offset : float added to every timestamp (used to play an "after" video after a "before" one)
    Yields:
        numpy[uint8] : H x W x 3 BGR frame
        float : timestamp in seconds
        float : scale from original pixels to processed pixels
    '''
    capture = open_capture(source)
    fps = capture.get(cv2.CAP_PROP_FPS)
    # webcams and some phone videos report 0 or nonsense fps; 30 is what phones record at by default
    if not fps or fps <= 0 or fps > 240:
        fps = 30.0
    step = max(1, int(round(fps / process_fps)))

    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % step == 0:
            # only shrink, never enlarge: enlarging adds pixels but no detail
            scale = min(1.0, resize_width / frame.shape[1])
            if scale < 1.0:
                new_size = (int(round(frame.shape[1] * scale)), int(round(frame.shape[0] * scale)))
                # INTER_AREA averages the pixels being merged, which avoids aliasing when shrinking
                frame = cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)
            # timestamps come from the frame index so they match the annotation times in the video
            yield frame, time_offset + index / fps, scale
        index += 1
    capture.release()


def video_duration(source):
    '''
    Arg(s):
        source : str video path
    Returns:
        float : length in seconds
    '''
    capture = open_capture(source)
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    capture.release()
    return frames / fps
