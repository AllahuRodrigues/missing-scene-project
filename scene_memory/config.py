'''
Every threshold in one place, so we tune numbers here and the report can point at one file.
'''
from dataclasses import dataclass, field


# order matters, the GRU's output neuron k means STATE_NAMES[k]
UNCHANGED = 0
MOVED = 1
NOT_VISIBLE = 2
STATE_NAMES = ['unchanged', 'moved', 'not_visible']

# -1 so CrossEntropyLoss(ignore_index=-1) skips padding and unlabeled frames instead of learning from them
NO_LABEL = -1

# no people or cars, they pass through every outdoor clip and would flood it with fake changes
DEFAULT_TRACKED_CLASSES = (
    'backpack', 'handbag', 'suitcase', 'umbrella', 'bicycle', 'chair', 'laptop', 'bottle', 'cup',
    'book', 'cell phone', 'keyboard', 'mouse', 'sports ball', 'teddy bear', 'potted plant',
    'skateboard', 'tennis racket', 'vase', 'scissors', 'clock', 'remote', 'wine glass', 'bowl',
)

# carried things only: with the full list, library chairs, shelf books and lounge plants got hidden by
# passersby or flickered, and caused most of our false alerts (see README)
CARRIED_CLASSES = (
    'backpack', 'handbag', 'suitcase', 'umbrella', 'bicycle', 'laptop', 'bottle', 'cup', 'book', 'cell phone',
    'keyboard', 'mouse', 'sports ball', 'teddy bear', 'skateboard', 'tennis racket', 'vase', 'scissors',
    'remote', 'wine glass', 'bowl',
)

@dataclass
class Config:
    # ---------------- video ----------------
    # objects move at walking speed, so 10 fps still sees every change at about 3x less detector cost than 30
    process_fps: float = 10.0
    # small enough for fast detector and SIFT, big enough that a backpack across a room is still 40+ px
    resize_width: int = 640

    # ---------------- detection (lecture 14) ----------------
    # mobilenet is the fast backbone, resnet50 the accurate one (lecture 14); we report speed so we keep both
    detector_name: str = 'fasterrcnn_mobilenet_v3_large_fpn'
    # empty uses the COCO detector, which also knows laptops, bikes, umbrellas, not just our three objects
    detector_checkpoint: str = ''
    # 0.4 not 0.6: the stock detector found 57% of our labeled objects instead of 34%, and with carried classes
    # only, clips right went 13 -> 19 (rules) and 12 -> 20 (GRU). tuned on those clips, so the README reports
    # every setting we tried
    min_detection_score: float = 0.4
    # the extra junk from the lower score is mostly what CARRIED_CLASSES and min_box_area filter out
    tracked_classes: tuple = field(default_factory=lambda: CARRIED_CLASSES)
    # our smallest labeled object is about 1800 px, far shelf books are a few hundred and flicker; 0 keeps all
    min_box_area: float = 600.0

    # ---------------- object memory ----------------
    # the first 2 s define the scene as it was, so anything confirmed later is reported as new
    setup_seconds: float = 2.0
    # 3 frames in a row so one flickering false detection never becomes a saved object
    confirm_frames: int = 3
    # IoU (lecture 14) above this with the last box means the same object, it stayed or shifted a bit
    match_iou: float = 0.3
    # for moved objects whose box no longer overlaps; the same backpack scores well above 0.8, others lower
    reid_similarity: float = 0.8
    # a late object has to stay this long in a row before it counts as new, so a brief one doesn't
    new_object_seconds: float = 1.0
    # this much overlap in one frame is one object under two class names (cup / vase), not two
    duplicate_iou: float = 0.5
    # unconfirmed boxes in consecutive frames overlapping this much count toward one confirm_frames streak
    pending_iou: float = 0.5
    # follows slow outdoor lighting drift, but one bad crop (half under a hand) only moves it 10%
    appearance_momentum: float = 0.9

    # ---------------- rule-based change detector ----------------
    # half the original diagonal, relative so a far small object and a near big one need the same move
    move_threshold: float = 0.5
    # people walking past block an object for about a second, 2 s rides out those and missed detections
    missing_seconds: float = 2.0
    # a person this much over a missing object pauses its timer: people stood in front of the backpack
    # 3 to 7 s on our clips, past missing_seconds, and each gave a false "not visible" before this
    person_cover_fraction: float = 0.25
    # off skips loading the extra person detector, and the cover check with it
    occlusion_check: bool = True

    # ---------------- camera motion check (lectures 8-11) ----------------
    # SIFT + RANSAC is the slowest step and the camera doesn't jump between frames, so every 0.5 s is enough
    camera_check_every: int = 5
    # a cap on keypoints so SIFT time per frame stays bounded
    sift_features: int = 1000
    # 3 px as in my assignment 02
    ransac_threshold: float = 3.0
    # a bump mostly rotates the phone, and a rotating camera is exactly a homography (lecture 9); on our
    # wood-room bump the affine fit was 55 px off and the homography 2 px. 'affine' is the old model
    camera_model: str = 'homography'
    # lecture 11's T = log(1-p) / log(1-(1-e)^s) gives 33 for p = 0.99, 40% outliers, s = 4;
    # 200 leaves a wide margin and still takes a few ms
    ransac_iterations: int = 200
    # fewer inliers than this and the transform is a guess, so the frame is marked camera uncertain
    min_inliers: int = 15
    # under this the corner shift is RANSAC noise, skipping it keeps every saved box from wobbling
    camera_moved_pixels: float = 5.0

    # ---------------- GRU ----------------
    # small because we only have a few hundred object sequences, bigger just memorizes them (lecture 13)
    gru_hidden_size: int = 32
