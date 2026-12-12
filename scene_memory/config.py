'''
Every threshold the system uses lives here, so the report's Implementation Details section can point
at one file and so we tune numbers in one place instead of hunting through the code.
'''
from dataclasses import dataclass, field


# the three answers the change detectors give for each saved object (proposal: unchanged, moved, not
# currently visible). the order matters because the GRU's output neuron k means STATE_NAMES[k]
UNCHANGED = 0
MOVED = 1
NOT_VISIBLE = 2
STATE_NAMES = ['unchanged', 'moved', 'not_visible']

# label used for frames we have no ground truth for. CrossEntropyLoss(ignore_index=-1) skips these,
# so padding and unlabeled objects never push the GRU in any direction
NO_LABEL = -1

# COCO classes worth remembering. people and cars walk or drive through every outdoor clip, so if we
# tracked them every clip would be full of "moved" and "new object" reports that are not scene changes
DEFAULT_TRACKED_CLASSES = (
    'backpack', 'handbag', 'suitcase', 'umbrella', 'bicycle', 'chair', 'laptop', 'bottle', 'cup',
    'book', 'cell phone', 'keyboard', 'mouse', 'sports ball', 'teddy bear', 'potted plant',
    'skateboard', 'tennis racket', 'vase', 'scissors', 'clock', 'remote', 'wine glass', 'bowl',
)

# only things people carry around. on our recorded clips the full list above made the library's chairs, the
# books on its shelves, and the lounge's plants into "objects": people walking past hid them for more than 2 s
# and the detector flickered on the tiny shelf books, which caused most of the false alerts (see README)
CARRIED_CLASSES = (
    'backpack', 'handbag', 'suitcase', 'umbrella', 'bicycle', 'laptop', 'bottle', 'cup', 'book', 'cell phone',
    'keyboard', 'mouse', 'sports ball', 'teddy bear', 'skateboard', 'tennis racket', 'vase', 'scissors',
    'remote', 'wine glass', 'bowl',
)

@dataclass
class Config:
    # ---------------- video ----------------
    # objects in our clips move at walking speed, so 10 frames a second is enough to see every change
    # and it keeps the detector cost per clip about 3x lower than running on all 30 fps
    process_fps: float = 10.0
    # detector and SIFT both get slower with image size; 640 wide keeps a backpack across a room at
    # 40+ pixels, which the detector still finds
    resize_width: int = 640

    # ---------------- detection (lecture 14) ----------------
    # faster r-cnn is the two-stage detector from lecture 14. mobilenet backbone is the fast one,
    # resnet50 is the accurate one; we report speed, so we keep both options
    detector_name: str = 'fasterrcnn_mobilenet_v3_large_fpn'
    # a detector fine-tuned on our own backpack / bottle / book (scripts/finetune_detector.py). empty uses
    # the COCO detector above, which also knows laptops, bikes, umbrellas and so on
    detector_checkpoint: str = ''
    # we started at 0.6 to keep junk out, but on our 30 recorded clips the detector only found the labeled
    # object in 48% of the frames where it was plainly visible. at 0.4 that went to 65% and the clips the
    # system got right went from 13 to 19 (rules) and 11 to 20 (GRU), see README. the extra junk this lets in
    # is handled by CARRIED_CLASSES and min_box_area below. picked after looking at those clips, so the README
    # reports every setting we tried, not just this one
    min_detection_score: float = 0.4
    tracked_classes: tuple = field(default_factory=lambda: CARRIED_CLASSES)
    # boxes smaller than this (in pixels of the processed 640-wide frame) are ignored. the smallest object we
    # labeled, a bottle across the library table, is about 1800 px; books on the far shelves are a few hundred
    # and the detector flickers on them frame to frame. 0 keeps everything
    min_box_area: float = 600.0

    # ---------------- object memory ----------------
    # objects confirmed in the first 2 seconds are "the scene as it was"; anything confirmed later
    # is reported as a new object
    setup_seconds: float = 2.0
    # a detection has to show up in 3 processed frames in a row before we save it, so one flickering
    # false detection doesn't turn into a remembered object
    confirm_frames: int = 3
    # IoU (lecture 14) above this with the last box means "same object, it just stayed or shifted a bit"
    match_iou: float = 0.3
    # when the object was moved its box no longer overlaps, so we fall back to appearance. ResNet
    # features of the same backpack from nearby views have cosine similarity well above 0.8, two
    # different backpacks usually sit lower
    reid_similarity: float = 0.8
    # an object that appears after the setup period must be seen this long in a row before it counts as new
    new_object_seconds: float = 1.0
    # two boxes from the same frame overlapping this much are one object under two class names (cup / vase)
    duplicate_iou: float = 0.5
    # pending (not yet confirmed) detections in consecutive frames must overlap this much to count
    # as the same thing
    pending_iou: float = 0.5
    # the saved appearance slowly follows the object (lighting drifts outdoors) but one bad crop,
    # e.g. half covered by a hand, only moves it 10%
    appearance_momentum: float = 0.9

    # ---------------- rule-based change detector ----------------
    # moved = center moved more than half the original box diagonal. scaling by box size means a far
    # (small) object and a near (big) object need the same relative move
    move_threshold: float = 0.5
    # the object has to be missing this long before we call it not visible. people walking past
    # block an object for about a second, so 2 seconds rides out most occlusions and missed detections
    missing_seconds: float = 2.0
    # while a person covers this much of where a missing object was, the object counts as blocked, not gone,
    # and its missing timer stops. on our clips people stood in front of the backpack for 3 to 7 seconds,
    # longer than missing_seconds, and every one of those got a false "not visible" before this
    person_cover_fraction: float = 0.25
    occlusion_check: bool = True

    # ---------------- camera motion check (lectures 8-11) ----------------
    # SIFT + RANSAC is the slowest step, and the camera does not jump between consecutive frames, so
    # we only re-estimate every 5 processed frames (0.5 s)
    camera_check_every: int = 5
    sift_features: int = 1000
    # 3 px inlier threshold as in my assignment 02. lecture 11's formula T = log(1-p) / log(1-(1-e)^s)
    # with p = 0.99, 40% outliers and 3-point samples asks for 19 trials; 200 leaves a wide margin for
    # scenes with more outliers and still takes only a few milliseconds
    ransac_threshold: float = 3.0
    ransac_iterations: int = 200
    # fewer inliers than this and the fitted transform is a guess, so the frame is marked "camera uncertain"
    min_inliers: int = 15
    # if the image corners move less than this the camera did not really move, and we skip the
    # transform so small RANSAC noise doesn't wobble every saved box
    camera_moved_pixels: float = 5.0

    # ---------------- GRU ----------------
    gru_hidden_size: int = 32
