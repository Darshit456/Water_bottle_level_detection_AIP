"""
crop.py
Find the bottle in a photo with a pretrained YOLO detector and cut it out.
Used by step 7 (making the crops) and later by evaluation, so training
and validation photos are cropped in exactly the same way.

Version 3:
  - biggest YOLO11 model (yolo11x) at detection size 1024
  - second try for photos where nothing was found: test-time augmentation,
    larger detection size (1280) and a lower confidence limit
  - partial detections of the same bottle (e.g. top and bottom half) are merged
  - larger margin at the TOP (YOLO often misses the thin, clear bottle neck)
  - the box is never made smaller: if it does not fit, the crop is padded
"""
from PIL import Image, ImageOps
from ultralytics import YOLO

Image.MAX_IMAGE_PIXELS = 300_000_000      # allow our 200 MP photos

BOTTLE_CLASS = 39          # "bottle" in the COCO dataset
DETECT_SIZE = 1024         # YOLO works on the photo at this size (default 640)
GOOD_CONF = 0.25           # detections at least this sure count as "confident"
MIN_CONF = 0.05            # below this, YOLO's guess is ignored
RETRY_CONF = 0.02          # second try: accept even less sure detections
RETRY_SIZE = 1280          # second try: look at the photo in more detail
MARGIN_X = 0.10            # extra space left/right (10 % of box width)
MARGIN_TOP = 0.25          # extra space on top (the clear neck is often missed)
MARGIN_BOTTOM = 0.10       # extra space at the bottom
ASPECT = 288 / 384         # width / height of the model input (3 : 4)
CROP_SIZE = (384, 512)     # saved crop size (width, height), same 3 : 4 shape

_detector = None


def get_detector():
    """Load YOLO once (weights are downloaded the first time)."""
    global _detector
    if _detector is None:
        _detector = YOLO("yolo11x.pt")
    return _detector


def load_full(path, max_size=2048):
    """Open an ORIGINAL photo upright, at up to max_size pixels (keeps detail)."""
    img = Image.open(path)
    img.draft("RGB", (max_size, max_size))     # fast JPEG decoding at reduced size
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((max_size, max_size))
    return img


def find_bottle(img):
    """
    Returns (box, confidence) for the bottle, or (None, 0.0) if none is found.
    box = [x1, y1, x2, y2] in pixels.
    1. Main box: among confident detections the BIGGEST, otherwise the most confident.
    2. Other detections that sit in the same column and touch the main box
       vertically are merged into it (YOLO sometimes finds only part of a clear bottle).
    """
    result = get_detector().predict(img, classes=[BOTTLE_CLASS], conf=MIN_CONF,
                                    imgsz=DETECT_SIZE, verbose=False)[0]
    if len(result.boxes) == 0:
        # second try: flipped/scaled copies (augment), more detail, lower limit
        result = get_detector().predict(img, classes=[BOTTLE_CLASS], conf=RETRY_CONF,
                                        imgsz=RETRY_SIZE, augment=True, verbose=False)[0]
    if len(result.boxes) == 0:
        return None, 0.0
    boxes = result.boxes.xyxy.tolist()
    confs = result.boxes.conf.tolist()

    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    confident = [i for i, c in enumerate(confs) if c >= GOOD_CONF]
    if confident:
        best = max(confident, key=lambda i: area(boxes[i]))
    else:
        best = max(range(len(confs)), key=lambda i: confs[i])
    main = list(boxes[best])

    for b in boxes:
        h = main[3] - main[1]
        centre_x = (b[0] + b[2]) / 2
        same_column = main[0] <= centre_x <= main[2]
        touches = b[1] < main[3] + 0.2 * h and b[3] > main[1] - 0.2 * h
        if same_column and touches:
            main = [min(main[0], b[0]), min(main[1], b[1]), max(main[2], b[2]), max(main[3], b[3])]
    return main, confs[best]


def expand_box(box, img_w, img_h, margin=True):
    """
    Add a margin, then widen (or heighten) the box to the 3 : 4 shape.
    The box is only SHIFTED to stay inside the photo, never made smaller.
    If it is bigger than the photo, it stays centred and the crop gets padding.
    """
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if margin:
        x1, x2 = x1 - w * MARGIN_X, x2 + w * MARGIN_X
        y1, y2 = y1 - h * MARGIN_TOP, y2 + h * MARGIN_BOTTOM

    w, h = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    if w / h < ASPECT:          # too thin (normal for a bottle) -> make wider
        w = h * ASPECT
    else:                       # too wide -> make taller
        h = w / ASPECT

    x1 = min(max(cx - w / 2, 0), img_w - w) if w <= img_w else (img_w - w) / 2
    y1 = min(max(cy - h / 2, 0), img_h - h) if h <= img_h else (img_h - h) / 2
    return x1, y1, x1 + w, y1 + h


def crop_photo(img):
    """
    img: upright PIL photo.
    Returns (crop, confidence, fallback, box):
      crop       PIL image of size CROP_SIZE (384 x 512)
      confidence YOLO's confidence (0 if nothing found)
      fallback   True if no bottle was found and the whole photo was used
      box        the detected bottle box (before margin), or None
    """
    box, conf = find_bottle(img)
    fallback = box is None
    if fallback:   # whole photo, no extra margin
        x1, y1, x2, y2 = expand_box((0, 0, img.width, img.height), img.width, img.height, margin=False)
    else:
        x1, y1, x2, y2 = expand_box(box, img.width, img.height)
    crop = img.crop((round(x1), round(y1), round(x2), round(y2)))   # outside the photo -> black padding
    return crop.resize(CROP_SIZE, Image.LANCZOS), conf, fallback, box