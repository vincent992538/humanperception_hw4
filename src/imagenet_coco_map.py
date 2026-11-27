"""Hand-built mapping from COCO categories to ImageNet-1k class indices.

COCO categories with no reasonable ImageNet counterpart (e.g. person, giraffe,
skateboard) are absent; images whose labels are all unmapped get correctness=None.
"""


def _r(a, b):
    return list(range(a, b + 1))


COCO_TO_IMAGENET = {
    "bird": _r(7, 24) + _r(80, 100) + _r(127, 146),
    "cat": _r(281, 285),
    "dog": _r(151, 268),
    "horse": [339, 603],
    "sheep": [348],
    "cow": [345, 346, 347],
    "elephant": [101, 385, 386],
    "bear": _r(294, 297),
    "zebra": [340],
    "bicycle": [444, 671],
    "car": [436, 468, 479, 511, 581, 609, 627, 656, 661, 717, 751, 817],
    "motorcycle": [665, 670],
    "airplane": [404, 895],
    "bus": [654, 779, 874],
    "train": [466, 547, 565, 705, 820],
    "truck": [555, 569, 675, 717, 734, 864, 867],
    "boat": [472, 484, 510, 554, 576, 625, 628, 693, 724, 780, 814, 833, 871, 914],
    "traffic light": [920],
    "stop sign": [919],
    "parking meter": [704],
    "bench": [703],
    "backpack": [414],
    "umbrella": [879],
    "handbag": [748],
    "tie": [457, 906],
    "skis": [795],
    "sports ball": [429, 430, 574, 722, 768, 805, 852, 890],
    "tennis racket": [752],
    "bottle": [440, 720, 737, 898, 901, 907],
    "wine glass": [572],
    "cup": [504, 968],
    "spoon": [910],
    "bowl": [659, 809],
    "banana": [954],
    "apple": [948],
    "sandwich": [933, 934],
    "orange": [950],
    "broccoli": [937],
    "hot dog": [934],
    "pizza": [963],
    "chair": [423, 559, 765, 857],
    "couch": [831],
    "potted plant": [738],
    "bed": [564],
    "dining table": [532],
    "toilet": [861],
    "tv": [664, 782, 851],
    "laptop": [620, 681],
    "mouse": [673],
    "remote": [761],
    "keyboard": [508],
    "cell phone": [487],
    "microwave": [651],
    "oven": [827],
    "toaster": [859],
    "sink": [896],
    "refrigerator": [760],
    "book": [921],
    "clock": [409, 530, 892],
    "vase": [883],
    "teddy bear": [850],
    "hair drier": [589],
}


def correctness(pred_indices, coco_labels):
    """True/False if any GT label is mappable, else None.

    pred_indices: ImageNet class indices to test (e.g. top-1 as [i], or top-5).
    """
    mappable = [c for c in coco_labels if c in COCO_TO_IMAGENET]
    if not mappable:
        return None
    allowed = {i for c in mappable for i in COCO_TO_IMAGENET[c]}
    return any(int(i) in allowed for i in pred_indices)
