"""Loading SALICON 2017 (LSUN'17) val data and COCO 2014 object labels."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.io as sio
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
IMG_DIR = DATA / "salicon" / "images" / "val"
FIX_DIR = DATA / "salicon" / "fixations" / "val"
MAP_DIR = DATA / "salicon" / "maps" / "val"
COCO_ANN = DATA / "coco" / "instances_val2014.json"


def list_ids():
    return sorted(p.stem for p in IMG_DIR.glob("*.jpg"))


def load_image(img_id):
    return Image.open(IMG_DIR / f"{img_id}.jpg").convert("RGB")


def load_human_map(img_id):
    """Continuous human saliency map in [0, 1], same size as the image (H, W)."""
    m = np.asarray(Image.open(MAP_DIR / f"{img_id}.png").convert("L"), dtype=np.float64)
    return m / 255.0


# Gaussian sigma (px) that reproduces the official SALICON maps from pooled fixations
# (mean CC 0.9997 on the 100 sampled val images; see extra_analyses.py).
HUMAN_MAP_SIGMA = 19


def load_subject_fixations(img_id):
    """Per-subject fixations as a list of (y, x) 0-based int arrays, plus image (H, W).

    The .mat files store fixations as 1-based [x, y] pixel coordinates.
    """
    m = sio.loadmat(FIX_DIR / f"{img_id}.mat")
    h, w = (int(v) for v in m["resolution"].ravel())
    subjects = []
    for subj in m["gaze"].ravel():
        pts = subj["fixations"]
        if pts.size == 0:
            continue
        x = np.clip(pts[:, 0].astype(int) - 1, 0, w - 1)
        y = np.clip(pts[:, 1].astype(int) - 1, 0, h - 1)
        subjects.append((y, x))
    return subjects, (h, w)


def fixation_map(subjects, shape):
    fix = np.zeros(shape, dtype=bool)
    for y, x in subjects:
        fix[y, x] = True
    return fix


def load_fixations(img_id):
    """Pooled fixations of all subjects as a binary (H, W) map."""
    subjects, shape = load_subject_fixations(img_id)
    return fixation_map(subjects, shape)


def split_half_fixations(img_id, rng):
    """Randomly split subjects into two halves; returns two binary (H, W) fixation maps."""
    subjects, shape = load_subject_fixations(img_id)
    order = rng.permutation(len(subjects))
    half = len(subjects) // 2
    a = [subjects[i] for i in order[:half]]
    b = [subjects[i] for i in order[half:]]
    return fixation_map(a, shape), fixation_map(b, shape)


def blur_fixations(fix):
    """Continuous saliency map from a binary fixation map, same recipe as the official maps."""
    import cv2

    m = cv2.GaussianBlur(fix.astype(np.float32), (0, 0), HUMAN_MAP_SIGMA)
    return m / m.max() if m.max() > 0 else m


@lru_cache(maxsize=1)
def _coco():
    from pycocotools.coco import COCO

    return COCO(str(COCO_ANN))


def coco_object_mask(img_id):
    """Union of all annotated COCO object masks for the image, as a bool (H, W) map."""
    coco = _coco()
    image_id = int(img_id.rsplit("_", 1)[1])
    info = coco.imgs[image_id]
    mask = np.zeros((info["height"], info["width"]), dtype=bool)
    for ann in coco.loadAnns(coco.getAnnIds(imgIds=image_id, iscrowd=None)):
        mask |= coco.annToMask(ann).astype(bool)
    return mask


@lru_cache(maxsize=1)
def coco_index():
    """Returns (category names in id order, {img_id: info}) for COCO val2014."""
    d = json.loads(COCO_ANN.read_text())
    cats = sorted(d["categories"], key=lambda c: c["id"])
    cat_name = {c["id"]: c["name"] for c in cats}
    by_file = {im["id"]: Path(im["file_name"]).stem for im in d["images"]}
    sizes = {im["id"]: im["width"] * im["height"] for im in d["images"]}
    info = {stem: {"labels": set(), "n_objects": 0, "person_area": 0.0} for stem in by_file.values()}
    for a in d["annotations"]:
        stem = by_file[a["image_id"]]
        name = cat_name[a["category_id"]]
        rec = info[stem]
        rec["labels"].add(name)
        rec["n_objects"] += 1
        if name == "person":
            rec["person_area"] = max(rec["person_area"], a["area"] / sizes[a["image_id"]])
    return [c["name"] for c in cats], info
