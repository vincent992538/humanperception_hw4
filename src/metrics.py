"""Saliency alignment metrics (definitions follow the MIT saliency benchmark)."""
import numpy as np


def _standardize(m):
    m = np.asarray(m, dtype=np.float64)
    s = m.std()
    return (m - m.mean()) / s if s > 0 else m - m.mean()


def cc(pred, human_map):
    """Pearson correlation between two continuous maps of the same shape."""
    a, b = _standardize(pred), _standardize(human_map)
    return float((a * b).mean())


def nss(pred, fixations):
    """Mean standardized prediction value at human fixation locations."""
    fixations = np.asarray(fixations, dtype=bool)
    if not fixations.any():
        return float("nan")
    return float(_standardize(pred)[fixations].mean())


def sauc(pred, fixations, neg_y, neg_x):
    """Shuffled AUC: positives = pred at this image's fixations, negatives = pred at
    fixation locations taken from *other* images (neg_y, neg_x). Center bias is shared
    by both sets, so a pure center prior scores ~0.5. Ties count as 0.5 (Mann-Whitney).
    """
    from scipy.stats import rankdata

    pred = np.asarray(pred, dtype=np.float64)
    pos = pred[np.asarray(fixations, dtype=bool)]
    neg = pred[neg_y, neg_x]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    ranks = rankdata(np.concatenate([pos, neg]))
    u = ranks[: pos.size].sum() - pos.size * (pos.size + 1) / 2
    return float(u / (pos.size * neg.size))


def energy_in_mask(pred, mask):
    """Share of the (non-negative) map's total mass that falls inside a binary mask."""
    pred = np.clip(np.asarray(pred, dtype=np.float64), 0, None)
    total = pred.sum()
    return float(pred[np.asarray(mask, dtype=bool)].sum() / total) if total > 0 else float("nan")


def center_bias_map(shape, sigma_frac=0.25):
    """Isotropic-in-normalized-coordinates Gaussian at the image center."""
    h, w = shape
    y, x = np.mgrid[0:h, 0:w]
    yy = (y - (h - 1) / 2) / (sigma_frac * h)
    xx = (x - (w - 1) / 2) / (sigma_frac * w)
    return np.exp(-0.5 * (xx ** 2 + yy ** 2))
