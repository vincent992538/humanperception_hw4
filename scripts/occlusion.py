"""Occlusion test: does hiding the region people look at change the prediction?

For each image the model's top-1 class c on the clean image is fixed. We then hide the top q
fraction of pixels ranked by (a) the official human saliency map, (b) Grad-CAM for c,
(c) Attention Rollout, (d) the center-bias Gaussian, and (e) a smooth random map
(3 seeds). (d) and (e) are area-matched controls.
Hidden pixels are replaced by a Gaussian-blurred copy of the image (sigma = 20 px), which
removes detail but keeps colour and layout. We record the drop in p(c) and whether the
top-1 class changes.

Usage: python scripts/occlusion.py [--n 100] [--seed 0] [--fractions 0.1 0.2 0.3]
Writes outputs/occlusion/occlusion.csv (one row per image x map x fraction) and summary.csv.
"""
import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import wilcoxon
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analysis import holm  # noqa: E402
from src import data, metrics  # noqa: E402
from src.explain import GRID, PREPROCESS, VitExplainer, default_device, to_image_space  # noqa: E402

FILL_SIGMA = 20
N_RANDOM = 3


def top_mask(m, q, rng):
    """Boolean mask of the q fraction of pixels with the highest map value (random tie-break)."""
    flat = m.ravel() + rng.random(m.size) * 1e-9
    k = int(round(q * m.size))
    mask = np.zeros(m.size, dtype=bool)
    mask[np.argpartition(-flat, k - 1)[:k]] = True
    return mask.reshape(m.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    ap.add_argument("--out", default="outputs/occlusion")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ids = sorted(random.Random(args.seed).sample(data.list_ids(), args.n))  # same subset as run_all.py
    ex = VitExplainer(device=default_device())
    rng = np.random.default_rng(args.seed)
    rows = []
    for img_id in tqdm(ids, desc="occlusion"):
        img = data.load_image(img_id)
        arr = np.asarray(img).astype(np.float32)
        shape = arr.shape[:2]
        fill = cv2.GaussianBlur(arr, (0, 0), FILL_SIGMA)

        r = ex.explain(img)
        c, p0 = r["pred"], float(r["probs"][r["pred"]])
        maps = {"human": data.load_human_map(img_id),
                "gradcam": to_image_space(r["gradcam"], shape),
                "rollout": to_image_space(r["rollout"], shape),
                "center": metrics.center_bias_map(shape)}
        for s in range(N_RANDOM):
            maps[f"random{s}"] = to_image_space(rng.random((GRID, GRID)), shape)

        keys, batch = [], []
        for q in args.fractions:
            for name, m in maps.items():
                mask = top_mask(m, q, rng)[..., None]
                occ = np.where(mask, fill, arr).clip(0, 255).astype(np.uint8)
                batch.append(PREPROCESS(Image.fromarray(occ)))
                keys.append((q, name))
        with torch.no_grad():
            probs = ex.model(pixel_values=torch.stack(batch).to(ex.device)).logits.softmax(-1).cpu().numpy()
        for (q, name), pr in zip(keys, probs):
            rows.append({"image": img_id, "fraction": q, "map": name, "pred": c, "p_clean": p0,
                         "p_occluded": float(pr[c]), "drop": p0 - float(pr[c]),
                         "flipped": int(pr.argmax() != c)})

    df = pd.DataFrame(rows)
    df.to_csv(out / "occlusion.csv", index=False)

    # Average the random seeds into one control per image.
    df["map"] = df["map"].str.replace(r"random\d", "random", regex=True)
    agg = df.groupby(["image", "fraction", "map"], as_index=False)[["drop", "flipped"]].mean()
    summ, tests = [], []
    for q, g in agg.groupby("fraction"):
        w = g.pivot(index="image", columns="map", values="drop")
        f = g.pivot(index="image", columns="map", values="flipped")
        for name in ["human", "gradcam", "rollout", "center", "random"]:
            summ.append({"fraction": q, "map": name, "mean_drop": w[name].mean(),
                         "median_drop": w[name].median(), "flip_rate": f[name].mean()})
        for a, b in [("human", "random"), ("human", "center"), ("gradcam", "random"),
                     ("rollout", "random"), ("gradcam", "human")]:
            tests.append({"fraction": q, "comparison": f"{a} vs {b} (drop, Wilcoxon)",
                          "mean_a": w[a].mean(), "mean_b": w[b].mean(), "p": wilcoxon(w[a], w[b]).pvalue})
    t = pd.DataFrame(tests)
    t["p_holm"] = holm(t["p"].values)
    s = pd.DataFrame(summ)
    s.to_csv(out / "summary.csv", index=False)
    t.to_csv(out / "tests.csv", index=False)
    print(s.round(3).to_string(index=False))
    print(t.assign(p=t.p.map("{:.2g}".format), p_holm=t.p_holm.map("{:.2g}".format)).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
