"""Analyses quoted in the report that need no model, from the outputs of run_all.py.

  1. sigma check     : Gaussian sigma that turns pooled fixations into the official SALICON maps
  2. blur check      : effect of blurring the upsampled model maps (sigma = 0..50 px)
  3. person analysis : share of map energy inside COCO person masks (person images only)
  4. clutter         : alignment for cluttered vs. sparse images (median split on #objects)
  5. agreement       : Spearman correlation of per-image CC between Grad-CAM and Rollout

Usage: python scripts/extra_analyses.py [--run outputs/main] [--out outputs/figures]
Writes extra_stats.csv (one row per quantity / test).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analysis import holm  # noqa: E402
from src import data, metrics  # noqa: E402
from src.explain import to_image_space  # noqa: E402


def person_mask(img_id):
    coco = data._coco()
    image_id = int(img_id.rsplit("_", 1)[1])
    info = coco.imgs[image_id]
    mask = np.zeros((info["height"], info["width"]), dtype=bool)
    for ann in coco.loadAnns(coco.getAnnIds(imgIds=image_id, catIds=coco.getCatIds(catNms=["person"]),
                                            iscrowd=None)):
        mask |= coco.annToMask(ann).astype(bool)
    return mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/main")
    ap.add_argument("--out", default="outputs/figures")
    args = ap.parse_args()
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    d = pd.read_csv(run / "scores.csv").set_index("image")
    z = np.load(run / "maps.npz", allow_pickle=False)
    ids = list(z["ids"])
    cam12, roll12, cam_gt = z["gradcam_by_layer"][:, 11], z["rollout_by_layer"][:, 11], z["gradcam_gt"]

    fix = {i: data.load_fixations(i) for i in tqdm(ids, desc="fixations")}
    coords = {i: np.nonzero(f) for i, f in fix.items()}

    def negatives(img_id):
        return (np.concatenate([coords[j][0] for j in ids if j != img_id]),
                np.concatenate([coords[j][1] for j in ids if j != img_id]))

    rows = []

    def add(section, quantity, value, **kw):
        rows.append({"section": section, "quantity": quantity, "value": value, **kw})

    sigmas_h = [13, 16, 19, 22, 25]
    blur_sig = [0, 10, 20, 30, 50]
    per = []
    for n, img_id in enumerate(tqdm(ids, desc="images")):
        human = data.load_human_map(img_id)
        shape = human.shape
        neg = negatives(img_id)
        r = {"image": img_id}

        # 1. sigma check: pooled fixations blurred with sigma vs. official map
        for s in sigmas_h:
            m = fix[img_id].astype(np.float32)
            r[f"cc_official_s{s}"] = metrics.cc(cv2.GaussianBlur(m, (0, 0), s), human)

        # 2. blur check on the model maps
        for s in blur_sig:
            for name, grid in [("gradcam", cam12[n]), ("rollout", roll12[n])]:
                m = to_image_space(grid, shape, s)
                r[f"cc_{name}_b{s}"] = metrics.cc(m, human)
                r[f"sauc_{name}_b{s}"] = metrics.sauc(m, fix[img_id], *neg)

        # 3. person masks
        if d.loc[img_id, "has_person"]:
            pm = person_mask(img_id)
            r["person_area_union"] = float(pm.mean())
            r["person_human"] = metrics.energy_in_mask(human, pm)
            r["person_gradcam"] = metrics.energy_in_mask(to_image_space(cam12[n], shape), pm)
            r["person_rollout"] = metrics.energy_in_mask(to_image_space(roll12[n], shape), pm)
            if not np.isnan(cam_gt[n]).all():
                r["person_gradcam_gt"] = metrics.energy_in_mask(to_image_space(cam_gt[n], shape), pm)
        per.append(r)
    p = pd.DataFrame(per).set_index("image")
    p.to_csv(out / "extra_per_image.csv")

    for s in sigmas_h:
        v = p[f"cc_official_s{s}"]
        add("sigma_check", f"CC(blurred pooled fixations, official map), sigma={s}px", v.mean(), min=v.min())

    for name in ["gradcam", "rollout"]:
        assert np.allclose(p[f"cc_{name}_b0"], d.loc[p.index, f"cc_{name}"], atol=1e-6)
        for s in blur_sig:
            add("blur_check", f"{name} mean CC, model-map blur sigma={s}px", p[f"cc_{name}_b{s}"].mean())
            add("blur_check", f"{name} mean sAUC, model-map blur sigma={s}px", p[f"sauc_{name}_b{s}"].mean())
        cc_range = p[[f"cc_{name}_b{s}" for s in blur_sig]].mean().agg(["min", "max"])
        sa_range = p[[f"sauc_{name}_b{s}" for s in blur_sig]].mean().agg(["min", "max"])
        add("blur_check", f"{name} max change in mean CC over sigma", cc_range["max"] - cc_range["min"])
        add("blur_check", f"{name} max change in mean sAUC over sigma", sa_range["max"] - sa_range["min"])

    # 3. person energy: tests within a Holm family
    q = p.dropna(subset=["person_gradcam"])
    add("person", "n person images with defined Grad-CAM", len(q))
    for k in ["person_area_union", "person_human", "person_gradcam", "person_gradcam_gt", "person_rollout"]:
        add("person", f"mean {k}", q[k].mean(), n=int(q[k].notna().sum()))
    tests = []
    for a, b in [("person_gradcam", "person_area_union"), ("person_gradcam", "person_human"),
                 ("person_rollout", "person_area_union"), ("person_rollout", "person_human"),
                 ("person_human", "person_area_union"), ("person_gradcam_gt", "person_area_union")]:
        ok = q[a].notna() & q[b].notna()
        tests.append((f"{a} vs {b} (Wilcoxon)", wilcoxon(q.loc[ok, a], q.loc[ok, b]).pvalue, int(ok.sum())))
    for (name, pv, n_), ph in zip(tests, holm([t[1] for t in tests])):
        add("person", name, np.nan, p=pv, p_holm=ph, n=n_)

    # 4. clutter: median split on number of annotated objects
    med = d["n_objects"].median()
    tests = []
    for m in ["gradcam", "rollout"]:
        hi, lo = d[d.n_objects > med][f"sauc_{m}"], d[d.n_objects <= med][f"sauc_{m}"]
        tests.append((f"{m} sAUC: >{med:g} objects (n={len(hi)}) {hi.mean():.3f} vs <= (n={len(lo)}) {lo.mean():.3f}",
                      mannwhitneyu(hi, lo).pvalue))
        rho = spearmanr(d["n_objects"], d[f"sauc_{m}"])
        tests.append((f"{m} sAUC vs #objects (Spearman rho={rho.statistic:.3f})", rho.pvalue))
    for (name, pv), ph in zip(tests, holm([t[1] for t in tests])):
        add("clutter", name, np.nan, p=pv, p_holm=ph)

    # 5. agreement between the two explanations
    rho = spearmanr(d["cc_gradcam"], d["cc_rollout"])
    add("agreement", "Spearman rho, per-image CC Grad-CAM vs Rollout", rho.statistic, p=rho.pvalue)
    rho = spearmanr(d["sauc_gradcam"], d["sauc_rollout"])
    add("agreement", "Spearman rho, per-image sAUC Grad-CAM vs Rollout", rho.statistic, p=rho.pvalue)

    s = pd.DataFrame(rows)
    s.to_csv(out / "extra_stats.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_colwidth", 90, "display.max_rows", 200):
        print(s.to_string(index=False))


if __name__ == "__main__":
    main()
