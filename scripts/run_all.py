"""Main experiment: human-model attention alignment on a random SALICON val subset.

For each image:
  model maps  : Grad-CAM (layer 12, predicted class), Grad-CAM (layer 12, best ground-truth
                class), Attention Rollout (layers 1..12); plus per-layer Grad-CAM, rollout
                prefixes (1..L) and single-layer CLS attention for the depth analysis
  references  : center-bias Gaussian; human split-half ceiling
  metrics     : CC (vs official map), NSS and shuffled AUC (vs pooled fixations),
                share of map energy inside COCO object masks

Usage: python scripts/run_all.py [--n 100] [--seed 0] [--out outputs/main]
Outputs (in --out): scores.csv, layer_scores.csv, maps.npz, config.json
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import data, metrics  # noqa: E402
from src.explain import MODEL_NAME, VitExplainer, to_image_space  # noqa: E402
from src.imagenet_coco_map import COCO_TO_IMAGENET, correctness  # noqa: E402

LAYER_METHODS = {"gradcam": "gradcam_by_layer", "rollout": "rollout_by_layer", "raw_attn": "raw_attn_by_layer"}


def score(pred_map, human_map, fix, neg, obj_mask):
    return {
        "cc": metrics.cc(pred_map, human_map),
        "nss": metrics.nss(pred_map, fix),
        "sauc": metrics.sauc(pred_map, fix, *neg),
        "obj_energy": metrics.energy_in_mask(pred_map, obj_mask),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sigma", type=float, default=0.0, help="Gaussian blur (px) on upsampled model maps")
    ap.add_argument("--head-fusion", default="mean", choices=["mean", "max", "min"])
    ap.add_argument("--out", default="outputs/main")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    ids = sorted(random.Random(args.seed).sample(data.list_ids(), args.n))
    _, info = data.coco_index()

    # Shuffled-AUC negatives: fixation locations pooled from all *other* sampled images.
    fix_maps = {i: data.load_fixations(i) for i in tqdm(ids, desc="loading fixations")}
    coords = {i: np.nonzero(f) for i, f in fix_maps.items()}

    def negatives(img_id):
        ys = np.concatenate([coords[j][0] for j in ids if j != img_id])
        xs = np.concatenate([coords[j][1] for j in ids if j != img_id])
        return ys, xs

    ex = VitExplainer(device=device)
    all_layers = list(range(ex.n_layers))
    split_rng = np.random.default_rng(args.seed)

    rows, layer_rows, saved = [], [], {}
    t0 = time.time()
    for img_id in tqdm(ids, desc="explaining"):
        img = data.load_image(img_id)
        human = data.load_human_map(img_id)
        fix = fix_maps[img_id]
        shape = human.shape
        neg = negatives(img_id)
        obj = data.coco_object_mask(img_id)
        labels = info[img_id]["labels"]

        r = ex.explain(img, head_fusion=args.head_fusion, cam_layers=all_layers)
        probs = r["probs"]
        top5 = np.argsort(-probs)[:5]

        # Grad-CAM for the most probable ImageNet class that matches a ground-truth COCO label.
        candidates = sorted({k for c in labels if c in COCO_TO_IMAGENET for k in COCO_TO_IMAGENET[c]})
        gt_target = max(candidates, key=lambda k: probs[k]) if candidates else None
        if gt_target is None:
            gt_cam = None
        elif gt_target == r["pred"]:
            gt_cam = r["gradcam"]
        else:
            gt_cam = ex.explain(img, target=gt_target, head_fusion=args.head_fusion)["gradcam"]

        maps = {
            "gradcam": to_image_space(r["gradcam"], shape, args.sigma),
            "rollout": to_image_space(r["rollout"], shape, args.sigma),
            "center": metrics.center_bias_map(shape),
        }
        if gt_cam is not None:
            maps["gradcam_gt"] = to_image_space(gt_cam, shape, args.sigma)

        row = {
            "image": img_id,
            "gt_labels": ", ".join(sorted(labels)),
            "n_objects": info[img_id]["n_objects"],
            "has_person": "person" in labels,
            "person_area": info[img_id]["person_area"],
            "object_area": float(obj.mean()),
            "n_fixations": int(fix.sum()),
            "pred": ex.class_names[r["pred"]].split(",")[0],
            "pred_prob": float(probs[r["pred"]]),
            "top1_correct": correctness([r["pred"]], labels),
            "top5_correct": correctness(top5, labels),
            "gt_target": ex.class_names[gt_target].split(",")[0] if gt_target is not None else None,
            "gt_target_prob": float(probs[gt_target]) if gt_target is not None else None,
        }
        for name, m in maps.items():
            for k, v in score(m, human, fix, neg, obj).items():
                row[f"{k}_{name}"] = v
        row["obj_energy_human"] = metrics.energy_in_mask(human, obj)

        # Human split-half ceiling: half A's blurred map predicts half B's fixations / map.
        fa, fb = data.split_half_fixations(img_id, split_rng)
        ha, hb = data.blur_fixations(fa), data.blur_fixations(fb)
        row["cc_human_half"] = metrics.cc(ha, hb)
        row["nss_human_half"] = metrics.nss(ha, fb)
        row["sauc_human_half"] = metrics.sauc(ha, fb, *neg)
        rows.append(row)

        for method, key in LAYER_METHODS.items():
            for layer, grid in r[key].items():
                m = to_image_space(grid, shape, args.sigma)
                layer_rows.append({"image": img_id, "method": method, "layer": layer,
                                   "cc": metrics.cc(m, human), "nss": metrics.nss(m, fix),
                                   "sauc": metrics.sauc(m, fix, *neg)})

        saved[img_id] = {
            "gradcam_by_layer": np.stack([r["gradcam_by_layer"][l] for l in range(1, ex.n_layers + 1)]),
            "rollout_by_layer": np.stack([r["rollout_by_layer"][l] for l in range(1, ex.n_layers + 1)]),
            "raw_attn_by_layer": np.stack([r["raw_attn_by_layer"][l] for l in range(1, ex.n_layers + 1)]),
            "gradcam_gt": gt_cam if gt_cam is not None else np.full_like(r["gradcam"], np.nan),
        }

    df = pd.DataFrame(rows)
    df.to_csv(out / "scores.csv", index=False)
    pd.DataFrame(layer_rows).to_csv(out / "layer_scores.csv", index=False)
    np.savez_compressed(out / "maps.npz", ids=np.array(ids),
                        **{f"{k}": np.stack([saved[i][k] for i in ids]) for k in saved[ids[0]]})
    (out / "config.json").write_text(json.dumps({
        "n": args.n, "seed": args.seed, "sigma": args.sigma, "head_fusion": args.head_fusion,
        "model": MODEL_NAME, "human_map_sigma": data.HUMAN_MAP_SIGMA,
        "sauc_negatives": "fixations pooled from all other sampled images",
        "gradcam_layer": "encoder.layer[11].layernorm_before", "runtime_s": round(time.time() - t0, 1),
    }, indent=2))

    print(f"\n{len(df)} images, {time.time() - t0:.0f}s")
    cols = ["gradcam", "gradcam_gt", "rollout", "center", "human_half"]
    table = pd.DataFrame({m: {k: f"{df[f'{k}_{m}'].mean():.3f} ± {df[f'{k}_{m}'].std():.3f}"
                              for k in ["cc", "nss", "sauc"] if f"{k}_{m}" in df}
                          for m in cols}).T
    print(table.to_string())
    print("\nshare of map energy inside COCO object masks (mean):")
    print({k: round(df[f"obj_energy_{k}"].mean(), 3) for k in ["gradcam", "gradcam_gt", "rollout", "center", "human"]},
          "| object area share:", round(df["object_area"].mean(), 3))
    print("\ntop-1 correct:", df["top1_correct"].value_counts(dropna=False).to_dict(),
          "| top-5 correct:", df["top5_correct"].value_counts(dropna=False).to_dict())
    print(f"saved to {out}/")


if __name__ == "__main__":
    main()
