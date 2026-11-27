"""Pilot run: 5 content-diverse SALICON val images -> explanations, CC/NSS, figure.

Usage: python scripts/run_pilot.py [--sigma 0] [--head-fusion mean] [--discard-ratio 0]
"""
import argparse
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import data, metrics  # noqa: E402
from src.explain import VitExplainer, to_image_space  # noqa: E402
from src.imagenet_coco_map import correctness  # noqa: E402

ANIMALS = {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}

CRITERIA = [
    ("large person", lambda r: r["person_area"] > 0.2),
    ("single object", lambda r: r["n_objects"] == 1 and "person" not in r["labels"]),
    ("animal, no person", lambda r: r["labels"] & ANIMALS and "person" not in r["labels"]),
    ("sign / text", lambda r: r["labels"] & {"stop sign", "clock"}),
    ("cluttered (>=15 objects)", lambda r: r["n_objects"] >= 15),
]


def pick_images(seed):
    _, info = data.coco_index()
    ids = [i for i in data.list_ids() if info.get(i, {}).get("n_objects", 0) > 0]
    rng = random.Random(seed)
    chosen = []
    for name, rule in CRITERIA:
        pool = [i for i in ids if rule(info[i]) and i not in {c for c, _ in chosen}]
        chosen.append((rng.choice(pool), name))
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sigma", type=float, default=0.0, help="Gaussian blur (px) after upsampling model maps")
    ap.add_argument("--head-fusion", default="mean", choices=["mean", "max", "min"])
    ap.add_argument("--discard-ratio", type=float, default=0.0)
    ap.add_argument("--out", default="outputs/pilot")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    _, info = data.coco_index()
    explainer = VitExplainer(device=device)
    class_names = explainer.class_names

    rows, panels = [], []
    for img_id, why in pick_images(args.seed):
        img = data.load_image(img_id)
        human = data.load_human_map(img_id)
        fix = data.load_fixations(img_id)
        shape = human.shape

        r = explainer.explain(img, head_fusion=args.head_fusion, discard_ratio=args.discard_ratio)
        maps = {
            "rollout": to_image_space(r["rollout"], shape, args.sigma),
            "gradcam": to_image_space(r["gradcam"], shape, args.sigma),
            "center": metrics.center_bias_map(shape),
        }
        labels = info[img_id]["labels"]
        pred_name = class_names[r["pred"]].split(",")[0]
        top5 = np.argsort(-r["probs"])[:5]
        row = {
            "image": img_id, "criterion": why, "gt_labels": ", ".join(sorted(labels)),
            "pred": pred_name, "pred_prob": float(r["probs"][r["pred"]]),
            "top1_correct": correctness([r["pred"]], labels), "top5_correct": correctness(top5, labels),
            "n_fixations": int(fix.sum()),
        }
        for k, m in maps.items():
            row[f"cc_{k}"] = metrics.cc(m, human)
            row[f"nss_{k}"] = metrics.nss(m, fix)
        rows.append(row)
        panels.append((img, human, fix, maps, row))
        print(f"{img_id} [{why}] pred={pred_name} ({row['pred_prob']:.2f}) correct={row['top1_correct']} "
              f"| CC roll={row['cc_rollout']:.3f} cam={row['cc_gradcam']:.3f} ctr={row['cc_center']:.3f} "
              f"| NSS roll={row['nss_rollout']:.2f} cam={row['nss_gradcam']:.2f} ctr={row['nss_center']:.2f}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "pilot_scores.csv", index=False)
    print("\nmean scores:\n", df[[c for c in df if c.startswith(("cc_", "nss_"))]].mean().round(3).to_string())

    fig, axes = plt.subplots(len(panels), 4, figsize=(16, 3.2 * len(panels)))
    for ax_row, (img, human, fix, maps, row) in zip(axes, panels):
        ys, xs = np.nonzero(fix)
        ax_row[0].imshow(img)
        mark = {True: "correct", False: "wrong", None: "n/a"}[row["top1_correct"]]
        ax_row[0].set_title(f"{row['criterion']}\npred: {row['pred']} ({mark})\nGT: {row['gt_labels']}", fontsize=8)
        ax_row[1].imshow(img)
        ax_row[1].imshow(human, cmap="jet", alpha=0.5)
        ax_row[1].scatter(xs, ys, s=1, c="white", alpha=0.6)
        ax_row[1].set_title("Human (SALICON) + fixations", fontsize=9)
        for ax, k, title in [(ax_row[2], "gradcam", "Grad-CAM"), (ax_row[3], "rollout", "Attention Rollout")]:
            ax.imshow(img)
            ax.imshow(maps[k], cmap="jet", alpha=0.5)
            ax.set_title(f"{title}\nCC={row[f'cc_{k}']:.3f}  NSS={row[f'nss_{k}']:.2f}", fontsize=9)
        for ax in ax_row:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "pilot_grid.png", dpi=110)
    print(f"\nsaved {out/'pilot_scores.csv'} and {out/'pilot_grid.png'}")


if __name__ == "__main__":
    main()
