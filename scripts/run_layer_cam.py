"""Depth sensitivity of both explanation methods vs. human attention.

- Grad-CAM at layer L: CAM from block L's layernorm_before.
- Rollout up to layer L: attention rollout over blocks 1..L (contiguous).

Every L = 1..12 is computed and reported; no single layer is selected using human data.
Uses the same 5 pilot images as run_pilot.py. Writes:
  outputs/layer_cam/layer_scores.csv   one row per (image, method, layer)
  outputs/layer_cam/layer_curve.png    CC / NSS vs. layer for both methods
  outputs/layer_cam/layer_cam_grid.png       Grad-CAM maps at the layers in --show
  outputs/layer_cam/layer_rollout_grid.png   rollout maps at the layers in --show
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_pilot import pick_images  # noqa: E402
from src import data, metrics  # noqa: E402
from src.explain import VitExplainer, to_image_space  # noqa: E402

METHODS = {"gradcam": ("gradcam_by_layer", "Grad-CAM at layer L"),
           "rollout": ("rollout_by_layer", "Rollout over layers 1..L"),
           "raw_attn": ("raw_attn_by_layer", "CLS attention of layer L only")}
GRID_LABEL = {"gradcam": "Grad-CAM layer {}", "rollout": "Rollout layers 1-{}", "raw_attn": "CLS attention layer {}"}


def plot_grid(panels, method, show, path):
    cols = 2 + len(show)
    fig, axes = plt.subplots(len(panels), cols, figsize=(3.4 * cols, 2.7 * len(panels)))
    for ax_row, p in zip(axes, panels):
        ax_row[0].imshow(p["img"])
        ax_row[0].set_title(f"{p['why']}\npred: {p['pred']}", fontsize=8)
        ax_row[1].imshow(p["img"])
        ax_row[1].imshow(p["human"], cmap="jet", alpha=0.5)
        ax_row[1].set_title("Human", fontsize=8)
        for ax, l in zip(ax_row[2:], show):
            m = p["maps"][method][l]
            ax.imshow(p["img"])
            ax.imshow(m, cmap="jet", alpha=0.5)
            label = GRID_LABEL[method].format(l)
            ax.set_title(f"{label}\nCC={metrics.cc(m, p['human']):.3f}", fontsize=8)
        for ax in ax_row:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", type=int, nargs="+", default=[4, 8, 12], help="1-based layers to plot")
    ap.add_argument("--out", default="outputs/layer_cam")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ex = VitExplainer(device="cuda" if torch.cuda.is_available() else "cpu")

    rows, panels = [], []
    for img_id, why in pick_images(args.seed):
        img = data.load_image(img_id)
        human = data.load_human_map(img_id)
        fix = data.load_fixations(img_id)
        r = ex.explain(img, cam_layers=list(range(ex.n_layers)))
        maps = {}
        for method, (key, _) in METHODS.items():
            maps[method] = {l: to_image_space(m, human.shape) for l, m in r[key].items()}
            for l, m in maps[method].items():
                rows.append({"image": img_id, "criterion": why, "method": method, "layer": l,
                             "cc": metrics.cc(m, human), "nss": metrics.nss(m, fix)})
        panels.append({"img": img, "human": human, "maps": maps, "why": why,
                       "pred": ex.class_names[r["pred"]].split(",")[0]})

    df = pd.DataFrame(rows)
    df.to_csv(out / "layer_scores.csv", index=False)
    summary = df.groupby(["method", "layer"])[["cc", "nss"]].mean().unstack("method")
    print(summary.round(3).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, k in zip(axes, ["cc", "nss"]):
        for color, (method, (_, label)) in zip(["C3", "C0", "C2"], METHODS.items()):
            sub = df[df.method == method]
            for _, g in sub.groupby("image"):
                ax.plot(g["layer"], g[k], color=color, lw=0.8, alpha=0.25)
            mean = sub.groupby("layer")[k].mean()
            ax.plot(mean.index, mean.values, color=color, lw=2.5, marker="o", label=f"{label} (mean)")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(range(1, ex.n_layers + 1))
        ax.set_xlabel("layer L")
        ax.set_ylabel(k.upper())
        ax.legend(fontsize=8)
    axes[0].set_title("CC with human saliency map (thin = single images)")
    axes[1].set_title("NSS at human fixations")
    fig.tight_layout()
    fig.savefig(out / "layer_curve.png", dpi=110)
    plt.close(fig)

    plot_grid(panels, "gradcam", args.show, out / "layer_cam_grid.png")
    plot_grid(panels, "rollout", args.show, out / "layer_rollout_grid.png")
    plot_grid(panels, "raw_attn", args.show, out / "layer_raw_attn_grid.png")
    print(f"saved to {out}/")


if __name__ == "__main__":
    main()
