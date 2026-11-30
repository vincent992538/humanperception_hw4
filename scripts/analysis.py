"""Figures and statistics for the report, from the outputs of run_all.py (no model needed).

Usage: python scripts/analysis.py [--run outputs/main] [--out outputs/figures]
Writes:
  fig1_overview.{png,pdf} report Fig. 1: CC / sAUC per image and sAUC by depth
  fig2_cases.{png,pdf}    report Fig. 2: the six case studies
  supp_overall.png        CC / NSS / sAUC distributions per method with reference lines
  supp_groups.png         sAUC by image content (person) and model correctness
  supp_depth.png          CC / sAUC vs. layer for the three attention readouts (mean, 95% CI)
  candidates_*.png        lowest-alignment images per method, for picking case studies
  stats.csv               every test reported in the text
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import data  # noqa: E402
from src.explain import to_image_space  # noqa: E402

# Reference palette (dataviz skill), categorical slots in fixed order per entity.
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLOR = {"gradcam": "#257de0", "gradcam_gt": "#f47230", "rollout": "#00b894", "raw_attn": "#f2a600",
         "center": "#9c9c9c", "human_half": "#474747"}
LABEL = {"gradcam": "Grad-CAM\n(pred. class)", "gradcam_gt": "Grad-CAM\n(GT class)",
         "rollout": "Attention\nRollout", "center": "Center\nbaseline", "human_half": "Human\nsplit-half",
         "raw_attn": "Single-layer CLS attention"}
METRIC = {"cc": "CC", "nss": "NSS", "sauc": "sAUC"}
CHANCE = {"cc": 0.0, "nss": 0.0, "sauc": 0.5}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "text.color": INK,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150,
})


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, x.size), replace=True).mean(1)
    return x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj


def fig_overall(d, out):
    methods = ["gradcam", "gradcam_gt", "rollout", "center", "human_half"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    rng = np.random.default_rng(0)
    for ax, k in zip(axes, ["cc", "nss", "sauc"]):
        for i, m in enumerate(methods):
            v = d[f"{k}_{m}"].dropna().values
            ax.scatter(i + rng.uniform(-0.18, 0.18, v.size), v, s=9, color=COLOR[m], alpha=0.35, lw=0)
            mean, lo, hi = boot_ci(v)
            ax.errorbar(i, mean, yerr=[[mean - lo], [hi - mean]], fmt="o", ms=6, color=INK,
                        mfc=COLOR[m], mec="white", mew=1.2, elinewidth=1.6, capsize=0, zorder=3)
            ax.annotate(f"{mean:.2f}", (i + 0.25, mean), fontsize=8, color=INK, va="center")
        ax.axhline(CHANCE[k], color=AXIS, lw=1, ls="--", zorder=1)
        ax.set_xticks(range(len(methods)), [LABEL[m] for m in methods], fontsize=7.5)
        ax.set_title(METRIC[k], loc="left", fontweight="bold")
        ax.grid(axis="x", visible=False)
    axes[2].annotate("chance", (4.45, 0.5), fontsize=7, color=INK2, va="bottom", ha="right")
    fig.suptitle(f"Human-model alignment on {len(d)} SALICON val images  (dots = images; marker = mean, bar = 95% bootstrap CI)",
                 x=0.01, ha="left", fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(out / "supp_overall.png", dpi=200)
    plt.close(fig)


def fig_groups(d, out):
    groups = [("has_person", {True: "person present", False: "no person"}),
              ("top5_correct", {True: "top-5 correct", False: "top-5 wrong"})]
    methods = ["gradcam", "rollout"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, (col, names) in zip(axes, groups):
        sub = d[d[col].isin([True, False])]
        for gi, (val, name) in enumerate(names.items()):
            g = sub[sub[col] == val]
            for mi, m in enumerate(methods):
                x = gi + (mi - 0.5) * 0.32
                mean, lo, hi = boot_ci(g[f"sauc_{m}"])
                ax.errorbar(x, mean, yerr=[[mean - lo], [hi - mean]], fmt="o", ms=7, color=INK,
                            mfc=COLOR[m], mec="white", mew=1.2, elinewidth=1.6, capsize=0,
                            label=LABEL[m].replace("\n", " ") if gi == 0 else None)
                ax.annotate(f"{mean:.2f}", (x + 0.05, mean), fontsize=8, va="center")
            ax.annotate(f"n={len(g)}", (gi, 0.405), ha="center", fontsize=7.5, color=INK2)
        ax.axhline(0.5, color=AXIS, lw=1, ls="--")
        ax.set_xticks([0, 1], list(names.values()))
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0.4, 0.8)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("sAUC (0.5 = chance)")
    axes[0].set_title("By image content", loc="left", fontweight="bold")
    axes[1].set_title("By model correctness", loc="left", fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "supp_groups.png", dpi=200)
    plt.close(fig)


def fig_depth(layers, d, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    names = {"gradcam": "Grad-CAM at layer L", "rollout": "Rollout over layers 1..L",
             "raw_attn": "CLS attention of layer L only"}
    for ax, k in zip(axes, ["cc", "sauc"]):
        for m, name in names.items():
            sub = layers[layers.method == m]
            stats = np.array([boot_ci(sub[sub.layer == l][k]) for l in range(1, 13)])
            ax.fill_between(range(1, 13), stats[:, 1], stats[:, 2], color=COLOR[m], alpha=0.18, lw=0)
            ax.plot(range(1, 13), stats[:, 0], color=COLOR[m], lw=2, marker="o", ms=4, label=name)
        for ref, ls in [("center", ":"), ("human_half", "--")]:
            v = d[f"{k}_{ref}"].mean()
            ax.axhline(v, color=COLOR[ref], lw=1, ls=ls)
            ax.annotate(LABEL[ref].replace("\n", " "), (12.3, v), xytext=(0, 2), textcoords="offset points",
                        fontsize=7, color=INK2, va="bottom")
        ax.set_xticks(range(1, 13))
        ax.set_xlim(0.6, 14.8)
        ax.set_xlabel("layer L")
        ax.set_title(METRIC[k], loc="left", fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8)
    fig.suptitle("Alignment by depth (mean, shaded = 95% bootstrap CI over images)", x=0.01, ha="left",
                 fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "supp_depth.png", dpi=200)
    plt.close(fig)


def case_grid(d, maps, ids, rows, path, title):
    idx = {i: n for n, i in enumerate(ids)}
    fig, axes = plt.subplots(len(rows), 4, figsize=(12, 2.95 * len(rows)))
    axes = np.atleast_2d(axes)
    for ax_row, (_, r) in zip(axes, rows.iterrows()):
        n = idx[r.image]
        img = data.load_image(r.image)
        human = data.load_human_map(r.image)
        cam = to_image_space(maps["gradcam_by_layer"][n, 11], human.shape)
        roll = to_image_space(maps["rollout_by_layer"][n, 11], human.shape)
        mark = {True: "✓", False: "✗"}
        ax_row[0].imshow(img)
        ax_row[0].set_title(f"{r.image[-6:]}  pred: {r.pred} ({r.pred_prob:.0%})  "
                            f"top-1 {mark.get(r.top1_correct, '?')} top-5 {mark.get(r.top5_correct, '?')}\n"
                            f"GT: {r.gt_labels[:60]}", fontsize=7)
        for ax, m, title_ in [(ax_row[1], human, "Human (SALICON)"),
                              (ax_row[2], cam, f"Grad-CAM  CC={r.cc_gradcam:.2f}  sAUC={r.sauc_gradcam:.2f}"),
                              (ax_row[3], roll, f"Rollout  CC={r.cc_rollout:.2f}  sAUC={r.sauc_rollout:.2f}")]:
            ax.imshow(img)
            ax.imshow(m, cmap="magma", alpha=0.6)
            ax.set_title(title_, fontsize=7.5)
        for ax in ax_row:
            ax.axis("off")
    fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.1 / len(rows)), h_pad=1.6)
    fig.savefig(path, dpi=110)
    plt.close(fig)


SHORT = {"gradcam": "Grad-\nCAM\npred.", "gradcam_gt": "Grad-\nCAM\nGT", "rollout": "Roll-\nout",
         "center": "Center", "human_half": "Human\nsplit-\nhalf"}


def fig_report_overview(d, layers, out):
    """Report Fig. 1: CC and sAUC per image, plus sAUC by depth."""
    methods = ["gradcam", "gradcam_gt", "rollout", "center", "human_half"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    rng = np.random.default_rng(0)
    for ax, k in zip(axes[:2], ["cc", "sauc"]):
        for i, m in enumerate(methods):
            v = d[f"{k}_{m}"].dropna().values
            ax.scatter(i + rng.uniform(-0.2, 0.2, v.size), v, s=4, color=COLOR[m], alpha=0.4, lw=0)
            mean, lo, hi = boot_ci(v)
            ax.errorbar(i, mean, yerr=[[mean - lo], [hi - mean]], fmt="o", ms=4.5, color=INK,
                        mfc=COLOR[m], mec="white", mew=0.8, elinewidth=1.3, capsize=0, zorder=3)
            ax.annotate(f"{mean:.2f}", (i + 0.24, mean), fontsize=6.5, color=INK, va="center")
        ax.axhline(CHANCE[k], color=AXIS, lw=0.8, ls="--", zorder=1)
        ax.set_xticks(range(len(methods)), [SHORT[m] for m in methods], fontsize=6)
        ax.tick_params(axis="y", labelsize=6.5)
        ax.set_title(f"({'ab'[k == 'sauc']}) {METRIC[k]} per image", loc="left", fontsize=8, fontweight="bold")
        ax.grid(axis="x", visible=False)
    ax = axes[2]
    names = {"gradcam": "Grad-CAM at layer L", "rollout": "Rollout, layers 1..L",
             "raw_attn": "CLS attention, layer L"}
    for m, name in names.items():
        sub = layers[layers.method == m]
        st = np.array([boot_ci(sub[sub.layer == l]["sauc"]) for l in range(1, 13)])
        ax.fill_between(range(1, 13), st[:, 1], st[:, 2], color=COLOR[m], alpha=0.18, lw=0)
        ax.plot(range(1, 13), st[:, 0], color=COLOR[m], lw=1.4, marker="o", ms=2.5, label=name)
    ax.axhline(d["sauc_human_half"].mean(), color=COLOR["human_half"], lw=0.8, ls="--")
    ax.annotate("human split-half", (1, d["sauc_human_half"].mean()), xytext=(0, 1.5),
                textcoords="offset points", fontsize=6, color=INK2, va="bottom")
    ax.axhline(0.5, color=AXIS, lw=0.8, ls="--")
    ax.set_xticks(range(1, 13))
    ax.tick_params(labelsize=6.5)
    ax.set_xlabel("layer L", fontsize=7)
    ax.set_ylim(0.44, 0.82)
    ax.legend(fontsize=6, loc="center right", bbox_to_anchor=(1.0, 0.36), handlelength=1.4)
    ax.set_title("(c) sAUC by depth", loc="left", fontsize=8, fontweight="bold")
    fig.tight_layout(w_pad=0.8)
    fig.savefig(out / "fig1_overview.png", dpi=300)
    fig.savefig(out / "fig1_overview.pdf")
    plt.close(fig)


def fig_report_cases(d, maps, ids, cases, out):
    """Report Fig. 2: input, human map and three model maps for each case, CC in each panel."""
    idx = {i: n for n, i in enumerate(ids)}
    cols = ["Input image", "Human (SALICON)", "Grad-CAM, predicted class", "Grad-CAM, GT class",
            "Attention Rollout"]
    fig, axes = plt.subplots(len(cases), 5, figsize=(7.2, 1.13 * len(cases) + 0.2))
    for ci, (ax_row, c) in enumerate(zip(axes, cases)):
        r = d[d.image.str.endswith(c)].iloc[0]
        n = idx[r.image]
        img = data.load_image(r.image)
        human = data.load_human_map(r.image)
        panels = [(None, None), (human, None),
                  (to_image_space(maps["gradcam_by_layer"][n, 11], human.shape), r.cc_gradcam),
                  (to_image_space(maps["gradcam_gt"][n], human.shape), r.cc_gradcam_gt),
                  (to_image_space(maps["rollout_by_layer"][n, 11], human.shape), r.cc_rollout)]
        for j, (ax, (m, ccv)) in enumerate(zip(ax_row, panels)):
            ax.imshow(img)
            if m is not None:
                ax.imshow(np.zeros_like(m), cmap="gray", alpha=0.35, vmin=0, vmax=1)
                ax.imshow(m, cmap="inferno", alpha=0.62, vmin=0, vmax=1)
            if ccv is not None:
                ax.text(0.03, 0.04, f"CC {ccv:+.2f}", transform=ax.transAxes, fontsize=6, color="white",
                        bbox=dict(boxstyle="square,pad=0.15", fc="black", ec="none", alpha=0.7))
            if j == 3:
                ax.text(0.97, 0.96, r.gt_target, transform=ax.transAxes, fontsize=5.5, color="white",
                        ha="right", va="top",
                        bbox=dict(boxstyle="square,pad=0.15", fc="black", ec="none", alpha=0.7))
            if j == 2:
                ax.text(0.97, 0.96, r.pred, transform=ax.transAxes, fontsize=5.5, color="white",
                        ha="right", va="top",
                        bbox=dict(boxstyle="square,pad=0.15", fc="black", ec="none", alpha=0.7))
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if ci == 0:
                ax.set_title(cols[j], fontsize=7)
        ax_row[0].set_ylabel(f"C{ci + 1}", fontsize=8, fontweight="bold", rotation=0, labelpad=9, va="center")
    fig.subplots_adjust(left=0.04, right=0.995, top=0.96, bottom=0.005, wspace=0.03, hspace=0.05)
    fig.savefig(out / "fig2_cases.png", dpi=300)
    fig.savefig(out / "fig2_cases.pdf", dpi=200)
    plt.close(fig)


def run_stats(d, layers):
    rows = []

    def paired(a, b, metric):
        x, y = d[f"{metric}_{a}"], d[f"{metric}_{b}"]
        ok = x.notna() & y.notna()
        rows.append({"family": "paired", "test": "Wilcoxon signed-rank", "metric": metric,
                     "comparison": f"{a} vs {b}", "n": int(ok.sum()),
                     "mean_a": x[ok].mean(), "mean_b": y[ok].mean(), "p": wilcoxon(x[ok], y[ok]).pvalue})

    for metric in ["cc", "nss", "sauc"]:
        for a, b in [("rollout", "center"), ("gradcam", "center"), ("rollout", "gradcam"),
                     ("gradcam_gt", "gradcam")]:
            paired(a, b, metric)

    for col, (ga, gb) in [("has_person", (True, False)), ("top5_correct", (True, False))]:
        for metric in ["sauc", "cc", "obj_energy"]:
            for m in ["gradcam", "rollout"]:
                x = d[d[col] == ga][f"{metric}_{m}"].dropna()
                y = d[d[col] == gb][f"{metric}_{m}"].dropna()
                rows.append({"family": "group", "test": "Mann-Whitney U", "metric": metric,
                             "comparison": f"{m}: {col}={ga} vs {gb}", "n": f"{len(x)} / {len(y)}",
                             "mean_a": x.mean(), "mean_b": y.mean(),
                             "p": mannwhitneyu(x, y).pvalue})

    for m in ["gradcam", "gradcam_gt", "rollout"]:
        x = d[f"obj_energy_{m}"].dropna()
        y = d.loc[x.index, "object_area"]
        rows.append({"family": "paired", "test": "Wilcoxon signed-rank", "metric": "obj_energy",
                     "comparison": f"{m} energy-in-objects vs object area (chance)", "n": len(x),
                     "mean_a": x.mean(), "mean_b": y.mean(), "p": wilcoxon(x, y).pvalue})

    s = pd.DataFrame(rows)
    s["p_holm"] = np.nan
    for fam, g in s.groupby("family"):
        s.loc[g.index, "p_holm"] = holm(g["p"].values)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/main")
    ap.add_argument("--out", default="outputs/figures")
    ap.add_argument("--n-candidates", type=int, default=10)
    args = ap.parse_args()

    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(run / "scores.csv")
    for c in ["top1_correct", "top5_correct"]:
        d[c] = d[c].map({True: True, False: False, "True": True, "False": False})
    layers = pd.read_csv(run / "layer_scores.csv")
    z = np.load(run / "maps.npz", allow_pickle=False)
    maps, ids = {k: z[k] for k in z.files if k != "ids"}, list(z["ids"])

    fig_report_overview(d, layers, out)          # report Fig. 1
    fig_overall(d, out)                          # supplementary: CC / NSS / sAUC distributions
    fig_groups(d, out)                           # supplementary: sAUC by content / correctness
    fig_depth(layers, d, out)                    # supplementary: CC and sAUC by depth

    # Case studies. Candidates are the ten lowest-CC images per method (candidates_*.png,
    # 18 unique images); we inspected them and hand-picked six with distinct failure types,
    # at most one per predicted class.
    cases = ["364745", "483446", "496081", "205435", "035326", "527961"]
    fig_report_cases(d, maps, ids, cases, out)   # report Fig. 2

    k = args.n_candidates
    case_grid(d, maps, ids, d.nsmallest(k, "cc_gradcam"), out / "candidates_gradcam.png",
              f"Lowest Grad-CAM CC ({k} images)")
    case_grid(d, maps, ids, d.nsmallest(k, "cc_rollout"), out / "candidates_rollout.png",
              f"Lowest Rollout CC ({k} images)")

    s = run_stats(d, layers)
    s.to_csv(out / "stats.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(s.assign(mean_a=s.mean_a.round(3), mean_b=s.mean_b.round(3),
                       p=s.p.map("{:.2g}".format), p_holm=s.p_holm.map("{:.2g}".format)).to_string(index=False))
    print(f"\nsaved to {out}/")


if __name__ == "__main__":
    main()
