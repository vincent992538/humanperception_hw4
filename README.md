# HW4: Human–Machine Attention Alignment

Compares human attention on SALICON (LSUN'17 release, val split) with explanations from an
ImageNet-supervised ViT-B/16 (`google/vit-base-patch16-224`): Grad-CAM and Attention Rollout.

## Setup

```bash
conda create -n hw4 python=3.11 -y && conda activate hw4
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Data

Links are from the official page https://www.salicon.net/challenge (LSUN'17 release).

```bash
mkdir -p data/raw data/salicon/fixations data/salicon/maps data/coco
gdown 1g8j-hTT-51IG1UFwP0xTGhLdgIUCW5e5 -O data/raw/salicon_images.zip           # images
gdown 1P-jeZXCsjoKO79OhFUgnj6FGcyvmLDPj -O data/raw/salicon_fixations_2017.zip   # fixations (.mat)
gdown 1PnO7szbdub1559LfjYHMy65EDC4VhJC8 -O data/raw/salicon_maps_2017.zip        # saliency maps (.png)
wget http://images.cocodataset.org/annotations/annotations_trainval2014.zip -O data/raw/coco_ann.zip

unzip -q data/raw/salicon_images.zip 'images/val/*' -d data/salicon
unzip -q data/raw/salicon_fixations_2017.zip 'val/*' -d data/salicon/fixations
unzip -q data/raw/salicon_maps_2017.zip 'val/*' -d data/salicon/maps
unzip -q -j data/raw/coco_ann.zip annotations/instances_val2014.json -d data/coco
```

Expected layout: `data/salicon/{images,fixations,maps}/val/` (5000 files each) and
`data/coco/instances_val2014.json`. The ViT weights download automatically from Hugging Face.

## Reproduce

```bash
python scripts/run_all.py         # 100 random val images (seed 0) -> outputs/main/      (~1-2 min on a GPU or Apple MPS)
python scripts/analysis.py        # report figures + statistics      -> outputs/figures/
python scripts/extra_analyses.py  # sigma / blur checks, person masks, clutter -> outputs/figures/extra_stats.csv
python scripts/occlusion.py       # occlusion test                   -> outputs/occlusion/
```

`run_all.py` gives identical scores on CUDA (RTX 3080) and Apple MPS (M1 Pro).

Where the numbers in the report come from:

| Report item | File |
|---|---|
| Table 1, Fig. 1, group / correctness tests | `outputs/figures/stats.csv`, `fig1_overview.pdf` |
| Fig. 2, Table 2 (cases) | `outputs/figures/fig2_cases.pdf`, `outputs/main/scores.csv`, `outputs/occlusion/occlusion.csv` |
| σ = 19 check, blur check, person masks, clutter, Spearman | `outputs/figures/extra_stats.csv` |
| Occlusion test | `outputs/occlusion/summary.csv`, `tests.csv` |

Exploratory scripts used during development:
`scripts/run_pilot.py` (5-image pilot) and `scripts/run_layer_cam.py` (per-layer maps on the pilot images).

## Method summary

| Step | Choice |
|---|---|
| Model input | whole image resized to 224×224 (no center crop), normalized to [-1, 1] |
| Grad-CAM | `encoder.layer[11].layernorm_before` (last point where patch tokens still reach CLS), target = predicted class logit; also the best ground-truth class |
| Attention Rollout | heads averaged, `0.5·A + 0.5·I`, rows renormalized, layers 1–12 multiplied, CLS row |
| Map processing | 14×14 map bilinearly upsampled to 640×480, min-max scaled; no extra blur (σ = 0) |
| Human reference | official SALICON map for CC; pooled fixations of all subjects for NSS / sAUC |
| Metrics | CC, NSS, shuffled AUC (negatives = fixations of the other 99 images), share of map energy inside COCO object masks |
| References | center Gaussian (σ = ¼ of each side); human split-half ceiling (subjects split in two, half A blurred with σ = 19 px predicts half B) |
| Correctness | hand-built ImageNet→COCO class map (`src/imagenet_coco_map.py`); images whose labels have no ImageNet counterpart are "n/a" |

σ = 19 px reproduces the official SALICON maps from pooled fixations (mean CC 0.9997 on the 100 images; `extra_stats.csv`).

## Layout

```
src/data.py               SALICON / COCO loading, split-half, object masks
src/explain.py            ViT wrapper: Grad-CAM (any layer), rollout (+ prefixes), single-layer attention
src/metrics.py            CC, NSS, sAUC, energy-in-mask, center-bias map
src/imagenet_coco_map.py  ImageNet-1k → COCO category map used for correctness
scripts/run_all.py        main experiment
scripts/analysis.py       report figures (fig1, fig2), supplementary figures, stats.csv
scripts/extra_analyses.py sigma / blur checks, person-mask energy, clutter, explanation agreement
scripts/occlusion.py      occlusion test (human / Grad-CAM / Rollout / center / random regions)
outputs/main/             per-image scores, per-layer scores, 14×14 maps, config
outputs/figures/          report figures, case-study candidates, statistics
outputs/occlusion/        occlusion results
```
