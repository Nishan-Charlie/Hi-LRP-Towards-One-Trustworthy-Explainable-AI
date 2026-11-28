#!/usr/bin/env python
"""Qualitative comparison grids for the revision (R1.2: diverse scenes, failure cases).

Rows are images, chosen by a fixed rule with a fixed seed, never by hand:
  --rule small     the target object covers < 5% of the image
  --rule multi     2+ annotated classes in the image (COCO / VOC)
  --rule random    any image
Columns: the input with the target's ground-truth outline, then HiLRP, Grad-CAM
and Integrated Gradients, each with its RMA - area and whether its peak lands
on the object. The target is chosen as in scene_eval.py (the highest logit
among the classes present).

The baselines run BEFORE HiLRP in the same process: HiLRP's rules are
class-level patches, and once installed they would change the gradients the
baselines use.

    python scripts/eval/qualitative_grid.py --dataset coco_val --model swin_base_patch4_window7_224 \
        --rule small --n 8 --out figures/qual_coco_swin_small.png
"""
import argparse
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.eval.scene_eval import (IM_MEAN, IM_STD, build_method, groups_of, iter_records,  # noqa: E402
                                     score, shard_paths)

METHODS = ("hilrp", "grad_cam", "integrated_gradients")
LABELS = {"hilrp": "HiLRP", "grad_cam": "Grad-CAM", "integrated_gradients": "Integrated Gradients"}


def class_name(idx):
    try:
        from timm.data import ImageNetInfo
        return ImageNetInfo().index_to_description(idx).split(",")[0]
    except Exception:                        # older timm: fall back to the index
        return f"class {idx}"


def pick(dataset, rule, n, seed, data=None):
    pool = []
    for k, rec in iter_records(shard_paths(dataset, data), 0, 1, 0):
        groups, other = groups_of(rec)
        if rule == "multi" and len(groups) < 2:
            continue
        if rule == "small" and not any(0 < g[2].mean() < 0.05 for g in groups):
            continue
        pool.append(rec)
    random.Random(seed).shuffle(pool)
    return pool[:n], len(pool)


def overlay(ax, img, pmap, signed):
    gray = img.mean(-1, keepdims=True).repeat(3, -1) * 0.6 + 0.2
    ax.imshow(gray)
    if signed:
        lim = np.percentile(np.abs(pmap), 99.5) + 1e-12
        ax.imshow(np.clip(pmap / lim, -1, 1), cmap="bwr", vmin=-1, vmax=1, alpha=0.75)
    else:
        v = np.clip(pmap / (np.percentile(pmap, 99.5) + 1e-12), 0, 1)
        ax.imshow(v, cmap="inferno", alpha=0.6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--rule", default="small", choices=("small", "multi", "random"))
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from xai_bench.registry import MODELS
    import xai_bench.models  # noqa: F401
    from xai_bench.models.timm_models import InputStatsAdapter

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mw = MODELS.get(a.model)()
    mw.model.eval().to(dev)
    inner, adapter = mw.model, None
    if isinstance(inner, InputStatsAdapter):
        adapter, inner = inner, inner.model
    recs, pool = pick(a.dataset, a.rule, a.n, a.seed, a.data)
    print(f"{len(recs)} of {pool} images matching rule '{a.rule}'")

    items = []
    for rec in recs:
        img = rec["image"].float() / 255
        x = ((img[None] - IM_MEAN) / IM_STD).to(dev)
        groups, other = groups_of(rec)
        ids = sorted({i for g in groups for i in g[1]})
        with torch.no_grad():
            logits = mw.model(x)[0]
        t = ids[int(logits[ids].argmax())]
        name, _, region, _ = next(g for g in groups if t in g[1])
        others = np.zeros_like(region)
        for g in groups:
            if t not in g[1]:
                others |= g[2]
        items.append(dict(img=img.permute(1, 2, 0).numpy(), x=x, t=t, name=name, region=region, others=others,
                          correct=int(logits.argmax()) == t or t in logits.topk(1).indices.tolist(), maps={}))

    for m in ("grad_cam", "integrated_gradients", "hilrp"):          # HiLRP last (class-level patches)
        fn = build_method(m, mw, inner, adapter)
        for it in items:
            it["maps"][m] = np.nan_to_num(np.asarray(fn(it["x"], it["t"])[0], dtype=np.float64))

    fig, axes = plt.subplots(len(items), 1 + len(METHODS), figsize=(3.0 * (1 + len(METHODS)), 3.0 * len(items)))
    axes = np.atleast_2d(axes)
    for r, it in enumerate(items):
        ax = axes[r, 0]
        ax.imshow(it["img"])
        ax.contour(it["region"], levels=[0.5], colors="lime", linewidths=1.2)
        if it["others"].any():
            ax.contour(it["others"], levels=[0.5], colors="cyan", linewidths=0.8, linestyles="dashed")
        ax.set_title(f"{class_name(it['t'])}  (area {it['region'].mean():.1%})", fontsize=8)
        for c, m in enumerate(METHODS, start=1):
            pm = it["maps"][m]
            s = score(pm, it["region"], it["others"] if it["others"].any() else np.zeros_like(it["region"]))
            ax = axes[r, c]
            overlay(ax, it["img"], pm, signed=(m != "grad_cam"))
            ax.contour(it["region"], levels=[0.5], colors="lime", linewidths=0.8)
            py, px = np.unravel_index(np.argmax(pm), pm.shape)
            ax.plot(px, py, marker="x", color="yellow" if s["point"] else "red", ms=9, mew=2)
            ax.set_title(f"{LABELS[m]}  RMA-a {s['energy_excess']:+.2f}  {'hit' if s['point'] else 'miss'}", fontsize=8)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"{a.dataset} / {a.model} / rule: {a.rule} (seed {a.seed}; green = target, cyan dashed = other objects; "
                 f"x = map peak, yellow hit / red miss)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=110)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
