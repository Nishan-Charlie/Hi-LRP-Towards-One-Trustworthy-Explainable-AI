#!/usr/bin/env python
"""HiLRP against the strongest other method on the full sets (Reviewer 2.3: "report paired uncertainty
estimates for the localization improvement over the strongest listed competitor"). No new computation:
reads the per-image results of scripts/eval/scene_eval.py.

For every set (ImageNet-S, COCO val, VOC 2007), backbone and metric (SRG, RMA - area, Pointing), the
competitor is the baseline with the highest mean on that metric among the seven run on every set and
backbone (Grad-CAM, Grad-CAM++, SmoothGrad, Integrated Gradients, Input x Gradient, Saliency, AttnLRP).
Choosing it after seeing the means favours the competitor, so the test is conservative for HiLRP. Rows
are paired on (image index, explained group); the interval is a paired 95% bootstrap (2,000 resamples,
seed 0) over the images where both values are defined.

  python scripts/hilrp/strongest_competitor.py --results results/scene --out results/strongest.json \
      --tex strongest.tex
"""
import argparse
import glob
import json
import os

import numpy as np

SETS = {"imagenets_full": "ImageNet-S", "coco_val": "COCO val", "voc": "VOC 2007"}
FINAL = {"swin_base_patch4_window7_224": "hilrp_gamma-0.1", "pvt_v2_b2": "hilrp_gamma-0.1",
         "efficientvit_b2": "hilrp_attn-attnlrp_conv_gamma-0.02_gamma-0.1",
         "maxvit_small_tf_224": "hilrp_attn-attnlrp_gamma-0.1", "vit_base_patch16_224": "hilrp_gamma-0.1"}
NAME = {"swin_base_patch4_window7_224": "Swin-B", "pvt_v2_b2": "PVT-v2-b2", "efficientvit_b2": "EfficientViT-B2",
        "maxvit_small_tf_224": "MaxViT-S", "vit_base_patch16_224": "ViT-B/16"}
BASE = {"grad_cam": "Grad-CAM", "grad_cam_plus_plus": "Grad-CAM++", "smoothgrad": "SmoothGrad",
        "integrated_gradients": "IG", "input_x_gradient": "I$\\times$G", "saliency": "Saliency", "attnlrp": "AttnLRP"}
METRICS = {"srg": "SRG", "energy_excess": "RMA$-$area", "point": "Pointing"}


def load(prefix):
    """A result and its _partKofN shards, concatenated."""
    files = sorted(glob.glob(prefix + ".npz")) or sorted(glob.glob(prefix + "_part*of*.npz"))
    if not files:
        return None
    zs = [np.load(f) for f in files]
    keys = set.intersection(*[set(z.files) for z in zs])
    return {k: np.concatenate([z[k] for z in zs]) for k in keys if zs[0][k].ndim == 1}


def paired(h, g, metric, rng):
    kh = {(int(i), str(gr)): k for k, (i, gr) in enumerate(zip(h["index"], h["group"]))}
    kg = {(int(i), str(gr)): k for k, (i, gr) in enumerate(zip(g["index"], g["group"]))}
    common = sorted(set(kh) & set(kg))
    d = h[metric][[kh[c] for c in common]] - g[metric][[kg[c] for c in common]]
    d = d[~np.isnan(d)]
    b = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), int(len(d)), len(common)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/scene")
    ap.add_argument("--out", default="results/strongest.json")
    ap.add_argument("--tex", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    out = []
    for ds, ds_name in SETS.items():
        for model, tag in FINAL.items():
            h = load(os.path.join(a.results, f"{ds}__{model}__{tag}"))
            base = {m: load(os.path.join(a.results, f"{ds}__{model}__{m}")) for m in BASE}
            missing = [m for m, z in base.items() if z is None]
            if h is None or missing:
                raise SystemExit(f"{ds} {model}: missing {'HiLRP' if h is None else missing}")
            row = dict(set=ds_name, backbone=NAME[model], n=len(h["index"]))
            for metric in METRICS:
                means = {m: float(np.nanmean(z[metric])) for m, z in base.items()}
                best = max(means, key=means.get)
                d, lo, hi, n_def, n_pair = paired(h, base[best], metric, rng)
                row[metric] = dict(competitor=best, hilrp=float(np.nanmean(h[metric])), competitor_mean=means[best],
                                   diff=d, lo=lo, hi=hi, n_defined=n_def, n_paired=n_pair)
            out.append(row)
            print(f"{ds_name:10s} {NAME[model]:16s} " + "  ".join(
                f"{METRICS[k][:8]:8s} {row[k]['diff']:+.3f} [{row[k]['lo']:+.3f}, {row[k]['hi']:+.3f}] vs {row[k]['competitor']}"
                for k in METRICS), flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    if a.tex:
        rows = []
        for i, r in enumerate(out):
            if i and r["set"] != out[i - 1]["set"]:
                rows.append("\\midrule")
            cells = []
            for k in METRICS:
                c = r[k]
                star = "$^{*}$" if c["lo"] > 0 or c["hi"] < 0 else ""
                cells.append(f"${c['diff']:+.3f}${star} {BASE[c['competitor']]}")
            first = f"{r['set']}" if i == 0 or r["set"] != out[i - 1]["set"] else ""
            rows.append(f"{first} & {r['backbone']} & " + " & ".join(cells) + " \\\\")
        open(a.tex, "w", encoding="utf-8", newline="\n").write("\n".join(rows) + "\n")
        print("wrote", a.tex)


if __name__ == "__main__":
    main()
