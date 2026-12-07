#!/usr/bin/env python
"""Collect the numbers of the Supplementary Material into results/supp_numbers.json (run from the repo root)."""
import csv
import glob
import json
import os

import numpy as np

R = "results"
OUT = {}
RNG = np.random.default_rng(0)


def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    b = x[RNG.integers(0, len(x), (2000, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), int(len(x))]


# E1 / E2 relevance budget: median share of the logit per category
bud = {}
for f in sorted(glob.glob(f"{R}/budget/budget__*.npz")):
    z = np.load(f)
    cols, M = list(z["cols"]), z["values"]
    ok = np.abs(M[:, 0]) >= 1e-6
    fr = M[ok] / M[ok, :1]
    cat = {}
    for j, c in enumerate(cols[1:], start=1):
        key = c if j < 3 else "|".join(c.split("|")[:2])
        cat[key] = cat.get(key, 0) + fr[:, j]
    bud[os.path.basename(f)[8:-4]] = {k: [float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75))]
                                      for k, v in cat.items()} | {"n": int(ok.sum())}
OUT["budget"] = bud

# E6 Grad-CAM target layer
gl = {}
for f in sorted(glob.glob(f"{R}/gradcam_layers/gradcam_layers__*.npz")):
    z = np.load(f)
    layers = sorted({k.split("|")[0] for k in z.files}, key=lambda k: list(z.files).index(k + "|point"))
    gl[os.path.basename(f)[16:-4]] = {L: {m: float(np.nanmean(z[f"{L}|{m}"])) for m in ("point", "rma", "rra", "blank", "gnorm")}
                                      for L in layers}
OUT["gradcam_layers"] = gl

# E4 Shapley: every configuration scored against the references, and the baselines
sh = {}
for f in sorted(glob.glob(f"{R}/subset1000/shapley__*.npz")):
    _, m, tag = os.path.basename(f)[:-4].split("__")
    z = np.load(f)
    sh.setdefault(m, {})[tag] = ci(z["rho"])
    for k in ("saliency", "ig", "smoothgrad", "grad_cam"):
        sh[m][k] = ci(z["rho_" + k])
OUT["shapley"] = sh
FINAL = {"swin_tiny_patch4_window7_224": "hilrp_gamma-0.1", "swin_base_patch4_window7_224": "hilrp_gamma-0.1",
         "pvt_v2_b2": "hilrp_gamma-0.1", "maxvit_small_tf_224": "hilrp_attn-attnlrp_gamma-0.1",
         "efficientvit_b2": "hilrp_attn-attnlrp_conv_gamma-0.02_gamma-0.1"}
paired = {}
for m, tag in FINAL.items():                     # every configuration and baseline minus HiLRP, paired per image
    f0 = f"{R}/subset1000/shapley__{m}__{tag}.npz"
    if not os.path.exists(f0):
        continue
    z0 = np.load(f0)
    h = z0["rho"]
    paired[m] = {k: ci(z0["rho_" + k] - h) for k in ("saliency", "ig", "smoothgrad", "grad_cam")}
    for f in sorted(glob.glob(f"{R}/subset1000/shapley__{m}__*.npz")):
        t2 = os.path.basename(f)[:-4].split("__")[2]
        if t2 != tag:
            paired[m][t2] = ci(np.load(f)["rho"] - h)
OUT["shapley_paired_minus_hilrp"] = paired
conv = {}
for f in sorted(glob.glob(f"{R}/shapley1000/*.npz")):
    z = np.load(f)
    s, e = z["shap"], z["mc_std"]
    rel = [np.nanmean(e[i][~np.isnan(e[i])]) / (np.nanstd(s[i][~np.isnan(s[i])]) + 1e-12) for i in range(len(s))]
    conv[os.path.basename(f)[:-4]] = {"median_rel_mc_error": float(np.nanmedian(rel)),
                                      "regions_median": float(np.median([np.sum(~np.isnan(r)) for r in s]))}
OUT["shapley_convergence"] = conv

# E5 subgroups
if os.path.exists(f"{R}/subgroups.csv"):
    OUT["subgroups"] = list(csv.DictReader(open(f"{R}/subgroups.csv")))

# randomization sanity check, Q/K share (when present)
OUT["randomization"] = {os.path.basename(f)[6:-4]: {k: [float(np.nanmedian(np.load(f)[k])), float(np.nanmean(np.load(f)[k]))]
                                                    for k in ("rho_abs", "rho_signed", "top5")}
                        for f in sorted(glob.glob(f"{R}/randomization/rand__*.npz"))}
qk = {}
for f in sorted(glob.glob(f"{R}/qk_share/qk__*.npz")):
    z = np.load(f)
    A = np.abs(z["R"])
    share = (A[..., 0] + A[..., 1]) / np.maximum(A.sum(-1), 1e-12)
    qk[os.path.basename(f)[4:-4]] = {"share_median": float(np.nanmedian(np.nanmean(share, 1))),
                                     "per_layer": [float(v) for v in np.nanmedian(share, 0)]}
OUT["qk_share"] = qk

# pretraining study
if os.path.exists(f"{R}/rq2_pretraining/summary.csv"):
    OUT["pretraining"] = list(csv.DictReader(open(f"{R}/rq2_pretraining/summary.csv")))

# checkpoints
try:
    import timm
    tags = {}
    for m in ["resnet50", "convnext_base", "vit_base_patch16_224", "deit_base_patch16_224", "swin_base_patch4_window7_224",
              "swin_tiny_patch4_window7_224", "pvt_v2_b2", "mobilevitv2_100", "mobilevit_s", "efficientvit_b1",
              "efficientvit_b2", "maxvit_small_tf_224"]:
        cfg = timm.models.get_pretrained_cfg(m)
        tags[m] = getattr(cfg, "hf_hub_id", None) or m
    OUT["timm_tags"] = tags
except Exception as exc:                                 # noqa: BLE001
    OUT["timm_tags"] = str(exc)
json.dump(OUT, open(f"{R}/supp_numbers.json", "w"), indent=1)
print("wrote", f"{R}/supp_numbers.json", {k: len(v) if hasattr(v, "__len__") else v for k, v in OUT.items()})
