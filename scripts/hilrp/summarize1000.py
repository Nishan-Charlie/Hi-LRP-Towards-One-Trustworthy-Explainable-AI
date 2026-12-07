#!/usr/bin/env python
"""Numbers for the paper from the 1,000-image runs (benchmark grid, Faithfulness Correlation, conservation
table, Shapley agreement, layer-wise trace, scale sweep, ADE20K, pretraining).

  python scripts/hilrp/summarize1000.py                 print everything
  python scripts/hilrp/summarize1000.py --json out.json also write the numbers as JSON

Conventions: pointing scores the argmax against the ImageNet-S pixel mask; an image on which a method returned
no usable map counts as a miss. Intervals are 95% bootstrap intervals over images (paired where two methods
are compared), 2,000 resamples, seed 0.
"""
import argparse
import glob
import json
import os

import numpy as np

R = "results"
BACKBONES = ["resnet50", "convnext_base", "vit_base_patch16_224", "deit_base_patch16_224",
             "swin_base_patch4_window7_224", "pvt_v2_b2", "mobilevitv2_100", "efficientvit_b1",
             "efficientvit_b2", "maxvit_small_tf_224"]
VIT = BACKBONES[2:]
METHODS = ["grad_cam", "grad_cam_plus_plus", "attention_rollout", "attention_gradient", "saliency",
           "input_x_gradient", "integrated_gradients", "smoothgrad", "vargrad", "gradient_shap", "occlusion",
           "rise", "lime", "attnlrp", "hilrp"]
FINAL = {"efficientvit_b1": "attn-attnlrp_conv_gamma-0.02_gamma-0.1",
         "efficientvit_b2": "attn-attnlrp_conv_gamma-0.02_gamma-0.1",
         "maxvit_small_tf_224": "attn-attnlrp_gamma-0.1"}
RNG = np.random.default_rng(0)


def final_tag(m):
    return "hilrp_" + FINAL.get(m, "gamma-0.1")


def boot(x, y=None, n=2000):
    """Mean (of x, or of x - y paired) and its 95% bootstrap interval, ignoring NaN pairs."""
    d = np.asarray(x, float) if y is None else np.asarray(x, float) - np.asarray(y, float)
    d = d[~np.isnan(d)]
    idx = RNG.integers(0, len(d), (n, len(d)))
    b = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), len(d)


def grid():
    out = {}
    for m in BACKBONES:
        for meth in METHODS:
            f = os.path.join(R, "grid1000", f"grid__{m}__{final_tag(m) if meth == 'hilrp' else meth}.npz")
            if not os.path.exists(f):
                continue
            z = np.load(f)
            ok = z["defined"].astype(bool)
            pt = np.where(ok, z["point"], 0.0)
            box = np.where(ok, z["point_box"], 0.0)
            fc = np.where(ok, z["fc"], np.nan)
            out[(m, meth)] = dict(n=len(pt), point=float(pt.mean()), point_box=float(box.mean()),
                                  undefined=int((~ok).sum()), fc_mean=float(np.nanmean(fc)),
                                  fc_sd=float(np.nanstd(fc)), fc_n=int((~np.isnan(fc)).sum()))
    return out


def conservation():
    out = {}
    for m in ["swin_base_patch4_window7_224", "pvt_v2_b2", "efficientvit_b1", "efficientvit_b2",
              "maxvit_small_tf_224"]:
        for tag in ("naive_gamma-0.25", "naive_gamma-0.1", final_tag(m)):
            f = os.path.join(R, "subset1000", f"subset__{m}__{tag}.npz")
            if os.path.exists(f):
                z = np.load(f)
                out[(m, tag)] = dict(n=len(z["hit_pred"]), point=float(np.nanmean(z["hit_pred"])),
                                     deep=float(np.nanmean(z["deep"])), pixel=float(np.nanmean(z["pixel"])),
                                     deep_med=float(np.nanmedian(z["deep"])),
                                     pixel_med=float(np.nanmedian(z["pixel"])))
    return out


def shapley():
    out = {}
    for f in sorted(glob.glob(os.path.join(R, "subset1000", "shapley__*.npz"))):
        _, m, tag = os.path.basename(f)[:-4].split("__")
        z = np.load(f)
        row = {"rho": boot(z["rho"])}
        for k in ("saliency", "ig", "smoothgrad", "grad_cam"):
            row[k] = boot(z["rho_" + k])
            row["minus_" + k] = boot(z["rho"], z["rho_" + k])
        out[(m, tag)] = row
    return out


def trace():
    out = {}
    for f in sorted(glob.glob(os.path.join(R, "constrace", "*.json"))):
        j = json.load(open(f))
        s = np.array(j["stage_ratios"], float)
        px = np.array(j["pixel_ratio"], float)
        ok = np.abs(np.array(j["logit"], float)) >= 1e-6
        out[os.path.basename(f)[:-5]] = dict(
            n=int(ok.sum()), stages=j["stage_names"],
            stage_med=[float(v) for v in np.nanmedian(s[ok], 0)],
            pixel_med=float(np.nanmedian(px[ok])), pixel_q=[float(v) for v in np.nanpercentile(px[ok], [25, 75])])
    return out


def sweep():
    out = {}
    for f in sorted(glob.glob(os.path.join(R, "scene_sweep300", "scale_sweep__*.npz"))):
        _, m, meth = os.path.basename(f)[:-4].split("__")
        z = np.load(f)
        out[(m, meth.split("_")[0] if meth.startswith("hilrp") else meth)] = {
            float(s): dict(n=int((z["scale"] == s).sum()), point=float(np.nanmean(z["point"][z["scale"] == s])),
                           srg=float(np.nanmean(z["srg"][z["scale"] == s])))
            for s in np.unique(z["scale"])}
    return out


def ade():
    out = {}
    for f in sorted(glob.glob(os.path.join(R, "seg_void", "ade20k__*.npz"))):
        z = np.load(f)
        rma = z["energy_excess_valid"] if "energy_excess_valid" in z.files else z["energy_excess"]
        out[os.path.basename(f)[:-4].split("__")[2]] = dict(
            n=len(z["srg"]), srg=boot(z["srg"]), rma_area=boot(rma), point_valid=boot(z["point_valid"]),
            point=boot(z["point"]), peak_on_void=float(np.nanmean(z["peak_on_void"])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    g = grid()
    print("== Benchmark grid: pointing (mask; undefined = miss) | box | undefined | n")
    for meth in METHODS:
        cells = [g.get((m, meth)) for m in BACKBONES]
        print(f"{meth:22s}" + " ".join(f"{c['point']:.2f}" if c else "  - " for c in cells)
              + "   n=" + ",".join(str(c["n"]) for c in cells if c)
              + "   undef=" + ",".join(str(c["undefined"]) for c in cells if c and c["undefined"]))
    for meth in METHODS:
        v = [g[(m, meth)]["point"] for m in VIT if (m, meth) in g]
        if len(v) == len(VIT):
            print(f"  mean over the 8 ViT columns, {meth}: {np.mean(v):.3f}")
    fcs = [(k, c["fc_mean"], c["fc_sd"]) for k, c in g.items() if c["fc_n"] > 1]
    means = np.array([x[1] for x in fcs])
    print(f"== Faithfulness Correlation: {len(fcs)} cells, means in [{means.min():+.3f}, {means.max():+.3f}], "
          f"median per-cell per-image sd {np.median([x[2] for x in fcs]):.3f}")
    print("== Conservation (pointing / patch-embedding sum / pixel sum, means; medians in brackets)")
    cons = conservation()
    for (m, tag), c in cons.items():
        print(f"  {m:30s} {tag:42s} n={c['n']} {c['point']:.2f} / {c['deep']:.2f} / {c['pixel']:.2f}"
              f"   [{c['deep_med']:.2f} / {c['pixel_med']:.2f}]")
    print("== Shapley agreement: mean rho [95% CI]; HiLRP minus baseline, paired")
    sh = shapley()
    for (m, tag), r in sh.items():
        print(f"  {m} {tag}: rho {r['rho'][0]:.3f} [{r['rho'][1]:.3f}, {r['rho'][2]:.3f}] n={r['rho'][3]}; "
              + "; ".join(f"{k} {r[k][0]:.3f} (diff {r['minus_' + k][0]:+.3f} [{r['minus_' + k][1]:+.3f}, "
                          f"{r['minus_' + k][2]:+.3f}])" for k in ("grad_cam", "ig", "smoothgrad", "saliency")))
    print("== Layer-wise trace: median stage sums / logit (input side first), pixel median [IQR]")
    tr = trace()
    for k, t in tr.items():
        print(f"  {k:40s} n={t['n']} stages " + " ".join(f"{v:.2f}" for v in t["stage_med"])
              + f"  pixel {t['pixel_med']:.3f} [{t['pixel_q'][0]:.2f}, {t['pixel_q'][1]:.2f}]")
    print("== Scale sweep: pointing by object scale")
    sw = sweep()
    for (m, meth), d in sw.items():
        print(f"  {m:30s} {meth:9s} " + " ".join(f"{s:.2f}:{v['point']:.2f}(n{v['n']})" for s, v in d.items()))
    print("== ADE20K (gamma 0.1, void excluded)")
    ad = ade()
    for k, v in ad.items():
        print(f"  {k}: n={v['n']} SRG {v['srg'][0]:.3f}  RMA-area {v['rma_area'][0]:.3f}  "
              f"pointing (void excluded) {v['point_valid'][0]:.3f}  pointing {v['point'][0]:.3f}  "
              f"peak on void {v['peak_on_void']:.3f}")
    f = os.path.join(R, "rq2_pretraining", "summary.csv")
    if os.path.exists(f):
        print("== Pretraining study (1,000 images)\n" + open(f).read())
    if a.json:
        def key(k):
            return "|".join(map(str, k)) if isinstance(k, tuple) else k
        json.dump({"grid": {key(k): v for k, v in g.items()}, "conservation": {key(k): v for k, v in cons.items()},
                   "shapley": {key(k): v for k, v in sh.items()}, "trace": tr,
                   "sweep": {key(k): {str(s): x for s, x in d.items()} for k, d in sw.items()}, "ade20k": ad},
                  open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
