#!/usr/bin/env python
"""Off-centre and multi-object subgroups of the full-set comparison (Reviewer 2.3, E5; R4 W4b). No new
computation: reads the per-image results of scripts/eval/scene_eval.py.

Subgroups, fixed before looking at any subgroup result:
  off-centre    the object's centroid lies at least 0.3 from the image centre (0 = centre, 1 = corner)
  central       below 0.3
  multi-object  the image holds two or more annotated classes (n_groups >= 2)
  single        one annotated class
For each set (ImageNet-S, COCO val, VOC 2007), backbone and subgroup: n, HiLRP and Grad-CAM means, and the
paired HiLRP - Grad-CAM difference with its 95% bootstrap interval (2,000 resamples), for SRG, RMA - area and
Pointing. Rows are paired on (image index, explained group).

  python scripts/hilrp/subgroups.py --out results/subgroups.csv
"""
import argparse
import csv
import glob
import os

import numpy as np

SETS = {"imagenets_full": "ImageNet-S", "coco_val": "COCO val", "voc": "VOC 2007"}
FINAL = {"swin_base_patch4_window7_224": "hilrp_gamma-0.1", "pvt_v2_b2": "hilrp_gamma-0.1",
         "efficientvit_b2": "hilrp_attn-attnlrp_conv_gamma-0.02_gamma-0.1",
         "maxvit_small_tf_224": "hilrp_attn-attnlrp_gamma-0.1", "vit_base_patch16_224": "hilrp_gamma-0.1"}
METRICS = {"srg": "SRG", "energy_excess": "RMA-area", "point": "Pointing"}
OFFSET = 0.3
RNG = np.random.default_rng(0)


def load(prefix):
    """Concatenate a result and its _partKofN shards."""
    files = sorted(glob.glob(prefix + ".npz")) or sorted(glob.glob(prefix + "_part*of*.npz"))
    if not files:
        return None
    zs = [np.load(f) for f in files]
    keys = set.intersection(*[set(z.files) for z in zs])
    return {k: np.concatenate([z[k] for z in zs]) for k in keys if zs[0][k].ndim == 1}


def paired(h, g):
    key = lambda z: {(int(i), str(gr)): k for k, (i, gr) in enumerate(zip(z["index"], z["group"]))}
    kh, kg = key(h), key(g)
    common = sorted(set(kh) & set(kg))
    return np.array([kh[c] for c in common]), np.array([kg[c] for c in common])


def boot(d):
    d = d[~np.isnan(d)]
    if len(d) < 2:
        return np.nan, np.nan, np.nan
    b = d[RNG.integers(0, len(d), (2000, len(d)))].mean(1)
    return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/scene")
    ap.add_argument("--out", default="results/subgroups.csv")
    a = ap.parse_args()
    rows = []
    for ds, ds_name in SETS.items():
        for model, tag in FINAL.items():
            h = load(os.path.join(a.results, f"{ds}__{model}__{tag}"))
            g = load(os.path.join(a.results, f"{ds}__{model}__grad_cam"))
            if h is None or g is None:
                print(f"skip {ds} {model}: missing {'HiLRP' if h is None else 'Grad-CAM'} results")
                continue
            ih, ig = paired(h, g)
            off = h["centroid_offset"][ih]
            multi = h["n_groups"][ih] >= 2
            groups = {"off-centre": off >= OFFSET, "central": off < OFFSET,
                      "multi-object": multi, "single": ~multi}
            for gname, sel in groups.items():
                if sel.sum() == 0:
                    continue
                for m, m_name in METRICS.items():
                    hv, gv = h[m][ih][sel], g[m][ig][sel]
                    d, lo, hi = boot(hv - gv)
                    rows.append(dict(set=ds_name, backbone=model, subgroup=gname, metric=m_name, n=int(sel.sum()),
                                     hilrp=np.nanmean(hv), grad_cam=np.nanmean(gv), diff=d, lo=lo, hi=hi))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out} ({len(rows)} rows)")
    for r in rows:
        if r["metric"] == "SRG" or r["subgroup"] in ("off-centre", "multi-object"):
            sig = "*" if r["lo"] > 0 or r["hi"] < 0 else " "
            print(f"  {r['set']:10s} {r['backbone'][:16]:16s} {r['subgroup']:12s} {r['metric']:8s} n={r['n']:5d}  "
                  f"HiLRP {r['hilrp']:.3f}  Grad-CAM {r['grad_cam']:.3f}  diff {r['diff']:+.3f} "
                  f"[{r['lo']:+.3f}, {r['hi']:+.3f}]{sig}")


if __name__ == "__main__":
    main()
