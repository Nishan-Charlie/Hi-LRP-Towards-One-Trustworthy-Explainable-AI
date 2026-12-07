#!/usr/bin/env python
"""HiLRP against the adapted gamma-CP-LRP baseline on the full sets (Reviewer 2.2). No new computation:
reads the per-image results of scripts/eval/scene_eval.py.

gamma-CP-LRP = HiLRP's ports with guard=naive (the generic recipe's normalization/activation coverage),
CP-LRP attention, and ONE gamma everywhere (EfficientViT: the convolutions too), selected on the
development split (E3_DECISION.md): Swin-B, PVT-v2, ViT-B/16 and EfficientViT-B2 0.1, MaxViT-S 0.25.

For every set and backbone: HiLRP minus gamma-CP-LRP on SRG, RMA - area, Pointing and RRA, paired on
(image index, explained group), 95% bootstrap (2,000 resamples, seed 0), and the median pixel-level
relevance sum over the logit of each.

  python scripts/hilrp/gcp_fullsets.py --out results/gcp_fullsets.json --tex gcp_rows.tex
"""
import argparse
import json
import os

import numpy as np

from strongest_competitor import FINAL, NAME, SETS, load, paired

GCP = {"swin_base_patch4_window7_224": "hilrp_gamma-0.1_guard-naive", "pvt_v2_b2": "hilrp_gamma-0.1_guard-naive",
       "efficientvit_b2": "hilrp_conv_gamma-0.1_gamma-0.1_guard-naive",
       "maxvit_small_tf_224": "hilrp_gamma-0.25_guard-naive", "vit_base_patch16_224": "hilrp_gamma-0.1_guard-naive"}
METRICS = {"srg": "SRG", "energy_excess": "RMA$-$area", "point": "Pointing", "rra": "RRA"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/scene")
    ap.add_argument("--gcp", default="results/scene_gcp")
    ap.add_argument("--out", default="results/gcp_fullsets.json")
    ap.add_argument("--tex", default=None)
    ap.add_argument("--allow-missing", action="store_true", help="skip unfinished cells instead of failing")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    out = []
    for ds, ds_name in SETS.items():
        for model, tag in FINAL.items():
            h = load(os.path.join(a.results, f"{ds}__{model}__{tag}"))
            g = load(os.path.join(a.gcp, f"{ds}__{model}__{GCP[model]}"))
            if h is None or g is None:
                if a.allow_missing:
                    print(f"{ds_name:10s} {NAME[model]:16s} (not finished)")
                    continue
                raise SystemExit(f"{ds} {model}: missing {'HiLRP' if h is None else 'gamma-CP-LRP'}")
            if len(g["index"]) != len(h["index"]):
                raise SystemExit(f"{ds} {model}: {len(h['index'])} HiLRP rows vs {len(g['index'])} gamma-CP-LRP rows")
            row = dict(set=ds_name, backbone=NAME[model], n=len(h["index"]), gcp=GCP[model],
                       cons_hilrp=float(np.nanmedian(h["conservation"])), cons_gcp=float(np.nanmedian(g["conservation"])))
            for metric in METRICS:
                d, lo, hi, n_def, n_pair = paired(h, g, metric, rng)
                row[metric] = dict(hilrp=float(np.nanmean(h[metric])), gcp=float(np.nanmean(g[metric])),
                                   diff=d, lo=lo, hi=hi, n_defined=n_def, n_paired=n_pair)
            out.append(row)
            print(f"{ds_name:10s} {NAME[model]:16s} n={row['n']:5d} " + "  ".join(
                f"{k[:5]} {row[k]['hilrp']:.3f}/{row[k]['gcp']:.3f} {row[k]['diff']:+.3f} [{row[k]['lo']:+.3f}, {row[k]['hi']:+.3f}]"
                for k in METRICS) + f"  cons {row['cons_hilrp']:.3f}/{row['cons_gcp']:.3f}", flush=True)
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
                # float noise (identical maps, e.g. Swin-B) can exclude 0 at ~1e-7: star only a visible difference
                star = "$^{*}$" if (c["lo"] > 0 or c["hi"] < 0) and round(abs(c["diff"]), 3) > 0 else ""
                d = f"{c['diff']:+.3f}" if round(abs(c["diff"]), 3) > 0 else "0.000"
                cells.append(f"{c['hilrp']:.3f} / {c['gcp']:.3f} (${d}${star})")
            cells.append(f"{r['cons_hilrp'] + 0:.2f} / {r['cons_gcp'] + 0:.2f}".replace("-0.00", "0.00"))
            first = r["set"] if i == 0 or r["set"] != out[i - 1]["set"] else ""
            rows.append(f"{first} & {r['backbone']} & " + " & ".join(cells) + " \\\\")
        open(a.tex, "w", encoding="utf-8", newline="\n").write("\n".join(rows) + "\n")
        print("wrote", a.tex)


if __name__ == "__main__":
    main()
