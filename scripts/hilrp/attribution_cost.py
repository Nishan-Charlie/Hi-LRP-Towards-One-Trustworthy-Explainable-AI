#!/usr/bin/env python
"""Wall-clock cost of one attribution (Supplementary Section 6): seconds per image for each method on one backbone,
attribution only (no metric), with CUDA synchronisation, after 5 warm-up images; median and IQR over the images.
HiLRP must run in its own process (its class-level patches change other methods' gradients):

  python scripts/hilrp/attribution_cost.py --model swin_base_patch4_window7_224 --methods base --n 1000
  python scripts/hilrp/attribution_cost.py --model swin_base_patch4_window7_224 --methods hilrp --hilrp-config gamma=0.1
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
BASE = ["saliency", "input_x_gradient", "grad_cam", "grad_cam_plus_plus", "smoothgrad", "vargrad",
        "integrated_gradients", "gradient_shap", "occlusion", "rise", "lime"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--methods", default="base")
    ap.add_argument("--hilrp-config", default="")
    ap.add_argument("--data", default="data/ImageNetS/sample1000.pt")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default="results/cost")
    a = ap.parse_args()
    from scripts.eval.scene_eval import IM_MEAN, IM_STD, build_method
    from xai_bench.models.timm_models import InputStatsAdapter
    from xai_bench.registry import MODELS
    import xai_bench.models  # noqa: F401
    dev = "cuda"
    mw = MODELS.get(a.model)(); mw.model.eval().to(dev)
    inner, adapter = mw.model, None
    if isinstance(inner, InputStatsAdapter):
        adapter, inner = inner, inner.model
    cfg = {}
    for kv in filter(None, a.hilrp_config.split(",")):
        k, v = kv.split("=")
        cfg[k] = float(v) if k in ("gamma", "conv_gamma") else v
    names = BASE if a.methods == "base" else a.methods.split(",")
    data = torch.load(a.data, map_location="cpu", weights_only=True)[:a.n + 5]
    out = {}
    for name in names:
        if name == "occlusion":                      # the batched implementation the grid uses (same values)
            from scripts.eval.grid1000 import fast_occlusion
            fn = fast_occlusion(mw.model)
        else:
            fn = build_method(name, mw, inner, adapter, cfg if name == "hilrp" else None)
        ts = []
        for i, r in enumerate(data):
            x = ((r["image"].float()[None] / 255 - IM_MEAN) / IM_STD).to(dev)
            t = int(r["label"])
            torch.cuda.synchronize(); t0 = time.perf_counter()
            fn(x, t)
            torch.cuda.synchronize()
            if i >= 5:
                ts.append(time.perf_counter() - t0)
        out[name] = [float(np.median(ts)), float(np.percentile(ts, 25)), float(np.percentile(ts, 75)), len(ts)]
        print(f"COST {a.model} {name:22s} median {out[name][0]*1000:8.1f} ms  IQR {out[name][1]*1000:.1f}-{out[name][2]*1000:.1f}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, f"cost__{a.model}__{a.methods.replace(',', '+')}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
