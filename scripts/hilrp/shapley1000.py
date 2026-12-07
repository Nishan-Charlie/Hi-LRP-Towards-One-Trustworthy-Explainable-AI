#!/usr/bin/env python
"""Sampled-Shapley references and baseline agreement on 1,000 ImageNet-S images, one model per process.

Same estimator as scripts/hilrp/shapley_pilot.py (SLIC regions, 64 permutations, blur
infill, argmax target). Only the vanilla model is used here; HiLRP is scored against the
saved references by scripts/hilrp/subset_tables.py --shapley-npz. Resumable: the file is
written every 25 images.

  python scripts/hilrp/shapley1000.py --model pvt_v2_b2 --data data/ImageNetS/sample1000.pt
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scipy.stats import spearmanr  # noqa: E402

from scripts.hilrp.shapley_pilot import make_regions, region_sums, shapley_sampled  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
KMAX = 64                                        # padded width of the per-region arrays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--perms", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/shapley1000")
    a = ap.parse_args()
    import captum.attr as ca
    from xai_bench.models.timm_models import create_timm_model
    from xai_bench.registry import METHODS
    import xai_bench.methods  # noqa: F401
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = torch.load(a.data, map_location="cpu", weights_only=True)
    data = data[:a.limit] if a.limit else data
    mw = create_timm_model(a.model)
    mw.model.eval().to(dev)
    model = mw.model
    cam = METHODS.get("grad_cam")(model_wrapper=mw, model=model)
    ig, sg = ca.IntegratedGradients(model), ca.NoiseTunnel(ca.Saliency(model))

    def maps(x, t):
        out = {}
        xg = x.clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        model(xg)[0, t].backward()
        out["saliency"] = xg.grad[0].abs().sum(0).cpu().numpy()
        out["ig"] = ig.attribute(x, target=t, n_steps=32, internal_batch_size=8)[0].sum(0).detach().cpu().numpy()
        out["smoothgrad"] = sg.attribute(x, target=t, nt_type="smoothgrad", nt_samples=16, stdevs=0.15)[0].abs().sum(0).detach().cpu().numpy()
        g = cam(x, t)
        out["grad_cam"] = (g[0] if g.ndim == 3 else g).detach().cpu().numpy()
        model.zero_grad(set_to_none=True)
        return out

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.model}.npz")
    names = ("saliency", "ig", "smoothgrad", "grad_cam")
    keys = ("regions", "shap", "mc_std", "target", "img_name") + tuple("rho_" + n for n in names)
    rec = {k: [] for k in keys}
    if os.path.exists(path):
        z = np.load(path)
        rec = {k: list(z[k]) for k in keys}

    def save():
        np.savez_compressed(path + ".tmp.npz", **{k: np.array(v) for k, v in rec.items()})
        os.replace(path + ".tmp.npz", path)

    t0 = time.time()
    for i in range(len(rec["target"]), len(data)):
        img = (data[i]["image"].float() / 255 - MEAN) / STD
        x = img[None].to(dev)
        with torch.no_grad():
            t = int(model(x)[0].argmax())
        torch.manual_seed(i)
        labels = make_regions(img)
        shap, mc = shapley_sampled(model, img, labels, t, a.perms, dev)
        k = len(shap)
        assert k <= KMAX
        pad = np.full(KMAX - k, np.nan)
        rec["regions"].append(labels.astype(np.uint8))
        rec["shap"].append(np.concatenate([shap, pad]))
        rec["mc_std"].append(np.concatenate([mc, pad]))
        rec["target"].append(t)
        rec["img_name"].append(data[i]["metadata"]["img_name"])
        for n, m in maps(x, t).items():
            rec["rho_" + n].append(spearmanr(shap, region_sums(m, labels)).statistic)
        if (i + 1) % 25 == 0:
            save()
            print(f"  {a.model} {i + 1}/{len(data)} ({time.time() - t0:.0f}s) " +
                  " ".join(f"{n} {np.nanmean(rec['rho_' + n]):.3f}" for n in names), flush=True)
    save()
    print(f"DONE shapley {a.model} n={len(rec['target'])} " + " ".join(f"{n}={np.nanmean(rec['rho_' + n]):.3f}" for n in names))


if __name__ == "__main__":
    main()
