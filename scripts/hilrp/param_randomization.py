#!/usr/bin/env python
"""Model-parameter randomization sanity check (Adebayo et al., 2018) for HiLRP.

For each image of the 1,000-image sample: HiLRP's map on the trained model and on a randomly initialised model of
the same architecture (timm's own initialisation, fixed seed), for the class the trained model predicts. If the
explanation depends on what the model learned, the two maps should be unrelated. Similarity is measured as the
Spearman correlation of the absolute maps and of the signed maps, both average-pooled to 56x56 (the scale of the
finest token grid), and as the share of the trained map's top-5% pixels that are also in the random map's top 5%
(chance: 0.05).

  python scripts/hilrp/param_randomization.py --model pvt_v2_b2 --config gamma=0.1 --n 1000
"""
import argparse
import os
import sys
import warnings

import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def parse(text):
    out = {}
    for kv in filter(None, (text or "").split(",")):
        k, v = kv.split("=")
        out[k] = float(v) if k in ("gamma", "conv_gamma") else v
    return out


def pooled(m):
    return F.avg_pool2d(torch.as_tensor(m, dtype=torch.float32)[None, None], 4)[0, 0].numpy().ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", default="gamma=0.1")
    ap.add_argument("--data", default="data/ImageNetS/sample1000.pt")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default="results/randomization")
    a = ap.parse_args()
    import timm
    from scipy.stats import spearmanr
    from hilrp import variants
    from scripts.eval.scene_eval import IM_MEAN, IM_STD
    from xai_bench.models.timm_models import InputStatsAdapter
    from xai_bench.registry import MODELS
    import xai_bench.models  # noqa: F401
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mw = MODELS.get(a.model)(); mw.model.eval().to(dev)
    trained, adapter = mw.model, None
    if isinstance(trained, InputStatsAdapter):
        adapter, trained = trained, trained.model
    torch.manual_seed(0)
    random = timm.create_model(a.model, pretrained=False, num_classes=trained.num_classes).eval().to(dev)
    attribute = variants.configure(a.model, **parse(a.config))
    data = torch.load(a.data, map_location="cpu", weights_only=True)[:a.n]
    rec = {k: [] for k in ("rho_abs", "rho_signed", "top5")}
    for r in data:
        x = ((r["image"].float()[None] / 255 - IM_MEAN) / IM_STD).to(dev)
        xn = x if adapter is None else adapter._adapt(x)
        with torch.no_grad():
            t = int(trained(xn)[0].argmax())
        maps = []
        for model in (trained, random):
            res = attribute(model, xn, target=t)
            model.zero_grad(set_to_none=True)
            maps.append(np.nan_to_num(res["pixel_map"].numpy().astype(np.float64)))
        p0, p1 = pooled(maps[0]), pooled(maps[1])
        rec["rho_abs"].append(spearmanr(np.abs(p0), np.abs(p1)).statistic)
        rec["rho_signed"].append(spearmanr(p0, p1).statistic)
        k = maps[0].size // 20
        top0 = set(np.argpartition(-maps[0].ravel(), k)[:k]); top1 = set(np.argpartition(-maps[1].ravel(), k)[:k])
        rec["top5"].append(len(top0 & top1) / k)
    rec = {k: np.array(v, dtype=float) for k, v in rec.items()}
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, f"rand__{a.model}.npz"), **rec)
    print(f"RANDOMIZATION {a.model} {a.config} n={len(data)}: Spearman |map| median {np.nanmedian(rec['rho_abs']):+.3f}"
          f" (IQR {np.nanpercentile(rec['rho_abs'], 25):+.3f}..{np.nanpercentile(rec['rho_abs'], 75):+.3f}), signed "
          f"{np.nanmedian(rec['rho_signed']):+.3f}, top-5% overlap {np.nanmean(rec['top5']):.3f} (chance 0.05)")


if __name__ == "__main__":
    main()
