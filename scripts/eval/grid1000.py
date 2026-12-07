#!/usr/bin/env python
"""Benchmark grid on a seeded random sample of 1,000 ImageNet-S validation images.

One (model, group) per process; the LRP methods patch classes, so each of them is a
group of its own. Per image: pointing against the pixel mask (and against its bounding
box, the submission's criterion), and Faithfulness Correlation (Quantus, the
submission's parameters: 20 runs, 224 pixels). The target is the ground-truth class, as
in the submission's grid. A map that is constant or has a non-finite value cannot point
and counts as a miss for every method; `defined` records it.

Resumable: results are written every 50 images and a restarted process continues.

  python scripts/eval/grid1000.py --model pvt_v2_b2 --method base --data sample1000.pt
  python scripts/eval/grid1000.py --model pvt_v2_b2 --method hilrp --hilrp-config gamma=0.1 --data ...
"""
import argparse
import hashlib
import os
import sys
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.eval.scene_eval import IM_MEAN, IM_STD, build_method, unpack  # noqa: E402

BASE = ["grad_cam", "grad_cam_plus_plus", "saliency", "input_x_gradient", "integrated_gradients", "smoothgrad",
        "vargrad", "gradient_shap", "occlusion", "rise", "lime"]
VIT_ONLY = ["attention_rollout", "attention_gradient"]
FLAT_VIT = ("vit_base_patch16_224", "deit_base_patch16_224")


def pointing(pm, mask):
    """(in the pixel mask, in the mask's bounding box, map is usable)."""
    if not np.isfinite(pm).all() or pm.max() == pm.min():
        return 0.0, 0.0, 0.0
    y, x = np.unravel_index(np.argmax(pm), pm.shape)
    ys, xs = np.nonzero(mask)
    return float(mask[y, x]), float(ys.min() <= y <= ys.max() and xs.min() <= x <= xs.max()), 1.0


def seed_all(*key):
    s = int.from_bytes(hashlib.sha256("|".join(map(str, key)).encode()).digest()[:4], "little")
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def fast_occlusion(model):
    """The registry's occlusion (15 px window, 8 px stride) with batched forward passes; same values."""
    from captum.attr import Occlusion
    occ = Occlusion(model)

    def f(x, t):
        with torch.no_grad():
            a = occ.attribute(x, target=t, sliding_window_shapes=(3, 15, 15), strides=(3, 8, 8),
                              perturbations_per_eval=48)
        return a.sum(1).abs()[0].cpu().numpy(), np.nan
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", required=True, help="base (all baselines), one registry method, or hilrp")
    ap.add_argument("--hilrp-config", default="")
    ap.add_argument("--data", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/grid1000")
    a = ap.parse_args()
    from xai_bench.metrics.faithfulness import faithfulness_correlation
    from xai_bench.models.timm_models import InputStatsAdapter
    from xai_bench.registry import MODELS
    import xai_bench.models  # noqa: F401
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mw = MODELS.get(a.model)()
    mw.model.eval().to(dev)
    inner, adapter = mw.model, None
    if isinstance(inner, InputStatsAdapter):
        adapter, inner = inner, inner.model
    hcfg = {}
    for kv in filter(None, a.hilrp_config.split(",")):
        k, v = kv.split("=")
        hcfg[k] = float(v) if k in ("gamma", "conv_gamma") else v
    names = BASE + (VIT_ONLY if a.model in FLAT_VIT else []) if a.method == "base" else [a.method]
    data = torch.load(a.data, map_location="cpu", weights_only=True)
    data = data[:a.limit] if a.limit else data
    os.makedirs(a.out, exist_ok=True)
    fcfg = dict(nr_runs=20, subset_size=224, return_aggregate=False)

    for name in names:
        tag = name + "".join(f"_{k}-{v}" for k, v in sorted(hcfg.items()))
        out = os.path.join(a.out, f"grid__{a.model}__{tag}.npz")
        cols = ("point", "point_box", "defined", "fc")
        rec = {k: [] for k in cols}
        if os.path.exists(out):
            z = np.load(out)
            rec = {k: list(z[k]) for k in cols}
        if len(rec["fc"]) >= len(data):
            print(f"skip {out}", flush=True)
            continue
        fn = fast_occlusion(mw.model) if name == "occlusion" else build_method(name, mw, inner, adapter, hcfg)
        t0, start, failures = time.time(), len(rec["fc"]), 0

        def save():
            np.savez(out + ".tmp.npz", **{k: np.array(v) for k, v in rec.items()},
                     img_name=np.array([r["metadata"]["img_name"] for r in data[:len(rec["fc"])]]))
            os.replace(out + ".tmp.npz", out)

        for i in range(start, len(data)):
            r = data[i]
            x = ((r["image"].float()[None] / 255 - IM_MEAN) / IM_STD).to(dev)
            t = int(r["label"])
            seed_all(0, a.model, name, i)
            try:
                pm = np.asarray(fn(x, t)[0], dtype=np.float64)
            except torch.cuda.OutOfMemoryError:            # shared GPU: wait once and retry, then stop (resumable)
                torch.cuda.empty_cache()
                time.sleep(60)
                pm = np.asarray(fn(x, t)[0], dtype=np.float64)
            except Exception as exc:
                failures += 1
                if failures > 20:
                    raise
                print(f"  {name} image {i}: {type(exc).__name__}: {exc}", flush=True)
                pm = np.full((224, 224), np.nan)
            p, b, d = pointing(pm, unpack(r["metadata"]["mask"]))
            fc = np.nan
            if d:
                fc = faithfulness_correlation(attr=torch.from_numpy(pm).float().to(dev), model=mw.model, image=x[0],
                                              target=t, metric_kwargs=dict(fcfg))
            for k, v in zip(cols, (p, b, d, float(fc))):
                rec[k].append(v)
            mw.model.zero_grad(set_to_none=True)
            if (i + 1) % 50 == 0:
                save()
                print(f"  {a.model} {name} {i + 1}/{len(data)} ({time.time() - t0:.0f}s) point {np.mean(rec['point']):.3f}", flush=True)
        save()
        print(f"DONE grid {a.model} {tag} n={len(rec['fc'])} point={np.mean(rec['point']):.3f} "
              f"box={np.mean(rec['point_box']):.3f} undefined={int(len(rec['defined']) - np.sum(rec['defined']))} "
              f"fc={np.nanmean(rec['fc']):+.4f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
