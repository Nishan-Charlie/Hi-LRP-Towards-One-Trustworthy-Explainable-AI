#!/usr/bin/env python
"""Grad-CAM target-layer study on EfficientViT (Reviewer 2.3, E6): is Grad-CAM's failure a property of the
architecture or of the layer it reads?

For every candidate layer (the stem and the output of each stage, plus the head's input convolution when
present) one forward and one backward pass give that layer's Grad-CAM (Selvaraju et al.: channel weights =
spatially averaged gradients, ReLU of the weighted sum, bilinear upsampling). Per layer: the feature-map shape,
the median gradient norm, the share of images whose map is all zero, and Pointing (pixel mask, all-zero map =
miss), RMA - area and RRA on the 1,000-image ImageNet-S sample, explaining the ground-truth class.
The paper's Grad-CAM reads forward_features, i.e. the last stage.

  python scripts/eval/gradcam_layers.py --model efficientvit_b2 --n 1000 --out results/gradcam_layers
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


def candidates(model):
    out = []
    if hasattr(model, "stem"):
        out.append(("stem", model.stem))
    for i, s in enumerate(getattr(model, "stages", [])):
        out.append((f"stage{i}", s))
    head = getattr(model, "head", None)
    if head is not None and hasattr(head, "in_conv"):
        out.append(("head.in_conv", head.in_conv))
    return out


def metrics(cam, mask):
    if not np.isfinite(cam).all() or cam.max() <= 0:
        return 0.0, np.nan, np.nan, True
    py, px = np.unravel_index(np.argmax(cam), cam.shape)
    area = mask.mean()
    rma = cam[mask].sum() / cam.sum() - area
    k = int(mask.sum())
    top = np.argpartition(-cam.ravel(), k - 1)[:k] if 0 < k < cam.size else np.arange(0)
    rra = mask.ravel()[top].mean() if len(top) else np.nan
    return float(mask[py, px]), float(rma), float(rra), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="efficientvit_b2")
    ap.add_argument("--data", default="data/ImageNetS/sample1000.pt")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default="results/gradcam_layers")
    a = ap.parse_args()
    from scripts.eval.scene_eval import IM_MEAN, IM_STD, unpack
    from xai_bench.models.timm_models import InputStatsAdapter
    from xai_bench.registry import MODELS
    import xai_bench.models  # noqa: F401
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mw = MODELS.get(a.model)(); mw.model.eval().to(dev)
    inner, adapter = mw.model, None
    if isinstance(inner, InputStatsAdapter):
        adapter, inner = inner, inner.model
    layers = candidates(inner)
    feats = {}
    handles = []
    for name, mod in layers:
        def hook(module, args, out, name=name):
            out.retain_grad()
            feats[name] = out
        handles.append(mod.register_forward_hook(hook))
    data = torch.load(a.data, map_location="cpu", weights_only=True)[:a.n]
    res = {name: {k: [] for k in ("point", "rma", "rra", "blank", "gnorm")} for name, _ in layers}
    shapes = {}
    for r in data:
        x = ((r["image"].float()[None] / 255 - IM_MEAN) / IM_STD).to(dev)
        xn = x if adapter is None else adapter._adapt(x)
        t = int(r["label"])
        feats.clear()
        inner.zero_grad(set_to_none=True)
        inner(xn)[0, t].backward()
        mask = unpack(r["metadata"]["mask"])
        for name, _ in layers:
            A, G = feats[name], feats[name].grad
            shapes[name] = tuple(A.shape[1:])
            w = G.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((w * A).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
            p, rma, rra, blank = metrics(cam.detach().cpu().numpy().astype(np.float64), mask)
            for k, v in zip(("point", "rma", "rra", "blank", "gnorm"), (p, rma, rra, blank, float(G.norm()))):
                res[name][k].append(v)
    for h in handles:
        h.remove()
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, f"gradcam_layers__{a.model}.npz"),
             **{f"{n}|{k}": np.array(v, dtype=float) for n, d in res.items() for k, v in d.items()})
    print(f"GRADCAM-LAYERS {a.model} n={len(data)} (Pointing: all-zero map = miss)")
    for name, _ in layers:
        d = {k: np.array(v, dtype=float) for k, v in res[name].items()}
        print(f"  {name:14s} {str(shapes[name]):18s} grad-norm {np.median(d['gnorm']):.2e}  blank {d['blank'].mean():.3f}"
              f"  pointing {d['point'].mean():.3f}  RMA-area {np.nanmean(d['rma']):+.3f}  RRA {np.nanmean(d['rra']):.3f}")


if __name__ == "__main__":
    main()
