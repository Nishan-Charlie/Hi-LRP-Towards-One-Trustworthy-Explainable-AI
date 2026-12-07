#!/usr/bin/env python
"""CrossViT check for the paper (main text "Further results", Supplementary "Cross-attention").

Two numbers:
  forward equivalence  max |logit_patched - logit_original| over the first --n-fwd images, the
                       original logits computed before any class-level patch is applied;
  pointing             HiLRP's pixel-level maximum inside the object mask, on the seeded 1,000-image
                       ImageNet-S sample (make_sample1000.py), for the ground-truth class as in the
                       benchmark grid (grid1000.py) and, separately, for the predicted class.

CrossViT takes 240x240 input: each 224x224 image is resized bilinearly to 240 and its mask by
nearest neighbour, and pointing is read on the 240x240 map. Also reported: top-1 accuracy and the
median pixel-level relevance sum over the logit.

  python scripts/hilrp/crossvit_eval.py --data data/ImageNetS/sample1000.pt --out results/crossvit
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.eval.scene_eval import unpack  # noqa: E402

SIDE = 240


def prep(r, mean, std, dev):
    x = r["image"].float()[None] / 255
    x = F.interpolate(x, size=(SIDE, SIDE), mode="bilinear", align_corners=False)
    x = ((x - mean) / std).to(dev)
    m = torch.from_numpy(np.asarray(unpack(r["metadata"]["mask"]), dtype=np.float32))[None, None]
    m = F.interpolate(m, size=(SIDE, SIDE), mode="nearest")[0, 0].numpy() > 0
    return x, m


def point(pm, mask):
    if not np.isfinite(pm).all() or pm.max() == pm.min():
        return 0.0
    y, x = np.unravel_index(np.argmax(pm), pm.shape)
    return float(mask[y, x])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="crossvit_15_240.in1k")
    ap.add_argument("--data", default="data/ImageNetS/sample1000.pt")
    ap.add_argument("--gamma", type=float, default=0.1)
    ap.add_argument("--n-fwd", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/crossvit")
    a = ap.parse_args()
    import timm
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model = timm.create_model(a.model, pretrained=True).eval().to(dev)
    cfg = model.pretrained_cfg
    mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
    data = torch.load(a.data, map_location="cpu", weights_only=True)
    data = data[:a.limit] if a.limit else data
    n_cross = sum(type(m).__name__ == "CrossAttention" for m in model.modules())
    print(f"{a.model}: {n_cross} CrossAttention modules, {len(data)} images, gamma={a.gamma}", flush=True)

    # reference logits from the unmodified classes (no patch applied yet in this process)
    ref = []
    with torch.no_grad():
        for r in data[:a.n_fwd]:
            ref.append(model(prep(r, mean, std, dev)[0]).double().cpu())

    from hilrp.crossvit_lxt import attribute_crossvit, ensure_patched, make_composite
    ensure_patched()
    dev_max = 0.0
    with torch.no_grad():
        for r, l0 in zip(data[:a.n_fwd], ref):
            x = prep(r, mean, std, dev)[0]
            with make_composite(a.gamma).context(model) as mod:
                l1 = mod(x).double().cpu()
            dev_max = max(dev_max, float((l1 - l0).abs().max()))
    print(f"forward equivalence: max |logit deviation| = {dev_max:.2e} over {len(ref)} images", flush=True)

    rec = {k: [] for k in ("point_gt", "point_pred", "correct", "cons_gt")}
    t0 = time.time()
    for i, r in enumerate(data):
        x, m = prep(r, mean, std, dev)
        gt = int(r["label"])
        o = attribute_crossvit(model, x, target=gt, gamma=a.gamma)
        rec["point_gt"].append(point(o["pixel_map"].numpy(), m))
        rec["cons_gt"].append(o["stage_sums"][0][1])
        with torch.no_grad():
            pred = int(model(x)[0].argmax())
        rec["correct"].append(float(pred == gt))
        if pred == gt:
            rec["point_pred"].append(rec["point_gt"][-1])
        else:
            rec["point_pred"].append(point(attribute_crossvit(model, x, target=pred, gamma=a.gamma)["pixel_map"].numpy(), m))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(data)} ({time.time() - t0:.0f}s) point_gt {np.mean(rec['point_gt']):.3f}", flush=True)

    res = {"model": a.model, "gamma": a.gamma, "n": len(data), "cross_attention_modules": n_cross,
           "forward_max_abs_dev": dev_max, "n_forward_checked": len(ref),
           "point_gt": float(np.mean(rec["point_gt"])), "point_pred": float(np.mean(rec["point_pred"])),
           "top1": float(np.mean(rec["correct"])), "conservation_median": float(np.median(rec["cons_gt"]))}
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, f"crossvit__{a.model}__gamma-{a.gamma}.npz"), **{k: np.array(v) for k, v in rec.items()})
    with open(os.path.join(a.out, f"crossvit__{a.model}__gamma-{a.gamma}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("DONE", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
