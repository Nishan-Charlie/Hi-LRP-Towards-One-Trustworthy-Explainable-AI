"""ViT-B/16 artifact-token diagnosis (paper, Section 5; run from the repo root). Is HiLRP's peak patch on ViT-B faithful? Blur one 16x16 patch (the same blur infill as SRG) and measure the
drop of the target logit: HiLRP's argmax patch vs Grad-CAM's argmax patch vs a random patch on the object vs a
random patch off it. 300 images of the 1,000-image sample; HiLRP peaks from results/diag_vit/<tag>.npz."""
import os
import sys

import numpy as np
import torch
import torchvision.transforms.functional as TF

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo root
from scripts.eval.scene_eval import IM_MEAN, IM_STD, build_method, unpack  # noqa: E402
from xai_bench.models.timm_models import InputStatsAdapter  # noqa: E402
from xai_bench.registry import MODELS  # noqa: E402
import xai_bench.models  # noqa: E402,F401

model, tag = sys.argv[1], sys.argv[2]
d = np.load(f"results/diag_vit/{tag}.npz")
mw = MODELS.get(model)(); mw.model.eval().cuda()
inner, adapter = mw.model, None
if isinstance(inner, InputStatsAdapter):
    adapter, inner = inner, inner.model
cam = build_method("grad_cam", mw, inner, adapter)
data = torch.load("data/ImageNetS/sample1000.pt", map_location="cpu", weights_only=True)[:len(d["py"])]
rng = np.random.default_rng(0)
drops = {k: [] for k in ("hilrp_peak", "gradcam_peak", "random_on", "random_off", "hilrp_peak_artifact")}


def logit(x, t):
    with torch.no_grad():
        return float(mw.model(x)[0, t])


for i, r in enumerate(data):
    x = ((r["image"].float()[None] / 255 - IM_MEAN) / IM_STD).cuda()
    xb = TF.gaussian_blur(x, kernel_size=41, sigma=10.0)
    t = int(r["label"])
    base = logit(x, t)
    mask = unpack(r["metadata"]["mask"])
    mfrac = mask.reshape(14, 16, 14, 16).mean((1, 3))

    def drop(ty, tx):
        y = x.clone()
        y[..., ty * 16:(ty + 1) * 16, tx * 16:(tx + 1) * 16] = xb[..., ty * 16:(ty + 1) * 16, tx * 16:(tx + 1) * 16]
        return base - logit(y, t)
    hy, hx = int(d["py"][i]) // 16, int(d["px"][i]) // 16
    drops["hilrp_peak"].append(drop(hy, hx))
    gm = cam(x, t)[0]
    gy, gx = np.unravel_index(np.argmax(gm), gm.shape)
    drops["gradcam_peak"].append(drop(gy // 16, gx // 16))
    on = np.argwhere(mfrac >= 0.5); off = np.argwhere(mfrac == 0)
    if len(on):
        drops["random_on"].append(drop(*on[rng.integers(len(on))]))
    if len(off):
        drops["random_off"].append(drop(*off[rng.integers(len(off))]))
    if not d["hit"][i]:
        drops["hilrp_peak_artifact"].append(drops["hilrp_peak"][-1])
for k, v in drops.items():
    v = np.array(v)
    print(f"{model} {tag} {k:22s} n={len(v):3d} mean logit drop {v.mean():+.3f}  median {np.median(v):+.3f}")
