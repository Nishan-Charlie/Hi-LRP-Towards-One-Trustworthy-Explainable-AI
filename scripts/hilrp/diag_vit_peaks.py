"""ViT-B/16 artifact-token diagnosis (paper, Section 5; run from the repo root). Where does HiLRP's argmax pixel land on ViT-B/16 (and DeiT-B for comparison)?
  python diag_vit_peaks.py <model> <hilrp-config> <n> <out.npz>
Stores per image: argmax pixel, its 16x16 patch, mask hit, token-level (patch-sum) argmax hit, spike ratio,
pixel-intensity at the peak, and the 14x14 patch-sum map (for artifact-token analysis)."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo root
from scripts.eval.scene_eval import IM_MEAN, IM_STD, build_method, unpack  # noqa: E402
from xai_bench.models.timm_models import InputStatsAdapter  # noqa: E402
from xai_bench.registry import MODELS  # noqa: E402
import xai_bench.models  # noqa: E402,F401

model, cfg_s, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
cfg = {}
for kv in filter(None, cfg_s.split(",")):
    k, v = kv.split("=")
    cfg[k] = float(v) if k in ("gamma", "conv_gamma") else v
dev = "cuda"
mw = MODELS.get(model)(); mw.model.eval().to(dev)
inner, adapter = mw.model, None
if isinstance(inner, InputStatsAdapter):
    adapter, inner = inner, inner.model
fn = build_method("hilrp", mw, inner, adapter, cfg or None)
data = torch.load("data/ImageNetS/sample1000.pt", map_location="cpu", weights_only=True)[:n]
rec = {k: [] for k in ("py", "px", "hit", "tok_hit", "spike", "inten", "area", "tokmap", "hit_smooth_tok")}
for r in data:
    x = ((r["image"].float()[None] / 255 - IM_MEAN) / IM_STD).to(dev)
    t = int(r["label"])
    pm = np.nan_to_num(np.asarray(fn(x, t)[0], dtype=np.float64))
    mask = unpack(r["metadata"]["mask"])
    py, px = np.unravel_index(np.argmax(pm), pm.shape)
    tok = pm.reshape(14, 16, 14, 16).sum((1, 3))
    ty, tx = np.unravel_index(np.argmax(tok), tok.shape)
    mfrac = mask.reshape(14, 16, 14, 16).mean((1, 3))
    rec["py"].append(py); rec["px"].append(px); rec["hit"].append(bool(mask[py, px]))
    rec["tok_hit"].append(mfrac[ty, tx] >= 0.5)
    rec["spike"].append(pm.max() / (np.percentile(pm, 99.9) + 1e-12))
    rec["inten"].append(float(r["image"].float().mean(0)[py, px] / 255))
    rec["area"].append(float(mask.mean())); rec["tokmap"].append(tok)
    rec["hit_smooth_tok"].append(bool(mask[ty * 16 + 8, tx * 16 + 8]))
rec = {k: np.array(v) for k, v in rec.items()}
np.savez(out, **rec)
py, px = rec["py"], rec["px"]
border = (py < 16) | (py >= 208) | (px < 16) | (px >= 208)
pidx = (py // 16) * 14 + px // 16
vals, cnt = np.unique(pidx, return_counts=True)
top = np.argsort(-cnt)[:6]
print(f"{model} {cfg_s} n={n}: pixel-argmax hit {rec['hit'].mean():.3f} | patch-sum argmax hit {rec['tok_hit'].mean():.3f}"
      f" | peak in border patch {border.mean():.3f} (border share of image 0.265)"
      f" | median spike max/p99.9 {np.median(rec['spike']):.2f} | peak pixel brightness {rec['inten'].mean():.2f}")
print("  most frequent argmax patches (row,col: count):", [(int(v // 14), int(v % 14), int(c)) for v, c in zip(vals[top], cnt[top])])
miss = ~rec["hit"]
print(f"  misses: {miss.sum()}; of these, patch-sum argmax on object {rec['tok_hit'][miss].mean():.3f}; peak in border {border[miss].mean():.3f}")
