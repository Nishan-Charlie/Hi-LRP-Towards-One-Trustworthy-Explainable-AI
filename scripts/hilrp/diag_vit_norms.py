"""ViT-B/16 artifact-token diagnosis (paper, Section 5; run from the repo root). Are HiLRP's recurring ViT-B argmax patches the high-norm 'artifact' tokens (Darcet et al., 2024)?
For 300 images: token norms at the output of every block, the CLS attention of the last block, and whether
the HiLRP argmax patch (from results/diag_vit/vit_cp.npz) is among the top-norm tokens."""
import os
import sys

import numpy as np
import timm
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo root
from scripts.eval.scene_eval import IM_MEAN, IM_STD  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "vit_base_patch16_224"
diag = sys.argv[2] if len(sys.argv) > 2 else "results/diag_vit/vit_cp.npz"
m = timm.create_model(name, pretrained=True).eval().cuda()
mean = torch.tensor(m.pretrained_cfg["mean"]).view(1, 3, 1, 1); std = torch.tensor(m.pretrained_cfg["std"]).view(1, 3, 1, 1)
print(name, m.default_cfg.get("hf_hub_id", ""), "mean", m.pretrained_cfg["mean"])
d = np.load(diag)
data = torch.load("data/ImageNetS/sample1000.pt", map_location="cpu", weights_only=True)[:len(d["py"])]   # as many as the peak file
feats, attn = {}, {}
for i, blk in enumerate(m.blocks):
    blk.register_forward_hook(lambda mod, a, o, i=i: feats.__setitem__(i, o.detach()))
last = m.blocks[-1].attn
def attn_hook(mod, a, o):
    x = a[0]; B, N, C = x.shape
    qkv = mod.qkv(x).reshape(B, N, 3, mod.num_heads, C // mod.num_heads).permute(2, 0, 3, 1, 4)
    q, k = qkv[0], qkv[1]
    q, k = mod.q_norm(q), mod.k_norm(k)
    attn["cls"] = ((q @ k.transpose(-2, -1)) * mod.scale).softmax(-1)[0, :, 0, 1:].mean(0).detach()
last.register_forward_hook(attn_hook)
hn_hit, cls_hit, top_norm_pos, ratio = [], [], [], []
for i, r in enumerate(data):
    x = ((r["image"].float()[None] / 255 - mean) / std).cuda()
    with torch.no_grad():
        m(x)
    norms = feats[len(m.blocks) - 2][0, 1:].norm(dim=-1).cpu().numpy()     # patch tokens, block 10 output
    p = int(d["py"][i]) // 16 * 14 + int(d["px"][i]) // 16
    order = np.argsort(-norms)
    hn_hit.append(p in order[:4])
    cls_hit.append(p in torch.argsort(-attn["cls"]).cpu().numpy()[:4])
    top_norm_pos.append(order[0])
    ratio.append(norms[order[0]] / np.median(norms))
v, c = np.unique(top_norm_pos, return_counts=True)
t = np.argsort(-c)[:6]
print(f"argmax patch among the 4 highest-norm tokens: {np.mean(hn_hit):.3f}; among the 4 tokens the last block's CLS attends to most: {np.mean(cls_hit):.3f}")
print(f"median ratio highest-norm token / median token norm: {np.median(ratio):.1f}")
print("most frequent highest-norm positions (row, col: count):", [(int(a // 14), int(a % 14), int(b)) for a, b in zip(v[t], c[t])])
