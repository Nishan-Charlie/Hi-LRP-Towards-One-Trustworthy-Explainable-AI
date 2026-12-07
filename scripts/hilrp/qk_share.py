#!/usr/bin/env python
"""How much relevance does CP-LRP's detachment of the attention matrix reroute? (Reviewer 4 W2b, "should be
discussed and tested"; Reviewer 2, E7.)

Under AttnLRP's attention rule relevance flows through all three projections; CP-LRP detaches the softmax
output, so the query and key paths receive none. Running the AttnLRP rule and measuring, per attention layer,
the relevance arriving at the query, key and value projections (Gradient x Input on their outputs) gives the
share CP-LRP sends to the value path instead:

    share_qk = (|R_q| + |R_k|) / (|R_q| + |R_k| + |R_v|)

Projections are found by name: a fused `qkv` Linear (ViT, DeiT, Swin, MaxViT; output split q | k | v) or
separate `q` and `kv` Linears (PVT-v2; kv split k | v). Run with --attn cp as a sanity check (share_qk = 0).

  python scripts/hilrp/qk_share.py --model swin_base_patch4_window7_224 --n 1000 --out results/qk_share
"""
import argparse
import os
import sys
import warnings

import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def projections(model):
    """[(layer name, module, kind)] with kind 'qkv', 'q' or 'kv'."""
    out = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        last = name.rsplit(".", 1)[-1]
        if last in ("qkv", "q", "kv"):
            out.append((name.rsplit(".", 1)[0], mod, last))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gamma", type=float, default=0.1)
    ap.add_argument("--attn", default="attnlrp", choices=("attnlrp", "cp"))
    ap.add_argument("--data", default="data/ImageNetS/sample1000.pt")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default="results/qk_share")
    a = ap.parse_args()
    from hilrp import variants
    from scripts.eval.scene_eval import IM_MEAN, IM_STD
    from xai_bench.models.timm_models import InputStatsAdapter
    from xai_bench.registry import MODELS
    import xai_bench.models  # noqa: F401
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mw = MODELS.get(a.model)(); mw.model.eval().to(dev)
    inner, adapter = mw.model, None
    if isinstance(inner, InputStatsAdapter):
        adapter, inner = inner, inner.model
    attribute = variants.configure(a.model, attn=a.attn, gamma=a.gamma)
    projs = projections(inner)
    if not projs:
        raise SystemExit(f"{a.model}: no qkv / q / kv projections found")
    layers = sorted({p[0] for p in projs}, key=[p[0] for p in projs].index)
    store = {}

    def hook(layer, kind):
        def f(module, args, out):
            if not out.requires_grad:
                return
            o = out.detach()

            def on_grad(g):                       # reduce at once: keep three numbers, not the tensors
                rel = o * g.detach()
                C = rel.shape[-1] // (3 if kind == "qkv" else 2 if kind == "kv" else 1)
                parts = [rel[..., k * C:(k + 1) * C].sum().item() for k in range(rel.shape[-1] // C)]
                store[(layer, kind)] = parts
            out.register_hook(on_grad)
        return f
    handles = [mod.register_forward_hook(hook(layer, kind)) for layer, mod, kind in projs]
    data = torch.load(a.data, map_location="cpu", weights_only=True)[:a.n]
    R = np.full((len(data), len(layers), 3), np.nan)              # q, k, v relevance per image and layer (nan: not recorded)
    for i, r in enumerate(data):
        x = ((r["image"].float()[None] / 255 - IM_MEAN) / IM_STD).to(dev)
        xn = x if adapter is None else adapter._adapt(x)
        with torch.no_grad():
            t = int(inner(xn)[0].argmax())
        store.clear()
        res = attribute(inner, xn, target=t)
        inner.zero_grad(set_to_none=True)
        logit = float(res["logit"])
        for j, layer in enumerate(layers):
            if (layer, "qkv") in store:
                parts = store[(layer, "qkv")]
            else:
                q, kv = store.get((layer, "q")), store.get((layer, "kv"))
                if q is None or kv is None:
                    continue
                parts = [q[0], kv[0], kv[1]]
            R[i, j] = [p / logit if abs(logit) > 1e-6 else np.nan for p in parts]
        del res
        if dev == "cuda":
            torch.cuda.empty_cache()
    for h in handles:
        h.remove()
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, f"qk__{a.model}__{a.attn}_gamma-{a.gamma}.npz"), R=R, layers=np.array(layers))
    A = np.abs(R)
    share = (A[..., 0] + A[..., 1]) / np.maximum(A.sum(-1), 1e-12)           # per image and layer
    if np.isnan(R).all(-1).any():
        print(f"  WARNING: {int(np.isnan(R).all(-1).sum())} (image, layer) cells not recorded; excluded")
    print(f"QK {a.model} attn={a.attn} gamma={a.gamma} n={len(data)} layers={len(layers)}")
    print(f"  share of |relevance| on the query/key path: median over images of the layer mean "
          f"{np.nanmedian(np.nanmean(share, 1)):.3f}")
    for j, layer in enumerate(layers):
        print(f"  {layer:40s} q {np.nanmedian(R[:, j, 0]):+.3f}  k {np.nanmedian(R[:, j, 1]):+.3f}  "
              f"v {np.nanmedian(R[:, j, 2]):+.3f}  share_qk {np.nanmedian(share[:, j]):.3f}")


if __name__ == "__main__":
    main()
