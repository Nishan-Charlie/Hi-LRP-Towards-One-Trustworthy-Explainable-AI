#!/usr/bin/env python
"""Forward equivalence of the HiLRP CLIP port (Supplementary "Image-text similarity").

Embeds the first --n images of the seeded ImageNet-S sample with open_clip ViT-B-16 (OpenAI weights)
before any class-level patch, then again after `ensure_patched()` inside the attribution composite,
and reports the largest absolute deviation of the image embedding and of the cosine similarity with a
fixed caption. Runs on CPU in float32.

  CUDA_VISIBLE_DEVICES= python scripts/hilrp/clip_forward_check.py --data data/ImageNetS/sample1000.pt
"""
import argparse
import json
import os
import sys
import warnings

import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)   # OpenAI CLIP preprocessing
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ImageNetS/sample1000.pt")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--caption", default="a photo of an animal")
    ap.add_argument("--out", default="results/clip_forward_check.json")
    a = ap.parse_args()
    import open_clip
    torch.manual_seed(0)
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
    model.eval()
    tok = open_clip.get_tokenizer("ViT-B-16")
    data = torch.load(a.data, map_location="cpu", weights_only=True)[:a.n]
    xs = [((r["image"].float()[None] / 255) - MEAN) / STD for r in data]
    with torch.no_grad():
        t = F.normalize(model.encode_text(tok([a.caption])), dim=-1)
        ref = [model.encode_image(x) for x in xs]

    from hilrp.clip_lxt import ensure_patched, make_composite
    ensure_patched()
    dev_emb, dev_sim = 0.0, 0.0
    with torch.no_grad():
        for x, e0 in zip(xs, ref):
            with make_composite(0.1).context(model) as mod:
                e1 = mod.encode_image(x)
            dev_emb = max(dev_emb, float((e1 - e0).abs().max()))
            s0 = float(F.normalize(e0, dim=-1) @ t.T)
            s1 = float(F.normalize(e1, dim=-1) @ t.T)
            dev_sim = max(dev_sim, abs(s1 - s0))
    res = {"n": len(xs), "max_abs_dev_embedding": dev_emb, "max_abs_dev_similarity": dev_sim,
           "embedding_scale": float(torch.cat(ref).abs().max())}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("DONE", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
