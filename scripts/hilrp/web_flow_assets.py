#!/usr/bin/env python
"""Assets for the website's "watch an explanation form" animation.

For each example image, one HiLRP backward pass on Swin-B (gamma = 0.1, the revision's
dev-selected default) gives the relevance at every interface the slider walks through:

    class score -> final 7x7 -> stage-3 input 7x7 -> stage-2 input 14x14
                -> stage-1 input 28x28 -> patch tokens 56x56 -> pixels 224x224

Each map is rendered as an RGBA overlay on the site's diverging scale (blue = against,
red = for, transparent = 0), token maps upsampled with nearest-neighbour so the token
grid stays visible. Grad-CAM (last stage, computed BEFORE HiLRP patches the model) is
rendered for the comparison wipe. `flow.json` records labels, probabilities and the
conservation trace (sum of relevance / logit) at every step.

    python scripts/hilrp/web_flow_assets.py --out /tmp/hilrp-e21283/webflow \
        --image bear=/storage/datasets/coco/val2017/000000000285.jpg
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

SIDE, OUT = 224, 448
STOPS = np.array([[0.0, (44, 90, 160)], [0.28, (143, 176, 222)], [0.5, (255, 255, 255)],
                  [0.72, (234, 160, 164)], [1.0, (192, 48, 58)]], dtype=object)


def diverging(v):
    """v in [-1, 1] -> RGB uint8 on the site's scale."""
    t = (np.clip(v, -1, 1) + 1) / 2
    pos = np.array([s[0] for s in STOPS], float)
    cols = np.array([s[1] for s in STOPS], float)
    rgb = np.stack([np.interp(t, pos, cols[:, c]) for c in range(3)], -1)
    return rgb.astype(np.uint8)


def overlay(m, signed=True, nearest=True):
    """[h, w] map -> OUT x OUT RGBA PNG image."""
    m = torch.as_tensor(np.asarray(m, np.float32))[None, None]
    m = F.interpolate(m, size=(OUT, OUT), mode="nearest" if nearest else "bilinear",
                      align_corners=None if nearest else False)[0, 0].numpy()
    if not signed:
        m = np.clip(m, 0, None)
    scale = np.percentile(np.abs(m), 99.5) or 1.0
    v = np.clip(m / scale, -1, 1)
    rgb = diverging(v)
    alpha = (np.abs(v) ** 0.6 * 235).astype(np.uint8)
    return Image.fromarray(np.dstack([rgb, alpha]), "RGBA")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--image", action="append", required=True,
                    help="id=path[:class], class an ImageNet index (default: predicted)")
    ap.add_argument("--model", default="swin_base_patch4_window7_224")
    ap.add_argument("--gamma", type=float, default=0.1)
    a = ap.parse_args()

    import timm
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = timm.create_model(a.model, pretrained=True).eval().to(dev)
    cfg = timm.data.resolve_data_config({}, model=model)
    mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
    try:
        from timm.data import ImageNetInfo
        info = ImageNetInfo()
        label_of = lambda k: info.index_to_description(k).split(",")[0]
    except Exception:                                   # older timm
        label_of = lambda k: f"class {k}"
    os.makedirs(a.out, exist_ok=True)

    examples = []
    for spec in a.image:
        ex_id, rest = spec.split("=", 1)
        path, _, cls = rest.partition(":")
        img = Image.open(path).convert("RGB")
        w, h = img.size
        s = 256 / min(w, h)
        img = img.resize((round(w * s), round(h * s)), Image.BICUBIC)
        w, h = img.size
        img = img.crop(((w - SIDE) // 2, (h - SIDE) // 2, (w - SIDE) // 2 + SIDE, (h - SIDE) // 2 + SIDE))
        x = ((torch.from_numpy(np.asarray(img, np.float32) / 255).permute(2, 0, 1)[None] - mean) / std).to(dev)
        examples.append(dict(id=ex_id, img=img, x=x, cls=int(cls) if cls else None))

    # Grad-CAM first: HiLRP's patches are class-level and process-wide.
    for ex in examples:
        x = ex["x"].clone().requires_grad_(True)
        feat = model.forward_features(x)                 # Swin: [1, 7, 7, C]
        feat.retain_grad()
        logits = model.forward_head(feat)
        t = ex["cls"] if ex["cls"] is not None else int(logits[0].argmax())
        ex["cls"] = t
        ex["prob"] = float(logits[0].softmax(-1)[t])
        model.zero_grad(set_to_none=True)
        logits[0, t].backward()
        A, G = feat[0].permute(2, 0, 1), feat.grad[0].permute(2, 0, 1)
        ex["gradcam"] = F.relu((G.mean((1, 2), keepdim=True) * A).sum(0)).detach().cpu().numpy()

    from hilrp.swin_lxt import attribute_swin
    meta = []
    for ex in examples:
        r = attribute_swin(model, ex["x"], target=ex["cls"], gamma=a.gamma)
        maps = dict((n, m.numpy()) for n, m in r["stage_maps"])
        sums = dict(r["stage_sums"])
        ex["img"].resize((OUT, OUT), Image.BICUBIC).save(f"{a.out}/{ex['id']}_input.jpg", quality=90)
        overlay(ex["gradcam"], signed=False, nearest=False).save(f"{a.out}/{ex['id']}_gradcam.png", optimize=True)
        steps = [("final_7", "Class evidence at the last stage", "7 x 7 tokens"),
                 ("stage3_in_7", "Into stage 4", "7 x 7 tokens"),
                 ("stage2_in_14", "Into stage 3", "14 x 14 tokens"),
                 ("stage1_in_28", "Into stage 2", "28 x 28 tokens"),
                 ("tokens_56", "Patch tokens", "56 x 56 tokens")]
        frames = []
        for key, title, res in steps:
            overlay(maps[key]).save(f"{a.out}/{ex['id']}_{key}.png", optimize=True)
            frames.append(dict(key=key, title=title, res=res, file=f"{ex['id']}_{key}.png", kept=round(sums[key], 3)))
        pm = r["pixel_map"].numpy()
        overlay(pm, nearest=False).save(f"{a.out}/{ex['id']}_pixels.png", optimize=True)
        frames.append(dict(key="pixels", title="Pixels", res="224 x 224 pixels", file=f"{ex['id']}_pixels.png",
                           kept=round(float(pm.sum() / r["logit"]), 3)))
        meta.append(dict(id=ex["id"], label=label_of(ex["cls"]), cls=ex["cls"], prob=round(ex["prob"], 3),
                         logit=round(r["logit"], 3), input=f"{ex['id']}_input.jpg",
                         gradcam=f"{ex['id']}_gradcam.png", frames=frames))
        print(ex["id"], meta[-1]["label"], [(f["key"], f["kept"]) for f in frames])
    json.dump(dict(model=a.model, gamma=a.gamma, examples=meta), open(f"{a.out}/flow.json", "w"), indent=1)


if __name__ == "__main__":
    main()
