#!/usr/bin/env python
"""Controlled object-scale sweep: when the class evidence is a small region.

Reviewer request (PR-D-26-13952, R1.2): show where explanation methods lose
spatial precision. A method whose map is an upsampled coarse grid (Grad-CAM on
Swin-B: 7x7, one cell per 32x32 px) cannot localize evidence smaller than its
cell, however good its peak is on large objects. Real data confounds object
size with everything else, so this builds the controlled version.

Each source object is a single-instance ImageNet-S object (cut out with its
pixel mask). It is resized so that its longer side is `scale` x 224 px and
pasted at a seeded random position into a background built from a photo of
a DIFFERENT class (another ImageNet-S image). --background photo keeps that
photo as it is (natural clutter, but the model then tends to recognize the
background class); --background blur (default) blurs it heavily so the pasted
object is the only class evidence in an otherwise natural colour layout.
The record's region is the pasted mask; the target is the source class. The
same source/background/position is used at every scale, so the scales differ
only in object size.

Records follow the ImageNet-S cache format (scripts/data/cache_imagenets_hard.py)
plus metadata "scale" and "source"; the model's accuracy is stored per scale by
scene_eval.py, so results can be split into recognized / not recognized.

Usage:  python scripts/data/make_scale_sweep.py --cache data/ImageNetS/cache_hard.pt \
            --n 300 --out data/ImageNetS/scale_sweep.pt
"""
import argparse
import random

import numpy as np
import torch
from PIL import Image

SIDE = 224
SCALES = (1.0, 0.6, 0.4, 0.25, 0.15, 0.1)


def unpack(packed):
    return np.unpackbits(np.asarray(packed, dtype=np.uint8))[:SIDE * SIDE].reshape(SIDE, SIDE).astype(bool)


def build(cache, n, out, seed, background="blur"):
    from PIL import ImageFilter
    data = torch.load(cache, weights_only=False)
    rng = random.Random(seed)
    sources = [r for r in data if r["metadata"].get("n_instances", 1) == 1 and r["metadata"]["area_frac"] >= 0.05]
    rng.shuffle(sources)
    sources = sources[:n]
    records = []
    for si, src in enumerate(sources):
        mask = unpack(src["metadata"]["mask"])
        ys, xs = np.nonzero(mask)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        obj = src["image"].permute(1, 2, 0).numpy()[y0:y1, x0:x1]
        m = mask[y0:y1, x0:x1]
        while True:
            bg = rng.choice(data)
            if bg["label"] != src["label"]:
                break
        u, v = rng.random(), rng.random()                       # position, shared by all scales
        for s in SCALES:
            h, w = m.shape
            f = s * SIDE / max(h, w)
            nh, nw = max(int(round(h * f)), 2), max(int(round(w * f)), 2)
            o = np.array(Image.fromarray(obj).resize((nw, nh), Image.BILINEAR))
            mm = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((nw, nh), Image.NEAREST)) > 127
            top, left = int(u * (SIDE - nh)), int(v * (SIDE - nw))
            canvas = bg["image"].permute(1, 2, 0).numpy().copy()
            if background == "blur":
                canvas = np.array(Image.fromarray(canvas).filter(ImageFilter.GaussianBlur(12)))
            region = canvas[top:top + nh, left:left + nw]
            region[mm] = o[mm]
            full = np.zeros((SIDE, SIDE), bool)
            full[top:top + nh, left:left + nw] = mm
            yy, xx = np.nonzero(full)
            offset = float(np.hypot(xx.mean() / SIDE - 0.5, yy.mean() / SIDE - 0.5) / np.hypot(0.5, 0.5))
            records.append({
                "image": torch.from_numpy(canvas).permute(2, 0, 1).contiguous(),
                "label": src["label"],
                "metadata": {"img_name": f"{src['metadata']['img_name']}@{s}", "source": si, "scale": s,
                             "background": bg["metadata"]["img_name"], "background_mode": background,
                             "mask": torch.from_numpy(np.packbits(full.ravel())),
                             "area_frac": float(full.mean()), "centroid_offset": offset,
                             "n_instances": 1, "stratum": f"scale_{s}"},
            })
    torch.save(records, out)
    print(f"Done: {len(sources)} objects x {len(SCALES)} scales = {len(records)} images -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/ImageNetS/cache_hard.pt")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", default="data/ImageNetS/scale_sweep.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--background", default="blur", choices=("blur", "photo"))
    a = ap.parse_args()
    build(a.cache, a.n, a.out, a.seed, a.background)
