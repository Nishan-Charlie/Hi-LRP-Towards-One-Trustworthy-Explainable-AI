#!/usr/bin/env python
"""Build a stratified "hard" ImageNet-S split with pixel-accurate masks.

Reviewer request (PR-D-26-13952, R1.4): the original ImageNet-S cache is the
first N images of the validation stream, so it inherits ImageNet's large,
centred objects, and its ground truth is the box around the mask. This split
draws from all 12,419 ImageNet-S919 validation images and balances three
factors the reviewer names -- object scale, object position and the number of
instances -- so that each of the 12 strata is equally represented:

  area      small (< 10% of the image), medium (10-35%), large (> 35%)
  position  central (centroid within 0.2 of the image centre, as a fraction of
            the half-diagonal) or off-centre
  instances one connected component of the class mask, or several

Images come from the ImageNet validation set (any local copy with one folder
per WordNet id); masks from the ImageNet-S919 release (label = R + 256 * G).
Selection is seeded and capped per class within each stratum, so no class
dominates. Correctly and incorrectly classified images are both kept; the
evaluation reports them separately.

Each record:
  {"image": uint8 tensor (3,224,224), resized without cropping,
   "label": ImageNet-1k index of the ImageNet-S (mask) class,
   "metadata": {"img_name", "wnid", "mask": packed bool (224*224), "other_mask",
                "bboxes": one box per connected component, in [0,1],
                "area_frac", "centroid_offset", "n_instances", "stratum"}}

Usage:  python scripts/data/cache_imagenets_hard.py --masks ImageNetS919.zip \
            --imagenet-val /storage/datasets/imagenet/val --per-stratum 100
"""
import argparse
import io
import os
import random
import zipfile
from collections import Counter, defaultdict

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

SIDE = 224
SPLITS = {"validation": "ImageNetS919/validation-segmentation/",
          # 9,190 masks on ImageNet TRAIN images (10 per class): a development set
          # disjoint from every test set, for choosing settings before testing
          "train-semi": "ImageNetS919/train-semi-segmentation/"}
IGNORE = 1000          # ImageNet-S "ignore" label
MIN_COMPONENT = 0.002  # components below 0.2% of the image are annotation specks


def decode(png_bytes):
    m = np.array(Image.open(io.BytesIO(png_bytes)).convert("RGB")).astype(np.int32)
    lab = m[..., 0] + 256 * m[..., 1]
    return np.array(Image.fromarray(lab.astype(np.int32)).resize((SIDE, SIDE), Image.NEAREST))


def stats(fg):
    area = float(fg.mean())
    ys, xs = np.nonzero(fg)
    offset = float(np.hypot(xs.mean() / SIDE - 0.5, ys.mean() / SIDE - 0.5) / np.hypot(0.5, 0.5))
    comp, n = ndimage.label(fg)
    boxes = []
    for k, sl in enumerate(ndimage.find_objects(comp), start=1):
        if (comp[sl] == k).sum() / fg.size < MIN_COMPONENT:
            continue
        boxes.append([sl[1].start / SIDE, sl[0].start / SIDE, sl[1].stop / SIDE, sl[0].stop / SIDE])
    return area, offset, max(len(boxes), 1), boxes


def stratum(area, offset, n_inst):
    a = "small" if area < 0.10 else ("medium" if area <= 0.35 else "large")
    p = "central" if offset < 0.2 else "offcentre"
    i = "single" if n_inst == 1 else "multi"
    return f"{a}/{p}/{i}"


def build(masks_zip, categories, val_dir, per_stratum, per_class, out_path, seed, split="validation"):
    PREFIX = SPLITS[split]
    from timm.data import ImageNetInfo
    info = ImageNetInfo()
    wnid_to_idx = {info.index_to_label_name(i): i for i in range(1000)}

    z = zipfile.ZipFile(masks_zip)
    names = sorted(n for n in z.namelist() if n.startswith(PREFIX) and n.endswith(".png"))
    # ImageNet-S ids are 1-based line numbers of the official category list
    # (LUSSeg/ImageNet-S, data/categories/ImageNetS_categories_im919.txt).
    sid = {w.strip(): k for k, w in enumerate(open(categories).read().split(), start=1)}
    assert len(sid) == 919, len(sid)
    rows = []
    for k, n in enumerate(names):
        rows.append((n, n.split("/")[2], decode(z.read(n))))
        if (k + 1) % 2000 == 0:
            print(f"  read {k+1}/{len(names)} masks", flush=True)

    pool = defaultdict(list)
    for n, wnid, lab in rows:
        if wnid not in sid or wnid not in wnid_to_idx:
            continue
        fg = lab == sid[wnid]
        if fg.mean() < MIN_COMPONENT:
            continue
        area, offset, n_inst, boxes = stats(fg)
        other = (lab != 0) & (lab != IGNORE) & ~fg
        pool[stratum(area, offset, n_inst)].append(
            (n, wnid, fg, other, area, offset, n_inst, boxes))
    print("available per stratum:", {k: len(v) for k, v in sorted(pool.items())})

    # ImageNet-S re-files some validation images under a different class than the
    # official label, so an image not in its ImageNet-S folder is located by file
    # name (index built on first need); the mask's class is the target.
    where = {}

    def locate(wnid, fname):
        direct = os.path.join(val_dir, wnid, fname)
        if os.path.exists(direct):
            return direct
        if not where:
            where.update({f: os.path.join(val_dir, d, f) for d in os.listdir(val_dir)
                          if os.path.isdir(os.path.join(val_dir, d)) for f in os.listdir(os.path.join(val_dir, d))})
        return where[fname]
    rng = random.Random(seed)
    records = []
    for st in sorted(pool):
        cand = pool[st][:]
        rng.shuffle(cand)
        taken, per = [], Counter()
        for c in cand:
            if not per_stratum:                   # --per-stratum 0: the full set
                taken.append(c)
                continue
            if per[c[1]] < per_class:
                taken.append(c)
                per[c[1]] += 1
            if len(taken) == per_stratum:
                break
        for n, wnid, fg, other, area, offset, n_inst, boxes in taken:
            fname = os.path.basename(n)[:-4] + ".JPEG"
            path = locate(wnid, fname)
            img = Image.open(path).convert("RGB")
            arr = torch.from_numpy(np.array(img.resize((SIDE, SIDE), Image.BILINEAR))).permute(2, 0, 1)
            records.append({
                "image": arr.contiguous(),
                "label": wnid_to_idx[wnid],
                "metadata": {"img_name": fname, "wnid": wnid,
                             "official_label": wnid_to_idx[os.path.basename(os.path.dirname(path))],
                             "mask": torch.from_numpy(np.packbits(fg.ravel())),
                             "other_mask": torch.from_numpy(np.packbits(other.ravel())),
                             "bboxes": boxes, "area_frac": area, "centroid_offset": offset,
                             "n_instances": n_inst, "stratum": st},
            })
        print(f"  {st:28s} took {len(taken):4d} of {len(pool[st])}", flush=True)
    torch.save(records, out_path)
    relabelled = sum(r["label"] != r["metadata"]["official_label"] for r in records)
    print(f"Done: {len(records)} images, {len({r['label'] for r in records})} classes, "
          f"{relabelled} whose ImageNet-S class differs from the official label -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", required=True, help="ImageNetS919 release zip")
    ap.add_argument("--categories", required=True, help="ImageNetS_categories_im919.txt")
    ap.add_argument("--imagenet-val", required=True, help="ImageNet val (or train, for --split train-semi), one folder per wnid")
    ap.add_argument("--split", default="validation", choices=sorted(SPLITS))
    ap.add_argument("--per-stratum", type=int, default=100, help="0 = every image (full ImageNet-S919 val)")
    ap.add_argument("--per-class", type=int, default=2)
    ap.add_argument("--out", default="data/ImageNetS/cache_hard.pt")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    build(os.path.expanduser(a.masks), os.path.expanduser(a.categories), a.imagenet_val, a.per_stratum, a.per_class, a.out, a.seed, a.split)
