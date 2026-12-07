#!/usr/bin/env python
"""The seeded 1,000-image ImageNet-S sample used by every subset experiment of the revision
(benchmark grid, conservation table, Shapley agreement, layer-wise trace, pretraining study).

Input: the full ImageNet-S validation cache (12,352 images) written by
  python scripts/data/cache_imagenets_hard.py --masks ImageNetS919.zip \
      --categories ImageNetS_categories_im919.txt --imagenet-val <ImageNet val> --per-stratum 0 \
      --out cache_full.pt

  python scripts/data/make_sample1000.py cache_full.pt data/ImageNetS/sample1000.pt

random.Random(0).sample of 1,000 indices, sorted; each record keeps its index in the full set as
metadata["full_index"]. The result covers 614 classes, median object area 0.233.
"""
import os
import random
import sys

import torch


def main():
    src, dst = sys.argv[1], sys.argv[2]
    d = torch.load(src, map_location="cpu", weights_only=True)   # same record types the evaluation scripts load
    assert len(d) == 12352, f"expected the full ImageNet-S validation cache, got {len(d)} records"
    idx = sorted(random.Random(0).sample(range(len(d)), 1000))
    s = [{**d[k], "metadata": {**d[k]["metadata"], "full_index": k}} for k in idx]
    for r in s:
        r["image"] = r["image"].clone()
    torch.save(s, dst + ".tmp")
    os.replace(dst + ".tmp", dst)
    area = sorted(r["metadata"]["area_frac"] for r in s)[500]
    print(f"{dst}: {len(s)} images, {len({r['label'] for r in s})} classes, median area {area:.3f}")


if __name__ == "__main__":
    main()
