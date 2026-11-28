#!/usr/bin/env python
"""Cache the full PASCAL VOC 2007 test set (4,952 images) with object boxes.

Reviewer request (PR-D-26-13952, R1.2): a second multi-object scene benchmark
next to COCO. VOC classes map onto ImageNet-1k through the COCO -> ImageNet map
(scripts/data/cache_coco.py), since every VOC class except person is a COCO
category: aeroplane -> airplane, motorbike -> motorcycle, sofa -> couch,
diningtable -> dining table, pottedplant -> potted plant, tvmonitor -> tv.
Person (no ImageNet class) and any unmapped object are kept as "other objects".
An image is kept when at least one mapped object is present; "difficult"
objects count as part of their class region.

Record format matches cache_coco.py, with box regions instead of masks:
  {"image": uint8 (3,224,224), resized without cropping, "label": -1,
   "metadata": {"img_name", "bboxes", "categories": {coco name: {"imagenet_ids",
                "bboxes", "n_instances", "area_frac"}}, "other_mask",
                "n_mapped_categories", "n_objects", "centroid_offset", "area_frac"}}

Usage:  python scripts/data/cache_voc.py --root /tmp/VOCdevkit/VOC2007 \
            --map data/COCO/coco_to_imagenet.json --out /tmp/voc/cache_voc_test.pt
"""
import argparse
import json
import os
import xml.etree.ElementTree as ET

import numpy as np
import torch
from PIL import Image

SIDE = 224
VOC_TO_COCO = {
    "aeroplane": "airplane", "bicycle": "bicycle", "bird": "bird", "boat": "boat", "bottle": "bottle",
    "bus": "bus", "car": "car", "cat": "cat", "chair": "chair", "cow": "cow",
    "diningtable": "dining table", "dog": "dog", "horse": "horse", "motorbike": "motorcycle",
    "pottedplant": "potted plant", "sheep": "sheep", "sofa": "couch", "train": "train",
    "tvmonitor": "tv",
}


def box_mask(bboxes):
    m = np.zeros((SIDE, SIDE), bool)
    for x0, y0, x1, y1 in bboxes:
        m[int(np.floor(y0 * SIDE)):int(np.ceil(y1 * SIDE)), int(np.floor(x0 * SIDE)):int(np.ceil(x1 * SIDE))] = True
    return m


def build(root, map_path, out_path):
    cmap = json.load(open(map_path))
    ids = [l.strip() for l in open(os.path.join(root, "ImageSets", "Main", "test.txt")) if l.strip()]
    records = []
    for k, iid in enumerate(ids):
        ann = ET.parse(os.path.join(root, "Annotations", f"{iid}.xml")).getroot()
        W = float(ann.find("size/width").text)
        H = float(ann.find("size/height").text)
        cats, other_boxes, n_obj = {}, [], 0
        for obj in ann.findall("object"):
            n_obj += 1
            b = obj.find("bndbox")
            box = [(float(b.find("xmin").text) - 1) / W, (float(b.find("ymin").text) - 1) / H,
                   float(b.find("xmax").text) / W, float(b.find("ymax").text) / H]
            box = [min(max(v, 0.0), 1.0) for v in box]
            coco = VOC_TO_COCO.get(obj.find("name").text.strip())
            if coco is None or coco not in cmap:
                other_boxes.append(box)
                continue
            c = cats.setdefault(coco, {"imagenet_ids": cmap[coco]["imagenet_ids"], "bboxes": []})
            c["bboxes"].append(box)
        if not cats:
            continue
        union = np.zeros((SIDE, SIDE), bool)
        for c in cats.values():
            c["n_instances"] = len(c["bboxes"])
            m = box_mask(c["bboxes"])
            c["area_frac"] = float(m.mean())
            union |= m
        ys, xs = np.nonzero(union)
        offset = float(np.hypot(xs.mean() / SIDE - 0.5, ys.mean() / SIDE - 0.5) / np.hypot(0.5, 0.5))
        img = Image.open(os.path.join(root, "JPEGImages", f"{iid}.jpg")).convert("RGB")
        img = torch.from_numpy(np.array(img.resize((SIDE, SIDE), Image.BILINEAR))).permute(2, 0, 1)
        records.append({
            "image": img.contiguous(),
            "label": -1,
            "metadata": {
                "img_name": f"{iid}.jpg",
                "bboxes": [b for c in cats.values() for b in c["bboxes"]],
                "categories": cats,
                "other_mask": torch.from_numpy(np.packbits(box_mask(other_boxes).ravel())),
                "n_mapped_categories": len(cats),
                "n_objects": n_obj,
                "centroid_offset": offset,
                "area_frac": float(union.mean()),
            },
        })
        if (k + 1) % 1000 == 0:
            print(f"  read {k + 1}/{len(ids)}", flush=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(records, out_path)
    multi = sum(r["metadata"]["n_mapped_categories"] >= 2 for r in records)
    print(f"Done: {len(records)} of {len(ids)} test images have a mapped object ({multi} with >=2 classes) -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="VOCdevkit/VOC2007")
    ap.add_argument("--map", default="data/COCO/coco_to_imagenet.json")
    ap.add_argument("--out", default="data/VOC/cache_voc_test.pt")
    a = ap.parse_args()
    build(os.path.expanduser(a.root), a.map, a.out)
