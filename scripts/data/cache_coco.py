#!/usr/bin/env python
"""Cache a COCO val2017 subset for multi-object, cluttered-scene localization.

Reviewer request (PR-D-26-13952, R1.2/R1.4): evaluate beyond ImageNet-S's large,
centered single objects. COCO scenes are cluttered and multi-object, and COCO
gives instance masks, so we can ask a question the Pointing Game on ImageNet-S
cannot: when several objects are present, does the map point at the object of
the class being explained, or at another one?

The models are the standard ImageNet-1k checkpoints, not retrained, so a COCO
category is usable only when ImageNet has classes for it. The mapping is built
from WordNet: each COCO category names one or more root synsets, and an
ImageNet class belongs to the category when a root is among its hypernyms. The
roots are listed in COCO_ROOTS below and the resulting map is written to JSON
and printed for review. COCO categories with no ImageNet counterpart (person,
giraffe, frisbee, kite -- ImageNet's "kite" is a bird of prey) are kept only as
"other objects" in the scene.

Each record:
  {"image":  uint8 tensor (3,224,224), resized without cropping,
   "label":  -1 (the target is chosen per model at evaluation time),
   "metadata": {
       "img_name", "coco_id",
       "bboxes":      union of all mapped-category boxes, [x0,y0,x1,y1] in [0,1],
       "categories":  {coco_name: {"imagenet_ids": [...], "bboxes": [...],
                                   "mask": packed bool (224*224), "area_frac": float,
                                   "n_instances": int}},
       "other_mask":  packed bool, every annotated non-mapped object,
       "n_mapped_categories", "n_objects", "centroid_offset", "area_frac"}}

Images are kept when at least one mapped category has an instance covering at
least --min-area of the image (smaller objects are a few pixels at 224 px).

The models never saw COCO, so train2017 (118k images) is as unseen as val2017
and gives a far larger evaluation pool; --split selects it. With --shard-size N
the records are written as <out-dir>/shard_00000.pt, ... every N images, so
the train split never has to fit in memory.

Usage:  python scripts/data/cache_coco.py --root ~/hilrp-data/coco --out data/COCO/cache_coco.pt
        python scripts/data/cache_coco.py --root /storage/datasets/coco --split train2017             --out-dir /tmp/coco_train --shard-size 2000
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image

# COCO category -> WordNet root synsets. An ImageNet class maps to the category
# when one of these roots is among its hypernyms (or is the class itself).
COCO_ROOTS = {
    "bicycle": ["bicycle.n.01"],
    "car": ["car.n.01"],
    "motorcycle": ["motorcycle.n.01", "minibike.n.01"],
    "airplane": ["airplane.n.01"],
    "bus": ["bus.n.01"],
    "train": ["train.n.01", "locomotive.n.01", "passenger_car.n.01", "freight_car.n.01"],
    "truck": ["truck.n.01"],
    "boat": ["boat.n.01", "ship.n.01"],
    "traffic light": ["traffic_light.n.01"],
    "stop sign": ["street_sign.n.01"],
    "parking meter": ["parking_meter.n.01"],
    "bench": ["park_bench.n.01"],
    "bird": ["bird.n.01"],
    "cat": ["domestic_cat.n.01"],
    "dog": ["dog.n.01"],
    "horse": ["horse.n.01"],
    "sheep": ["sheep.n.01"],
    "cow": ["cattle.n.01"],
    "elephant": ["elephant.n.01"],
    "bear": ["bear.n.01"],
    "zebra": ["zebra.n.01"],
    "backpack": ["backpack.n.01"],
    "umbrella": ["umbrella.n.01"],
    "handbag": [],
    "tie": ["necktie.n.01"],
    "skis": ["ski.n.01"],
    "sports ball": ["ball.n.01"],
    "tennis racket": ["racket.n.04"],
    "bottle": ["bottle.n.01"],
    "wine glass": ["wineglass.n.01", "goblet.n.01"],
    "cup": ["cup.n.01", "mug.n.04"],
    "spoon": ["spoon.n.01"],
    "bowl": ["bowl.n.03", "bowl.n.04"],
    "banana": ["banana.n.02"],
    "apple": ["apple.n.01"],
    "sandwich": ["cheeseburger.n.01"],
    "orange": ["orange.n.01"],
    "broccoli": ["broccoli.n.02"],
    "hot dog": ["hotdog.n.02"],
    "pizza": ["pizza.n.01"],
    "chair": ["chair.n.01"],
    "couch": ["sofa.n.01"],
    "potted plant": ["pot.n.04"],
    "bed": ["bed.n.01"],
    "dining table": ["dining_table.n.01"],
    "toilet": ["toilet_seat.n.01"],
    "tv": [],
    "laptop": ["laptop.n.01", "notebook.n.02"],
    "mouse": ["mouse.n.04"],
    "remote": ["remote_control.n.01"],
    "keyboard": ["computer_keyboard.n.01"],
    "cell phone": ["cellular_telephone.n.01"],
    "microwave": ["microwave.n.02"],
    "toaster": ["toaster.n.02"],
    "sink": [],
    "refrigerator": [],
    "clock": ["clock.n.01"],
    "vase": ["vase.n.01"],
    "teddy bear": ["teddy.n.01"],
    "hair drier": ["hand_blower.n.01"],
}

# Manual corrections to the WordNet closure, by the first name in the ImageNet
# class description. ADD covers ImageNet classes whose WordNet parent is not the
# COCO root (a television is a "receiver", a washbasin a "vessel"); DROP removes
# classes WordNet files under a root but COCO annotates differently (COCO counts
# a minivan as a car and has no category for jugs or punching bags).
ADD = {
    "tv": ["television", "monitor", "screen"],
    "sink": ["washbasin"],
    "refrigerator": ["refrigerator"],
    "handbag": ["purse"],
    "motorcycle": ["motor scooter"],
    "airplane": ["warplane"],
    "car": ["minivan"],
}
DROP = {
    "truck": ["minivan"],
    "sports ball": ["punching bag"],
    "bottle": ["water jug", "whiskey jug"],
}

SIDE = 224


def build_map():
    from nltk.corpus import wordnet as wn
    from timm.data import ImageNetInfo
    info = ImageNetInfo()
    first = {i: info.index_to_description(i).split(",")[0].strip() for i in range(1000)}
    out = {}
    for cat, roots in COCO_ROOTS.items():
        root_syn = [wn.synset(r) for r in roots]
        ids = set()
        for i in range(1000):
            wnid = info.index_to_label_name(i)
            syn = wn.synset_from_pos_and_offset("n", int(wnid[1:]))
            closure = set(syn.closure(lambda s: s.hypernyms())) | {syn}
            if any(r in closure for r in root_syn):
                ids.add(i)
        for name in ADD.get(cat, []):
            hit = [i for i, f in first.items() if f == name]
            assert len(hit) == 1, f"ADD[{cat}]: {name!r} matched {hit}"
            ids.add(hit[0])
        ids -= {i for i, f in first.items() if f in DROP.get(cat, [])}
        ids = sorted(ids)
        if ids:
            out[cat] = {"imagenet_ids": ids,
                        "imagenet_names": [info.index_to_description(i) for i in ids]}
    return out


def pack(mask):
    return torch.from_numpy(np.packbits(mask.astype(bool).ravel()))


def build(root, out_path, map_path, min_area, limit, split="val2017", out_dir=None, shard_size=0):
    from pycocotools.coco import COCO

    if os.path.exists(map_path):
        cmap = json.load(open(map_path))
    else:
        cmap = build_map()
        os.makedirs(os.path.dirname(map_path), exist_ok=True)
        json.dump(cmap, open(map_path, "w"), indent=1)
    for cat, v in cmap.items():
        print(f"{cat:14s} {len(v['imagenet_ids']):3d}  {', '.join(v['imagenet_names'][:6])}"
              + (" ..." if len(v["imagenet_names"]) > 6 else ""))

    coco = COCO(os.path.join(root, "annotations", f"instances_{split}.json"))
    name_of = {c["id"]: c["name"] for c in coco.loadCats(coco.getCatIds())}
    records, n_total, n_multi, n_shards = [], 0, 0, 0

    def flush():
        nonlocal records, n_shards
        torch.save(records, os.path.join(out_dir, f"shard_{n_shards:05d}.pt"))
        n_shards += 1
        records = []

    for img_id in sorted(coco.getImgIds()):
        info = coco.loadImgs(img_id)[0]
        H, W = info["height"], info["width"]
        anns = [a for a in coco.loadAnns(coco.getAnnIds(imgIds=img_id, iscrowd=False))]
        if not anns:
            continue
        cats, other = {}, np.zeros((SIDE, SIDE), bool)
        for a in anns:
            m = coco.annToMask(a)
            m = np.array(Image.fromarray(m * 255).resize((SIDE, SIDE), Image.NEAREST)) > 0
            name = name_of[a["category_id"]]
            if name not in cmap:
                other |= m
                continue
            x, y, w, h = a["bbox"]
            c = cats.setdefault(name, {"mask": np.zeros((SIDE, SIDE), bool), "bboxes": [],
                                       "n_instances": 0, "max_inst_area": 0.0})
            c["mask"] |= m
            c["bboxes"].append([x / W, y / H, (x + w) / W, (y + h) / H])
            c["n_instances"] += 1
            c["max_inst_area"] = max(c["max_inst_area"], a["area"] / (H * W))
        cats = {k: v for k, v in cats.items() if v["max_inst_area"] >= min_area}
        if not cats:
            continue
        union = np.zeros((SIDE, SIDE), bool)
        for v in cats.values():
            union |= v["mask"]
        ys, xs = np.nonzero(union)
        offset = float(np.hypot(xs.mean() / SIDE - 0.5, ys.mean() / SIDE - 0.5) / np.hypot(0.5, 0.5))
        img = Image.open(os.path.join(root, split, info["file_name"])).convert("RGB")
        img = torch.from_numpy(np.array(img.resize((SIDE, SIDE), Image.BILINEAR))).permute(2, 0, 1)
        records.append({
            "image": img.contiguous(),
            "label": -1,
            "metadata": {
                "img_name": info["file_name"], "coco_id": img_id,
                "bboxes": [b for v in cats.values() for b in v["bboxes"]],
                "categories": {k: {"imagenet_ids": cmap[k]["imagenet_ids"], "bboxes": v["bboxes"],
                                   "mask": pack(v["mask"]), "area_frac": float(v["mask"].mean()),
                                   "n_instances": v["n_instances"]} for k, v in cats.items()},
                "other_mask": pack(other),
                "n_mapped_categories": len(cats),
                "n_objects": len(anns),
                "centroid_offset": offset,
                "area_frac": float(union.mean()),
            },
        })
        n_total += 1
        n_multi += len(cats) >= 2
        if n_total % 500 == 0:
            print(f"  cached {n_total}", flush=True)
        if shard_size and len(records) == shard_size:
            flush()
        if limit and n_total >= limit:
            break
    if shard_size:
        if records:
            flush()
        dest = f"{out_dir} ({n_shards} shards)"
    else:
        torch.save(records, out_path)
        dest = out_path
    print(f"Done: {n_total} images -> {dest} ({n_multi} with >=2 mapped categories)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder holding val2017/ and annotations/")
    ap.add_argument("--out", default="data/COCO/cache_coco.pt")
    ap.add_argument("--map", default="data/COCO/coco_to_imagenet.json")
    ap.add_argument("--min-area", type=float, default=0.01)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--split", default="val2017", help="val2017 or train2017")
    ap.add_argument("--out-dir", default=None, help="shard directory (with --shard-size)")
    ap.add_argument("--shard-size", type=int, default=0)
    a = ap.parse_args()
    if a.shard_size:
        assert a.out_dir, "--shard-size needs --out-dir"
        os.makedirs(a.out_dir, exist_ok=True)
    else:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
    build(os.path.expanduser(a.root), a.out, a.map, a.min_area, a.limit,
          a.split, a.out_dir and os.path.expanduser(a.out_dir), a.shard_size)
