#!/usr/bin/env python
"""Cache ObjectNet images that have Borji's object boxes, for the classes that map onto ImageNet-1k.

Reviewer request (PR-D-26-13952, R1.2): evaluate on real-world scenes whose
objects appear at unusual viewpoints, rotations and backgrounds, away from
ImageNet's photographic conventions. ObjectNet (Barbu et al., NeurIPS 2019) was
collected to remove exactly those biases, and 113 of its classes map onto
ImageNet-1k, so the standard ImageNet checkpoints apply unchanged. Object boxes
come from Borji (2020, "ObjectNet Dataset: Reanalysis and Correction").

ObjectNet ships as one 184 GB zip. Only the needed images are fetched, over
HTTP range requests (remotezip), in parallel; each worker opens its own
connection. By default every annotated image of the mapped classes is cached
(--per-class 0); --per-class N draws a seeded N per class instead.

Output is sharded (shard_00000.pt, ...) so the full set never has to sit in one
file; the run resumes from the shards already written. --seed-from imports
records cached by an earlier single-file run, so they are not fetched twice.

License: ObjectNet may never be used to tune model parameters (we only
evaluate), and any ObjectNet image shown on the web must keep its 1-pixel red
border. The border is removed here only for inference, as the dataset's
instructions require; figures must be made from the original images.

Each record:
  {"image":  uint8 tensor (3,224,224), border removed, resized without cropping,
   "label":  -1 (the target is chosen per model at evaluation time from imagenet_ids),
   "metadata": {"img_name", "objectnet_label", "folder", "imagenet_ids": [...],
                "bboxes": [[x0,y0,x1,y1], ...] in [0,1],
                "area_frac", "centroid_offset"}}

Usage:  python scripts/data/cache_objectnet.py --annotations Annotations.zip \
            --out-dir /tmp/hilrp-e21283/objectnet --workers 12
"""
import argparse
import glob
import io
import json
import os
import random
import threading
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

URL = "https://objectnet.dev/downloads/objectnet-1.0.zip"
DATA_PWD = b"objectnetisatestset"   # published on objectnet.dev/download.html
ANN_PWD = b"objectnet1234"          # published in Borji's ObjectNetReanalysis README
SIDE = 224
RETRIES = 15                            # with back-off up to 60 s, about 10 minutes per image


def read_boxes(ann_zip):
    """{folder: {file name: [[x0,y0,x1,y1], ...]}} in original pixels."""
    z = zipfile.ZipFile(ann_zip)
    z.setpassword(ANN_PWD)
    out = {}
    for name in z.namelist():
        if not name.endswith(".txt"):
            continue
        boxes = defaultdict(list)
        for line in z.read(name).decode(errors="replace").splitlines():
            parts = line.split()
            if len(parts) == 5:
                boxes[parts[0]].append([float(v) for v in parts[1:]])
        out[os.path.basename(name)[:-4]] = dict(boxes)
    return out


def imagenet_ids(z):
    """{ObjectNet label: [ImageNet-1k indices in the torchvision/timm order]}."""
    o2i = json.loads(z.read("objectnet-1.0/mappings/objectnet_to_imagenet_1k.json", pwd=DATA_PWD))
    names = z.read("objectnet-1.0/mappings/imagenet_to_label_2012_v2", pwd=DATA_PWD).decode().splitlines()
    p2i = json.loads(z.read("objectnet-1.0/mappings/pytorch_to_imagenet_2012_id.json", pwd=DATA_PWD))
    label_to_2012 = {n.strip(): i for i, n in enumerate(names)}
    id2012_to_pytorch = {v: int(k) for k, v in p2i.items()}
    out = {}
    for label, joined in o2i.items():
        ids = [id2012_to_pytorch[label_to_2012[n.strip()]] for n in joined.split(";")]
        out[label] = sorted(ids)
    return out


def make_record(raw, folder, label, fname, ids, boxes):
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    img = img.crop((1, 1, img.width - 1, img.height - 1))     # drop the red border
    W, H = img.size
    bb = [[min(max((x0 - 1) / W, 0), 1), min(max((y0 - 1) / H, 0), 1),
           min(max((x1 - 1) / W, 0), 1), min(max((y1 - 1) / H, 0), 1)]
          for x0, y0, x1, y1 in boxes]
    mask = np.zeros((SIDE, SIDE), bool)
    for x0, y0, x1, y1 in bb:
        mask[int(y0 * SIDE):int(np.ceil(y1 * SIDE)), int(x0 * SIDE):int(np.ceil(x1 * SIDE))] = True
    ys, xs = np.nonzero(mask)
    offset = float(np.hypot(xs.mean() / SIDE - 0.5, ys.mean() / SIDE - 0.5) / np.hypot(0.5, 0.5)) if len(xs) else float("nan")
    arr = torch.from_numpy(np.array(img.resize((SIDE, SIDE), Image.BILINEAR))).permute(2, 0, 1)
    return {
        "image": arr.contiguous(),
        "label": -1,
        "metadata": {"img_name": fname, "folder": folder, "objectnet_label": label,
                     "imagenet_ids": ids, "bboxes": bb,
                     "area_frac": float(mask.mean()), "centroid_offset": offset},
    }


def build(ann_zip, per_class, out_dir, seed, workers, shard_size, seed_from):
    from remotezip import RemoteZip

    os.makedirs(out_dir, exist_ok=True)
    boxes = read_boxes(ann_zip)
    shards = sorted(glob.glob(os.path.join(out_dir, "shard_*.pt")))
    done = set()
    for s in shards:
        done |= {r["metadata"]["img_name"] for r in torch.load(s, weights_only=True)}
    pending = []
    if seed_from and os.path.exists(seed_from):
        pending = [r for r in torch.load(seed_from, weights_only=True) if r["metadata"]["img_name"] not in done]
        done |= {r["metadata"]["img_name"] for r in pending}
    print(f"resuming: {len(done)} cached ({len(pending)} imported from {seed_from})", flush=True)

    with RemoteZip(URL) as z:
        folder_label = json.loads(z.read("objectnet-1.0/mappings/folder_to_objectnet_label.json", pwd=DATA_PWD))
        ids = imagenet_ids(z)
        members = {i.filename for i in z.infolist() if i.filename.endswith(".png")}
    rng = random.Random(seed)
    plan = []
    for folder, label in sorted(folder_label.items()):
        if label not in ids or folder not in boxes:
            continue
        files = sorted(f for f in boxes[folder] if f"objectnet-1.0/images/{folder}/{f}" in members)
        rng.shuffle(files)
        plan += [(folder, label, f) for f in (files[:per_class] if per_class else files)]
    total = len(plan)
    plan = [p for p in plan if p[2] not in done]
    print(f"{total} images planned over {len({p[0] for p in plan}) or 'all'} classes; {len(plan)} to fetch", flush=True)

    lock = threading.Lock()
    local = threading.local()
    state = {"next_shard": len(shards), "buffer": pending, "n": len(done)}

    def flush(force=False):
        while len(state["buffer"]) >= shard_size or (force and state["buffer"]):
            chunk, state["buffer"] = state["buffer"][:shard_size], state["buffer"][shard_size:]
            torch.save(chunk, os.path.join(out_dir, f"shard_{state['next_shard']:05d}.pt"))
            state["next_shard"] += 1

    def fetch(item):
        folder, label, fname = item
        for attempt in range(RETRIES):
            try:
                if getattr(local, "z", None) is None:
                    local.z = RemoteZip(URL)          # inside the try: the server's DNS fails now and then
                raw = local.z.read(f"objectnet-1.0/images/{folder}/{fname}", pwd=DATA_PWD)
                break
            except Exception as exc:          # transient HTTP or DNS errors: wait, reconnect and retry
                local.z = None
                if attempt == RETRIES - 1:
                    print(f"  giving up on {folder}/{fname}: {exc}", flush=True)
                    return
                time.sleep(min(60, 2 ** attempt))
        try:
            rec = make_record(raw, folder, label, fname, ids[label], boxes[folder][fname])
        except Exception as exc:              # a corrupt image must not stop the run
            print(f"  skipping {folder}/{fname}: {exc}", flush=True)
            return
        with lock:
            state["buffer"].append(rec)
            state["n"] += 1
            if state["n"] % 250 == 0:
                print(f"  cached {state['n']}/{total}", flush=True)
            flush()

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(fetch, plan))
    flush(force=True)
    print(f"Done: {state['n']} images in {state['next_shard']} shards -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True, help="Borji's Annotations.zip")
    ap.add_argument("--per-class", type=int, default=0, help="0 = every annotated image")
    ap.add_argument("--out-dir", default="data/ObjectNet")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--shard-size", type=int, default=250)
    ap.add_argument("--seed-from", default=None, help="single-file cache from an earlier run")
    a = ap.parse_args()
    build(os.path.expanduser(a.annotations), a.per_class, os.path.expanduser(a.out_dir), a.seed,
          a.workers, a.shard_size, a.seed_from and os.path.expanduser(a.seed_from))
