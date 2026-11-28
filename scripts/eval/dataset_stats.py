#!/usr/bin/env python
"""Dataset statistics for the revision (R1.4): what each evaluation set contains.

Reads the same caches and the same record adapter (`groups_of`) as
scene_eval.py, so the numbers describe exactly the images that were evaluated.
Every set is used in full; nothing is sampled, except the ImageNet-S
development split, of which every 9th image (part 0/9) is used for choosing
HiLRP's settings.

Per dataset it reports: images, distinct target classes (ImageNet ids reachable
by any annotated group), annotated groups per image, the share of images with
2+ groups, the target region's area (fraction of the 224 x 224 input covered by
its mask or box union: median, quartiles, share below 5% and 20%), and the
offset of the region's centroid from the image centre (0 centre, 1 corner).

    python scripts/eval/dataset_stats.py --datasets imagenets_full dev voc
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.eval.scene_eval import DATA, SIDE, groups_of, iter_records, shard_paths  # noqa: E402


def stats(dataset, part, n_parts):
    n, classes, n_groups, areas, offsets, instances = 0, set(), [], [], [], []
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    for _, rec in iter_records(shard_paths(dataset), part, n_parts, 0):
        groups, _ = groups_of(rec)
        n += 1
        n_groups.append(len(groups))
        for _, ids, region, n_inst in groups:
            classes.update(ids)
            instances.append(n_inst)
            a = region.mean()
            areas.append(a)
            if a > 0:
                cy, cx = yy[region].mean() / SIDE, xx[region].mean() / SIDE
                offsets.append(np.hypot(cx - 0.5, cy - 0.5) / np.hypot(0.5, 0.5))
    areas, n_groups = np.array(areas), np.array(n_groups)
    q1, med, q3 = np.percentile(areas, [25, 50, 75])
    return {"dataset": dataset, "images": n, "classes": len(classes),
            "groups/img": float(n_groups.mean()), "multi-group": float((n_groups >= 2).mean()),
            "instances/group": float(np.mean(instances)),
            "area median": med, "area IQR": f"{q1:.3f}-{q3:.3f}",
            "area<5%": float((areas < 0.05).mean()), "area<20%": float((areas < 0.2).mean()),
            "centroid offset": float(np.median(offsets))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=sorted(DATA))
    a = ap.parse_args()
    rows = []
    for ds in a.datasets:
        try:
            part, n_parts = (0, 9) if ds == "dev" else (0, 1)
            rows.append(stats(ds, part, n_parts))
            print(rows[-1], flush=True)
        except FileNotFoundError as e:
            print(f"skip {ds}: {e}")
    if rows:
        keys = list(rows[0])
        print("\n| " + " | ".join(keys) + " |\n" + "|---" * len(keys) + "|")
        for r in rows:
            print("| " + " | ".join(f"{r[k]:.3f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + " |")


if __name__ == "__main__":
    main()
