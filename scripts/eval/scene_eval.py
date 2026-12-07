#!/usr/bin/env python
"""Localization and accuracy on complex scenes, one (dataset, model, method) per process.

Reviewer request (PR-D-26-13952, R1.2 / R1.4): evaluate on full, harder and more
diverse data than the first-N ImageNet-S cache, with the standard ImageNet
checkpoints unchanged. Every dataset is reduced to the same record format
(scripts/data/cache_*.py): a 224x224 uint8 image and one or more "groups", each
an object class with the ImageNet-1k indices that count as that class and its
ground-truth region (a pixel mask, or the union of its boxes).

Per image the script stores
  accuracy     top-1 / top-5 hit against the union of the groups' ImageNet ids
               (ImageNet-S: the class itself; ObjectNet also restricted to its
               113 mapped classes, the standard ObjectNet protocol)
  target       the explained class: the model's highest logit within the
               groups' ids, i.e. the present class the model is most confident
               in. The group holding it supplies the ground truth.
  pointing     argmax of the map inside the region: strict; with the 15 px
               tolerance of the standard Pointing Game (Zhang et al., 2018);
               and after the same Gaussian blur (8 px) for every method, so a
               pixel-resolution map and an upsampled 7x7 CAM compete on equal
               footing
  energy       share of positive relevance inside the region, and its excess
               over the region's area (what a uniform map scores)
  rma / rra    Relevance Mass Accuracy (stored as `energy`) and Relevance Rank
               Accuracy (Arras, Osman & Samek, Inf. Fusion 2022): the share of
               positive relevance inside the region, and the share of the K
               highest-relevance pixels inside it, K = region size. Neither
               depends on a single argmax pixel.
  precision    spatial precision, where an upsampled coarse map (Grad-CAM's
               7x7 grid on Swin is one cell per 32x32 px) must lose:
               prec_top1   share of the top 1% pixels inside the region
               halo        share of positive relevance in the 16 px ring just
                           outside the region, over the ring's area share
                           (1 = no different from elsewhere, 0 = no spill)
  ap           average precision of positive relevance as a pixel detector
  srg          faithfulness, Symmetric Relevance Gain (Bluecher, Vielhaben &
               Strodthoff, TMLR 2024): 16x16 patches, ranked by summed
               relevance, are replaced by a blurred copy of the image most-
               relevant-first (MoRF) and least-relevant-first (LeRF); SRG is
               the area between the two curves of the target probability.
               Raw probabilities: normalizing by the unperturbed probability
               explodes when that probability is small. Higher is better.
  distractor   (multi-object scenes) argmax on ANOTHER annotated object, and
               the share of positive relevance on other objects
  conservation sum of the pixel map over the explained logit (LRP family)
and the image's descriptors (object area, centroid offset, instances, stratum,
number of annotated classes), so every number can be stratified afterwards.

HiLRP and AttnLRP patch classes for the life of the process, so each method
runs in its own process; --part k/K splits a dataset across GPUs.

  python scripts/eval/scene_eval.py --dataset objectnet --model swin_base_patch4_window7_224 --method hilrp
  python scripts/eval/scene_eval.py --dataset coco_val  --model pvt_v2_b2 --method none   # accuracy only
"""
import argparse
import glob
import os
import sys
import time
import warnings

import numpy as np
import torch
from scipy import ndimage

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

SIDE = 224
TOL_PX = 15
HALO_PX = 16
SMOOTH_PX = 8          # one Gaussian blur, identical for every method, before a third pointing variant
DATA = {
    "imagenets_full": "/tmp/hilrp-e21283/imagenets/cache_full.pt",
    "imagenets_hard": "data/ImageNetS/cache_hard.pt",
    "coco_val": "data/COCO/cache_coco.pt",
    "coco_train": "/tmp/hilrp-e21283/coco_train/shard_*.pt",
    "objectnet": "/tmp/hilrp-e21283/objectnet/shard_*.pt",
    "scale_sweep": "data/ImageNetS/scale_sweep.pt",
    "dev": "/tmp/hilrp-e21283/imagenets/cache_dev_trainsemi.pt",
    "voc": "/tmp/hilrp-e21283/voc/cache_voc_test.pt",
}
METHODS = ("none", "hilrp", "attnlrp", "grad_cam", "smoothgrad", "integrated_gradients",
           "input_x_gradient", "center", "random", "edges",
           # added in the revision: every registry method that applies to all backbones,
           # and the ViT-only attention methods (rollout, GAE)
           "saliency", "gradient_shap", "grad_cam_plus_plus", "layercam", "hirescam", "xgradcam",
           "score_cam", "rise", "attention_rollout", "gae")
PATCH = 16
FLIP_STEPS = 15          # 0, 14, 28, ... 196 of the 14x14 patches replaced
IM_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IM_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ------------------------------------------------------------------ data
def shard_paths(dataset, override=None):
    pattern = override or DATA[dataset]
    paths = sorted(glob.glob(os.path.expanduser(pattern)))
    if not paths:
        raise FileNotFoundError(f"no cache for {dataset}: {pattern}")
    return paths


def iter_records(paths, part, n_parts, limit):
    """(global index, record) over all shards, keeping every n_parts-th image."""
    k = 0
    for p in paths:
        for rec in torch.load(p, map_location="cpu", weights_only=False):
            if limit and k >= limit:
                return
            if k % n_parts == part:
                yield k, rec
            k += 1


def unpack(packed):
    return np.unpackbits(np.asarray(packed, dtype=np.uint8))[:SIDE * SIDE].reshape(SIDE, SIDE).astype(bool)


def box_mask(bboxes):
    m = np.zeros((SIDE, SIDE), bool)
    for x0, y0, x1, y1 in bboxes:
        m[int(np.floor(y0 * SIDE)):int(np.ceil(y1 * SIDE)), int(np.floor(x0 * SIDE)):int(np.ceil(x1 * SIDE))] = True
    return m


def groups_of(rec):
    """[(name, imagenet ids, region mask, n_instances)], other-objects mask."""
    md = rec["metadata"]
    other = unpack(md["other_mask"]) if "other_mask" in md else np.zeros((SIDE, SIDE), bool)
    if "categories" in md:                                         # COCO / VOC
        gs = []
        for name, c in md["categories"].items():
            region = unpack(c["mask"]) if "mask" in c else box_mask(c["bboxes"])
            gs.append((name, list(c["imagenet_ids"]), region, c.get("n_instances", len(c["bboxes"]))))
        return gs, other
    if "imagenet_ids" in md:                                       # ObjectNet
        return [(md["objectnet_label"], list(md["imagenet_ids"]), box_mask(md["bboxes"]), len(md["bboxes"]))], other
    region = unpack(md["mask"]) if "mask" in md else box_mask(md["bboxes"])   # ImageNet-S
    return [(md.get("wnid", str(rec["label"])), [int(rec["label"])], region, md.get("n_instances", 1))], other


# ------------------------------------------------------------------ metrics
def average_precision(scores, region):
    order = np.argsort(-scores.ravel(), kind="stable")
    hit = region.ravel()[order]
    n_pos = int(hit.sum())
    if n_pos == 0 or n_pos == hit.size:
        return np.nan
    precision = np.cumsum(hit) / np.arange(1, hit.size + 1)
    return float((precision * hit).sum() / n_pos)


def score(pmap, region, others):
    py, px = np.unravel_index(np.argmax(pmap), pmap.shape)
    dist = ndimage.distance_transform_edt(~region)
    pos = np.clip(pmap, 0, None)
    total = pos.sum()
    area = float(region.mean())
    out = {
        "point": float(region[py, px]),
        "point_tol": float(dist[py, px] <= TOL_PX),
        "point_smooth": float(region[np.unravel_index(np.argmax(ndimage.gaussian_filter(pmap, SMOOTH_PX)), pmap.shape)]),
        "energy": float(pos[region].sum() / total) if total > 0 else np.nan,
        "ap": average_precision(pos, region),
        "area": area,
    }
    top1 = np.argpartition(-pmap.ravel(), pmap.size // 100)[:pmap.size // 100]
    out["prec_top1"] = float(region.ravel()[top1].mean())
    ring = (dist > 0) & (dist <= HALO_PX)
    out["halo"] = (float(pos[ring].sum() / total / ring.mean())
                   if total > 0 and ring.any() else np.nan)
    k = int(region.sum())
    if 0 < k < region.size:
        top = np.argpartition(-pmap.ravel(), k - 1)[:k]
        out["rra"] = float(region.ravel()[top].mean())
    else:
        out["rra"] = np.nan
    out["energy_excess"] = out["energy"] - area
    if others.any():
        out["distractor"] = float(others[py, px] and not region[py, px])
        out["energy_other"] = float(pos[others].sum() / total) if total > 0 else np.nan
        out["area_other"] = float(others.mean())
    else:
        out["distractor"] = out["energy_other"] = out["area_other"] = np.nan
    return out


def srg(model, x, pmap, t, blurred):
    """Symmetric Relevance Gain for one image; returns (srg, auc_morf, auc_lerf)."""
    g = SIDE // PATCH
    patch_r = pmap.reshape(g, PATCH, g, PATCH).sum((1, 3)).ravel()
    order = np.argsort(-patch_r, kind="stable")
    counts = np.linspace(0, g * g, FLIP_STEPS).round().astype(int)
    batch = []
    for ranking in (order, order[::-1]):                       # MoRF, LeRF
        for c in counts:
            m = np.zeros(g * g, bool)
            m[ranking[:c]] = True
            m = torch.from_numpy(np.kron(m.reshape(g, g), np.ones((PATCH, PATCH)))).bool().to(x.device)
            batch.append(torch.where(m, blurred[0], x[0]))
    with torch.no_grad():
        p = model(torch.stack(batch)).float().softmax(-1)[:, t].cpu().numpy()
    morf, lerf = p[:FLIP_STEPS], p[FLIP_STEPS:]
    trapezoid = getattr(np, "trapezoid", None) or np.trapz        # numpy 2 renamed trapz
    auc = lambda y: float(trapezoid(y, dx=1.0 / (FLIP_STEPS - 1)))
    return auc(lerf) - auc(morf), auc(morf), auc(lerf)


# ------------------------------------------------------------------ methods
def centre_map():
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    s = 0.25 * SIDE
    return np.exp(-((xx - SIDE / 2) ** 2 + (yy - SIDE / 2) ** 2) / (2 * s * s))


def build_method(name, mw, inner, adapter, hilrp_config=None):
    """fn(x_imagenet_normalized [1,3,H,W], target) -> (map [H,W] numpy, pixel sum / logit or nan)."""
    if name == "center":
        c = centre_map()
        return lambda x, t: (c, np.nan)
    if name == "random":                                   # sanity: uniform noise
        rng = np.random.default_rng(0)
        return lambda x, t: (rng.random((SIDE, SIDE)), np.nan)
    if name == "edges":                                    # sanity: image structure only
        def e(x, t):
            gray = x[0].mean(0).cpu().numpy()
            return np.hypot(ndimage.sobel(gray, 0), ndimage.sobel(gray, 1)), np.nan
        return e
    if name == "hilrp":
        import hilrp
        if hilrp_config:                   # an ablation / development variant (hilrp/variants.py)
            from hilrp import variants
            attribute = variants.configure(mw.model_name, **hilrp_config)
        else:
            attribute = lambda model, xn, target: hilrp.attribute(model, xn, target=target)

        def f(x, t):
            xn = x if adapter is None else adapter._adapt(x)
            r = attribute(inner, xn, target=t)
            inner.zero_grad(set_to_none=True)
            pm = r["pixel_map"].numpy()
            return pm, float(pm.sum() / r["logit"]) if abs(r["logit"]) > 1e-12 else np.nan
        return f
    from xai_bench.registry import METHODS as REG
    import xai_bench.methods  # noqa: F401  (registers the baselines)
    m = REG.get(name)(model_wrapper=mw, model=mw.model)

    def g(x, t):
        out = m(x, t)
        out = out[0] if out.ndim == 3 else out
        mw.model.zero_grad(set_to_none=True)
        return out.detach().float().cpu().numpy(), np.nan
    return g


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DATA))
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--data", default=None, help="override the cache path / glob")
    ap.add_argument("--part", default="0/1", help="k/K: this process takes every K-th image")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/scene")
    ap.add_argument("--no-faith", action="store_true", help="skip the SRG patch-flipping forward passes")
    ap.add_argument("--skip-existing", action="store_true", help="exit if this cell's result file exists")
    ap.add_argument("--hilrp-config", default="", help="variant for --method hilrp, e.g. attn=attnlrp,guard=naive,"
                    "rr=lrp0,pixel=zbox,gamma=0.5 (see hilrp/variants.py)")
    a = ap.parse_args()
    part, n_parts = (int(v) for v in a.part.split("/"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    from xai_bench.registry import MODELS
    import xai_bench.models  # noqa: F401
    from xai_bench.models.timm_models import InputStatsAdapter
    mw = MODELS.get(a.model)()
    mw.model.eval().to(dev)
    inner, adapter = mw.model, None
    if isinstance(inner, InputStatsAdapter):
        adapter, inner = inner, inner.model
    hcfg = {}
    for kv in filter(None, a.hilrp_config.split(",")):
        k, v = kv.split("=")
        hcfg[k] = float(v) if k in ("gamma", "conv_gamma") else v
    method_tag = a.method + "".join(f"_{k}-{v}" for k, v in sorted(hcfg.items()))
    tag = f"_part{part}of{n_parts}" if n_parts > 1 else ""
    out = os.path.join(a.out, f"{a.dataset}__{a.model}__{method_tag}{tag}.npz")
    if a.skip_existing and os.path.exists(out):
        print(f"skip {out}")
        return
    fn = None if a.method == "none" else build_method(a.method, mw, inner, adapter, hcfg)

    paths = shard_paths(a.dataset, a.data)
    restricted = None
    if a.dataset == "objectnet":         # the 113-class restricted top-1 of the ObjectNet protocol
        ids = set()
        for _, rec in iter_records(paths, 0, 1, a.limit):
            ids.update(rec["metadata"]["imagenet_ids"])
        restricted = torch.tensor(sorted(ids))

    import torchvision.transforms.functional as TF
    blur = lambda x: TF.gaussian_blur(x, kernel_size=41, sigma=10.0)
    rows, t0 = [], time.time()
    for k, rec in iter_records(paths, part, n_parts, a.limit):
        gs, other = groups_of(rec)
        x = ((rec["image"].float().unsqueeze(0) / 255.0) - IM_MEAN) / IM_STD
        x = x.to(dev)
        with torch.no_grad():
            logits = mw.model(x)[0].float().cpu()
        union = sorted({i for g in gs for i in g[1]})
        top5 = logits.topk(5).indices.tolist()
        t = union[int(logits[union].argmax())]
        gi = next(i for i, g in enumerate(gs) if t in g[1])
        md = rec["metadata"]
        row = {
            "index": k, "img_name": md.get("img_name", ""), "target": t, "group": gs[gi][0],
            "logit": float(logits[t]), "correct1": float(top5[0] in union),
            "correct5": float(any(i in union for i in top5)),
            "n_groups": len(gs), "n_instances": gs[gi][3],
            "centroid_offset": float(md.get("centroid_offset", np.nan)),
            "stratum": md.get("stratum", ""),
            "scale": float(md.get("scale", np.nan)),
        }
        if "official_label" in md:
            row["correct1_official"] = float(top5[0] == md["official_label"])
        if restricted is not None:
            row["correct1_restricted"] = float(int(restricted[logits[restricted].argmax()]) in union)
        if fn is not None:
            region = gs[gi][2]
            others = other.copy()
            for j, g in enumerate(gs):
                if j != gi:
                    others |= g[2]
            others &= ~region
            pmap, cons = fn(x, t)
            if pmap.shape != (SIDE, SIDE):
                pmap = torch.nn.functional.interpolate(torch.as_tensor(pmap)[None, None].float(), size=(SIDE, SIDE),
                                                       mode="bilinear", align_corners=False)[0, 0].numpy()
            pmap = np.nan_to_num(pmap.astype(np.float64))
            row.update(score(pmap, region, others))
            row["conservation"] = cons
            if not a.no_faith:
                row["srg"], row["auc_morf"], row["auc_lerf"] = srg(mw.model, x, pmap, t, blur(x))
        else:
            row["area"] = float(gs[gi][2].mean())
        rows.append(row)
        if len(rows) % 250 == 0:
            msg = f"acc1 {np.mean([r['correct1'] for r in rows]):.3f}"
            if fn is not None:
                msg += (f"  point {np.nanmean([r['point'] for r in rows]):.3f}"
                        f"  tol {np.nanmean([r['point_tol'] for r in rows]):.3f}"
                        f"  EE {np.nanmean([r['energy_excess'] for r in rows]):+.3f}"
                        f"  RRA {np.nanmean([r['rra'] for r in rows]):.3f}"
                        f"  SRG {np.nanmean([r.get('srg', np.nan) for r in rows]):+.3f}")
            print(f"  {a.method} {a.model} {a.dataset} {len(rows)} imgs ({time.time() - t0:.0f}s)  {msg}", flush=True)

    os.makedirs(a.out, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    np.savez(out, **{k: np.array([r.get(k, np.nan) for r in rows]) for k in keys})
    summary = {k: np.nanmean([r[k] for r in rows if isinstance(r.get(k), float)])
               for k in ("correct1", "correct5", "point", "point_tol", "point_smooth", "energy", "energy_excess",
                         "rra", "prec_top1", "halo", "ap", "srg", "distractor")
               if any(isinstance(r.get(k), float) for r in rows)}
    print(f"DONE {a.dataset} {a.model} {method_tag} n={len(rows)} " +
          " ".join(f"{k}={v:.3f}" for k, v in summary.items()) + f" -> {out}")


if __name__ == "__main__":
    main()
