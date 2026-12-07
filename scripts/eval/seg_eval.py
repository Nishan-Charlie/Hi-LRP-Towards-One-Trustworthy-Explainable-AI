#!/usr/bin/env python
"""Explaining semantic segmentation: SegFormer on ADE20K or Cityscapes val, one method per process.

Reviewer request (PR-D-26-13952, R1.2): beyond classification. The model is the
official NVIDIA checkpoint `nvidia/segformer-b2-finetuned-ade-512-512` (a
hierarchical Mix-Transformer with PVT-style spatial-reduction attention),
unchanged. Images are resized to 512x512 and normalized as its processor does.

Per image the script
  * scores the model: a 150-class confusion matrix at 512x512 (GT 0 = ignore),
    from which mIoU and pixel accuracy are reported (method `none`);
  * explains up to three ground-truth classes (seeded choice among classes
    covering >= 1% of the image that the model also predicts on >= 0.5%): the
    explained scalar is S_c, the class-c CENTRED logits (z_c - mean_k z_k: what
    the softmax sees; the raw ADE20K logits are all negative) summed over the
    pixels the model assigns to c, the same scalar for every method;
  * scores each map against the class's ground-truth mask with the metrics of
    scene_eval.py (pointing, Relevance Mass / Rank Accuracy, top-1% precision,
    halo, AP, distractor = argmax on another annotated class) and SRG, where the
    faithfulness score is the mean class-c probability over the explained
    region while 32x32 patches are replaced by a blurred copy.

Cityscapes (--dataset cityscapes): the official NVIDIA SegFormer-B2 Cityscapes
checkpoint, at half resolution (512 x 1024) by default, --size 1024x2048 for full, 19 train classes (label ids mapped
to train ids, everything else ignored). Street scenes put decisive evidence in
small regions (traffic lights, signs, poles, pedestrians, riders, bicycles), so
the class-presence threshold is much lower than ADE20K's and every present class
is explained by default.

  python scripts/eval/seg_eval.py --method hilrp --root /tmp/.../ADEChallengeData2016
  python scripts/eval/seg_eval.py --dataset cityscapes --method hilrp --part 0/2
"""
import argparse
import glob
import os
import random
import sys
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.eval.scene_eval import score, centre_map  # noqa: E402

DATASETS = {
    "ade20k": dict(ckpt="nvidia/segformer-b2-finetuned-ade-512-512", size=(512, 512), n_classes=150,
                   root="/tmp/hilrp-e21283/ADEChallengeData2016", min_gt=0.01, min_pred=0.005, per_image=3),
    # half resolution by default: LRP through zennit at 1024 x 2048 needs > 34 GB (the gamma rule keeps
    # several modified forward copies of every layer at 131k stage-1 tokens); --size 1024x2048 if a GPU allows
    "cityscapes": dict(ckpt="nvidia/segformer-b2-finetuned-cityscapes-1024-1024", size=(512, 1024), n_classes=19,
                       root="/tmp/hilrp-e21283/cityscapes", min_gt=0.0005, min_pred=0.0002, per_image=0),
}
# Cityscapes label id -> train id (cityscapesscripts' labels.py); other ids are ignored
CITYSCAPES_TRAIN_ID = {7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5, 19: 6, 20: 7, 21: 8, 22: 9, 23: 10, 24: 11,
                       25: 12, 26: 13, 27: 14, 28: 15, 31: 16, 32: 17, 33: 18}
CKPT = DATASETS["ade20k"]["ckpt"]       # module defaults (ADE20K); main() rebinds them per dataset
H, W = DATASETS["ade20k"]["size"]
PATCH = 32
FLIP_STEPS = 15
N_CLASSES = 150
DATASET = "ade20k"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
METHODS = ("none", "hilrp", "grad_cam", "input_x_gradient", "smoothgrad", "integrated_gradients",
           "center", "random", "edges")


def load(img_path, ann_path):
    """x [1,3,H,W] normalized; gt [H,W] int with 0 = ignore and 1..N_CLASSES = class + 1."""
    img = Image.open(img_path).convert("RGB")
    if img.size != (W, H):
        img = img.resize((W, H), Image.BILINEAR)
    x = (torch.from_numpy(np.array(img)).permute(2, 0, 1).float()[None] / 255 - MEAN) / STD
    ann = Image.open(ann_path)
    if ann.size != (W, H):
        ann = ann.resize((W, H), Image.NEAREST)
    gt = np.array(ann).astype(np.int64)
    if DATASET == "cityscapes":                                    # label ids -> train id + 1
        lut = np.zeros(256, np.int64)
        for lid, tid in CITYSCAPES_TRAIN_ID.items():
            lut[lid] = tid + 1
        gt = lut[gt]
    return x, gt


def image_pairs(root):
    """[(image path, annotation path)] of the validation split."""
    if DATASET == "cityscapes":
        imgs = sorted(glob.glob(os.path.join(root, "leftImg8bit", "val", "*", "*_leftImg8bit.png")))
        return [(ip, ip.replace(os.sep + "leftImg8bit" + os.sep, os.sep + "gtFine" + os.sep)
                 .replace("/leftImg8bit/", "/gtFine/").replace("_leftImg8bit.png", "_gtFine_labelIds.png"))
                for ip in imgs]
    imgs = sorted(glob.glob(os.path.join(root, "images", "validation", "*.jpg")))
    return [(ip, os.path.join(root, "annotations", "validation", os.path.basename(ip)[:-4] + ".png")) for ip in imgs]


def score_valid(pmap, region, valid):
    """Localization with the void (unlabelled) pixels left out, for every method alike: the peak is
    taken over the labelled pixels, and mass and area are fractions of the labelled pixels."""
    v = valid.ravel()
    r = region.ravel()[v]
    p = pmap.ravel()[v]
    pos = np.clip(p, 0, None)
    total, k = pos.sum(), int(r.sum())
    out = {"point_valid": float(r[np.argmax(p)]), "area_valid": float(r.mean()),
           "energy_valid": float(pos[r].sum() / total) if total > 0 else np.nan, "rra_valid": np.nan}
    if 0 < k < r.size:
        out["rra_valid"] = float(r[np.argpartition(-p, k - 1)[:k]].mean())
    out["energy_excess_valid"] = out["energy_valid"] - out["area_valid"]
    out["peak_on_void"] = float(not v[np.argmax(pmap.ravel())])
    return out


def region_prob(model, xs, cls, region):
    """Mean class-c probability over a fixed logit-resolution region, per batch item."""
    with torch.no_grad():
        p = model(pixel_values=xs).logits.float().softmax(1)[:, cls]
    return (p * region).sum((1, 2)) / region.sum().clamp(min=1)


def srg(model, x, pmap, cls, region, blurred, chunk=4):
    gh, gw = H // PATCH, W // PATCH
    patch_r = pmap.reshape(gh, PATCH, gw, PATCH).sum((1, 3)).ravel()
    order = np.argsort(-patch_r, kind="stable")
    counts = np.linspace(0, gh * gw, FLIP_STEPS).round().astype(int)
    curves = []
    for ranking in (order, order[::-1]):
        probs = []
        for i in range(0, len(counts), chunk):              # chunked: 1024 x 2048 batches are large
            batch = []
            for c in counts[i:i + chunk]:
                m = np.zeros(gh * gw, bool)
                m[ranking[:c]] = True
                m = torch.from_numpy(np.kron(m.reshape(gh, gw), np.ones((PATCH, PATCH)))).bool().to(x.device)
                batch.append(torch.where(m, blurred[0], x[0]))
            probs.append(region_prob(model, torch.stack(batch), cls, region.float()).cpu().numpy())
        curves.append(np.concatenate(probs))
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    auc = lambda y: float(trapezoid(y, dx=1.0 / (FLIP_STEPS - 1)))
    return auc(curves[1]) - auc(curves[0])


def build_method(name, model, gamma=0.25):
    """fn(x, cls, region) -> (pixel map [H, W] numpy, conservation or nan)."""
    from hilrp.segformer_lxt import class_region_score
    if name == "center":
        c = np.asarray(F.interpolate(torch.as_tensor(centre_map())[None, None].float(), size=(H, W))[0, 0])
        return lambda x, cls, region: (c, np.nan)
    if name == "random":
        rng = np.random.default_rng(0)
        return lambda x, cls, region: (rng.random((H, W)), np.nan)
    if name == "edges":
        def e(x, cls, region):
            gray = x[0].mean(0).cpu().numpy()
            return np.hypot(ndimage.sobel(gray, 0), ndimage.sobel(gray, 1)), np.nan
        return e
    if name == "hilrp":
        from hilrp.segformer_lxt import attribute_segformer

        def h(x, cls, region):
            r = attribute_segformer(model, x, cls, region=region, gamma=gamma)
            pm = r["pixel_map"].numpy()
            return pm, float(pm.sum() / r["logit"]) if abs(r["logit"]) > 1e-12 else np.nan
        return h

    def grads(xs, cls, region):
        xs = xs.clone().detach().requires_grad_(True)
        logits = model(pixel_values=xs).logits
        s = ((logits[:, cls] - logits.mean(1)) * region).sum()      # centred logit, as for HiLRP
        g, = torch.autograd.grad(s, xs)
        return g

    if name == "input_x_gradient":
        return lambda x, cls, region: ((x * grads(x, cls, region))[0].sum(0).detach().cpu().numpy(), np.nan)
    if name == "smoothgrad":
        def sg(x, cls, region, n=16, sigma=0.15):
            noise = sigma * (x.max() - x.min())
            acc = torch.zeros_like(x)
            for _ in range(n // 8):
                xs = x.repeat(8, 1, 1, 1) + noise * torch.randn(8, *x.shape[1:], device=x.device)
                acc += grads(xs, cls, region).sum(0, keepdim=True)
            return (acc / n)[0].abs().sum(0).cpu().numpy(), np.nan
        return sg
    if name == "integrated_gradients":
        def ig(x, cls, region, steps=32):
            acc = torch.zeros_like(x)
            for a in torch.linspace(1.0 / steps, 1.0, steps).split(8):
                xs = a.view(-1, 1, 1, 1).to(x) * x
                acc += grads(xs, cls, region).sum(0, keepdim=True)
            return (x * acc / steps)[0].sum(0).detach().cpu().numpy(), np.nan
        return ig
    if name == "grad_cam":                       # Seg-Grad-CAM on the last encoder stage
        feats = {}                               # tokens [1, N, C] of the last encoder layer
        model.segformer.encoder.block[-1][-1].register_forward_hook(
            lambda m, i, o: feats.__setitem__("a", o[0] if isinstance(o, tuple) else o))

        def gc(x, cls, region):
            logits = model(pixel_values=x).logits
            s = ((logits[0, cls] - logits[0].mean(0)) * region).sum()   # centred logit, as for HiLRP
            a = feats["a"]
            g, = torch.autograd.grad(s, a)
            if a.ndim == 3:                      # [1, N, C] tokens -> [1, C, h, w] (stage stride 32)
                h, w = H // 32, W // 32
                a = a.transpose(1, 2).reshape(1, -1, h, w)
                g = g.transpose(1, 2).reshape(1, -1, h, w)
            cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
            return F.interpolate(cam, size=(H, W), mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy(), np.nan
        return gc
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ade20k", choices=sorted(DATASETS))
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--root", default=None, help="default: the dataset's entry in DATASETS")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--per-image", type=int, default=None, help="classes explained per image (0 = all present)")
    ap.add_argument("--part", default="0/1", help="k/K: this process takes every K-th image")
    ap.add_argument("--size", default=None, help="HxW input size, default the dataset's (e.g. 1024x2048)")
    ap.add_argument("--gamma", type=float, default=0.25, help="HiLRP's gamma (the paper's final setting is 0.1)")
    ap.add_argument("--out", default="results/seg")
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()
    global CKPT, H, W, N_CLASSES, DATASET
    cfg = DATASETS[a.dataset]
    DATASET, CKPT, (H, W), N_CLASSES = a.dataset, cfg["ckpt"], cfg["size"], cfg["n_classes"]
    if a.size:
        H, W = (int(v) for v in a.size.lower().split("x"))
    res_tag = "" if (H, W) == cfg["size"] else f"_{H}x{W}"
    root = a.root or cfg["root"]
    per_image = cfg["per_image"] if a.per_image is None else a.per_image
    part, n_parts = (int(v) for v in a.part.split("/"))
    tag = f"_part{part}of{n_parts}" if n_parts > 1 else ""
    gtag = f"_gamma-{a.gamma:g}" if a.method == "hilrp" and a.gamma != 0.25 else ""
    out = os.path.join(a.out, f"{a.dataset}{res_tag}__segformer_b2__{a.method}{gtag}{tag}.npz")
    if a.skip_existing and os.path.exists(out):
        print(f"skip {out}")
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    import hilrp  # noqa: F401  (transformers shim before LXT)
    from transformers import SegformerForSemanticSegmentation
    model = SegformerForSemanticSegmentation.from_pretrained(CKPT).eval().to(dev)
    fn = None if a.method == "none" else build_method(a.method, model, a.gamma)
    import torchvision.transforms.functional as TF
    blur = lambda x: TF.gaussian_blur(x, kernel_size=81, sigma=20.0)

    imgs = image_pairs(root)
    if a.limit:
        imgs = imgs[:a.limit]
    imgs = imgs[part::n_parts]
    if not imgs:
        raise SystemExit(f"no {a.dataset} validation images under {root}")
    rng = random.Random(0)
    conf = np.zeros((N_CLASSES, N_CLASSES), np.int64)
    rows, t0 = [], time.time()
    for k, (ip, ann) in enumerate(imgs):
        name = os.path.splitext(os.path.basename(ip))[0]
        x, gt = load(ip, ann)
        x = x.to(dev)
        with torch.no_grad():
            logits = model(pixel_values=x).logits
        pred_lo = logits.argmax(1)[0]
        pred = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False).argmax(1)[0].cpu().numpy()
        valid = gt > 0
        conf += np.bincount((gt[valid] - 1) * N_CLASSES + pred[valid], minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES)
        if fn is None:
            continue
        present = [c for c in np.unique(gt[valid]) - 1
                   if (gt == c + 1).mean() >= cfg["min_gt"] and (pred == c).mean() >= cfg["min_pred"]]
        rng.shuffle(present)
        bx = blur(x)
        for c in (present[:per_image] if per_image else present):
            c = int(c)
            region_lo = pred_lo == c
            gt_c = gt == c + 1
            others = valid & ~gt_c
            pmap, cons = fn(x, c, region_lo)
            pmap = np.nan_to_num(np.asarray(pmap, dtype=np.float64))
            row = {"image": name, "cls": c, "conservation": cons,
                   "iou_img": float((gt_c & (pred == c)).sum() / max((gt_c | (pred == c)).sum(), 1)),
                   "n_classes": int(len(np.unique(gt[valid])))}
            row.update(score(pmap, gt_c, others))
            row.update(score_valid(pmap, gt_c, valid))
            row["srg"] = srg(model, x, pmap, c, region_lo, bx)
            rows.append(row)
            model.zero_grad(set_to_none=True)
        if (k + 1) % 100 == 0 and rows:
            f = lambda key: np.nanmean([r[key] for r in rows])
            print(f"  {a.method} {k + 1}/{len(imgs)} ({time.time() - t0:.0f}s) n={len(rows)} point {f('point'):.3f} "
                  f"RMA-a {f('energy_excess'):+.3f} RRA {f('rra'):.3f} top1% {f('prec_top1'):.3f} "
                  f"halo {f('halo'):.2f} SRG {f('srg'):+.3f}", flush=True)

    os.makedirs(a.out, exist_ok=True)
    inter = np.diag(conf)
    union = conf.sum(0) + conf.sum(1) - inter
    seen = union > 0
    miou = float((inter[seen] / union[seen]).mean())
    pacc = float(inter.sum() / conf.sum())
    payload = {"miou": miou, "pixel_acc": pacc, "conf": conf}
    if rows:
        keys = sorted({kk for r in rows for kk in r})
        payload.update({kk: np.array([r.get(kk, np.nan) for r in rows]) for kk in keys})
    np.savez(out, **payload)
    msg = f"DONE {a.dataset} segformer_b2 {a.method} images={len(imgs)} mIoU={miou:.3f} pixel_acc={pacc:.3f}"
    if rows:
        f = lambda key: np.nanmean([r[key] for r in rows])
        msg += (f" n_expl={len(rows)} point={f('point'):.3f} RMA-a={f('energy_excess'):+.3f} RRA={f('rra'):.3f} "
                f"top1%={f('prec_top1'):.3f} halo={f('halo'):.2f} AP={f('ap'):.3f} SRG={f('srg'):+.3f} "
                f"distractor={f('distractor'):.3f} | void excluded: point={f('point_valid'):.3f} "
                f"RMA-a={f('energy_excess_valid'):+.3f} RRA={f('rra_valid'):.3f} peak_on_void={f('peak_on_void'):.3f}")
    print(msg + f" -> {out}")


if __name__ == "__main__":
    main()
