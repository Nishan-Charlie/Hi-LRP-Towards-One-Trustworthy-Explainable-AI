#!/usr/bin/env python
"""HiLRP entries of the submission's subset tables, one (model, configuration) per process.

  * benchmark grid and conservation table: pointing (argmax inside a ground-truth
    box) and the relevance sum, on the 100 cached ImageNet-S images;
  * Shapley agreement: Spearman correlation of HiLRP's region sums with the saved
    sampled Shapley references of scripts/hilrp/shapley_pilot.py (the references and
    the baselines do not depend on HiLRP, so only HiLRP is recomputed).

Two relevance sums are recorded because they are not interchangeable: "deep" at the
input-adjacent capture (the first entry of the port's stage_sums, after the patch
embedding) and "pixel" at the input, after the pixel layer's rule.

--naive is the submission's naive AttnLRP (scripts/hilrp/lineage_naive_legs.py): LXT's
generic recipe with no attention rule at all. It is NOT the ablation row A0, which keeps
AttnLRP's attention rules.

  python scripts/hilrp/subset_tables.py --model pvt_v2_b2 --config gamma=0.1
  python scripts/hilrp/subset_tables.py --model swin_base_patch4_window7_224 --naive --config gamma=0.25
"""
import argparse
import csv
import os
import sys
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def parse(text):
    out = {}
    for item in filter(None, (text or "").split(",")):
        k, v = item.split("=")
        out[k] = float(v) if k in ("gamma", "conv_gamma") else v
    return out


def adapt(img, model):
    """ImageNet-normalized cached tensor -> the model's own input statistics."""
    cfg = model.pretrained_cfg
    if tuple(cfg["mean"]) == (0.485, 0.456, 0.406) and tuple(cfg["std"]) == (0.229, 0.224, 0.225):
        return img
    mean, std = torch.tensor(cfg["mean"]).view(3, 1, 1), torch.tensor(cfg["std"]).view(3, 1, 1)
    return ((img * STD + MEAN).clamp(0, 1) - mean) / std


def normalized(rec):
    """ImageNet-normalized float image of a record (uint8 evaluation caches or the old float cache)."""
    img = rec["image"]
    return (img.float() / 255 - MEAN) / STD if img.dtype == torch.uint8 else img


def hit(pm, rec):
    """Peak inside the pixel mask when the record has one, else inside a ground-truth box."""
    md = rec["metadata"]
    if "mask" not in md:
        return in_box(pm, md["bboxes"])
    h, w = pm.shape
    m = np.unpackbits(np.asarray(md["mask"], dtype=np.uint8))[:h * w].reshape(h, w).astype(bool)
    return bool(m[np.unravel_index(np.argmax(pm), pm.shape)])


def in_box(pm, bboxes):
    h, w = pm.shape
    py, px = np.unravel_index(np.argmax(pm), pm.shape)
    return any(b[0] * w <= px <= b[2] * w and b[1] * h <= py <= b[3] * h for b in bboxes)


def region_sums(pm, labels):
    return np.array([pm[labels == k].sum() for k in range(labels.max() + 1)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", default="", help="variants.configure switches, e.g. attn=attnlrp,gamma=0.1")
    ap.add_argument("--naive", action="store_true")
    ap.add_argument("--data", default="data/ImageNetS/cache_validation_100.pt")
    ap.add_argument("--shapley", default=None, help="folder with regions_*.npy / shapley_*.npy / agreement.csv")
    ap.add_argument("--shapley-npz", default=None, help="file written by shapley1000.py")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="results/subset")
    a = ap.parse_args()
    import timm
    import hilrp  # noqa: F401  (transformers shim before LXT)
    cfg = parse(a.config)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = torch.load(a.data, map_location="cpu", weights_only=True)[:a.n]
    model = timm.create_model(a.model, pretrained=True).eval().to(dev)
    tag = ("naive" if a.naive else "hilrp") + ("_" + a.config.replace("=", "-").replace(",", "_") if a.config else "")

    if a.naive:
        from scripts.hilrp.lineage_naive_legs import attribute_naive, naive_patch_once
        naive_patch_once()

        def run(x, t):                                  # the naive script explains the argmax only
            pm, sums = attribute_naive(model, x, gamma=cfg.get("gamma", 0.25))
            with torch.no_grad():
                z = model(x)[0]
            return pm.numpy(), sums.get("deep", np.nan), float(z.max())
    else:
        from hilrp import variants
        attribute = variants.configure(a.model, **cfg)

        def run(x, t):
            r = attribute(model, x, target=t)
            model.zero_grad(set_to_none=True)
            return r["pixel_map"].numpy(), float(r["stage_sums"][0][1]), float(r["logit"])

    os.makedirs(a.out, exist_ok=True)
    if a.shapley_npz:
        from scipy.stats import spearmanr
        z = np.load(a.shapley_npz)
        assert list(z["img_name"]) == [r["metadata"]["img_name"] for r in data[:len(z["target"])]]
        rho = []
        for i, t in enumerate(z["target"]):
            pm, _, _ = run(adapt(normalized(data[i]), model)[None].to(dev), int(t))
            shap = z["shap"][i]
            shap = shap[~np.isnan(shap)]
            rho.append(spearmanr(shap, region_sums(pm, z["regions"][i])).statistic)
        np.savez(os.path.join(a.out, f"shapley__{a.model}__{tag}.npz"), rho=np.array(rho),
                 **{k: z[k] for k in z.files if k.startswith("rho_")})
        print(f"SHAPLEY {a.model} {tag} n={len(rho)} rho={np.nanmean(rho):.3f}")
        return

    if a.shapley:
        from scipy.stats import spearmanr
        rows = list(csv.DictReader(open(os.path.join(a.shapley, "agreement.csv"))))
        rho, old = [], []
        for row in rows:
            i, t = int(row["idx"]), int(row["target"])
            labels = np.load(os.path.join(a.shapley, f"regions_{i}.npy"))
            shap = np.load(os.path.join(a.shapley, f"shapley_{i}.npy"))
            pm, _, _ = run(adapt(data[i]["image"], model)[None].to(dev), t)
            rho.append(spearmanr(shap, region_sums(pm, labels)).statistic)
            old.append(float(row["rho_hilrp"]))
        rho, old = np.array(rho), np.array(old)
        keys = ("rho_saliency", "rho_ig", "rho_smoothgrad", "rho_grad_cam")
        np.savez(os.path.join(a.out, f"shapley__{a.model}__{tag}.npz"), rho=rho, rho_submitted=old,
                 **{k: np.array([float(r[k]) for r in rows]) for k in keys})
        print(f"SHAPLEY {a.model} {tag} n={len(rho)} rho={np.nanmean(rho):.3f} submitted={np.nanmean(old):.3f}")
        return

    rec = {k: [] for k in ("hit_pred", "hit_label", "deep", "pixel", "correct")}
    for r in data:
        x = adapt(normalized(r), model)[None].to(dev)
        with torch.no_grad():
            pred = int(model(x)[0].argmax())
        pm, deep, logit = run(x, pred)
        rec["hit_pred"].append(hit(pm, r))
        rec["deep"].append(deep)
        rec["pixel"].append(float(pm.sum()) / logit if abs(logit) > 1e-12 else np.nan)
        rec["correct"].append(pred == int(r["label"]))
        if a.naive or pred == int(r["label"]):
            rec["hit_label"].append(rec["hit_pred"][-1])
        else:
            rec["hit_label"].append(hit(run(x, int(r["label"]))[0], r))
    rec = {k: np.array(v, dtype=float) for k, v in rec.items()}
    np.savez(os.path.join(a.out, f"subset__{a.model}__{tag}.npz"), **rec)

    def f(k):
        return np.nanmean(rec[k])
    print(f"SUBSET {a.model} {tag} n={len(data)} point_pred={f('hit_pred'):.2f} point_label={f('hit_label'):.2f} "
          f"deep={f('deep'):+.2f}+-{np.nanstd(rec['deep']):.2f} (med {np.nanmedian(rec['deep']):+.2f}) "
          f"pixel={f('pixel'):+.2f} (med {np.nanmedian(rec['pixel']):+.2f}) top1={f('correct'):.2f}")


if __name__ == "__main__":
    main()
