#!/usr/bin/env python
"""Medical-domain evaluation: zero-shot BiomedCLIP on images with expert lesion masks.

Model: Microsoft's official BiomedCLIP (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`,
MIT license), used as released, without fine-tuning. Its image tower is a timm ViT-B/16, so HiLRP uses
the ViT port's rules unchanged (CP-LRP attention, identity rule on LayerNorm and GELU, gamma rule on
Linear/Conv2d); no new rule is added.

Explained scalar (zero-shot, one fixed prompt pair per dataset, chosen before any result was seen):

    s = cos(f_img(x), t_target) - cos(f_img(x), t_background)

the two-class counterpart of the centred logit used for segmentation. The image-embedding norm is
detached (scale invariance, as in the CLIP and SSL branches). `--target cosine` explains
cos(f_img(x), t_target) alone, the scalar of the paper's CLIP section.

Faithfulness (SRG) uses the zero-shot probability softmax(logit_scale * [cos_target, cos_background])
of the target prompt. Localization is scored against the expert mask with scene_eval.score.

Datasets (images are resized to 224 x 224 without cropping, so the whole mask stays in view):
  kvasir    Kvasir-SEG, 1,000 colonoscopy images with polyp masks (Jha et al., MMM 2020)
  isic2018  ISIC 2018 Task 1 test set, 1,000 dermoscopy images with lesion masks (Codella et al., 2019)

    python scripts/eval/medical_eval.py --dataset kvasir --method hilrp
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.eval import scene_eval as SE  # noqa: E402  (score, srg, centre_map, constants)

CKPT = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
ROOT = "/tmp/hilrp-e21283/medical"
DATASETS = {
    "kvasir": dict(
        images="kvasir/Kvasir-SEG/images/*.jpg",
        mask=lambda p: p.replace("/images/", "/masks/"),
        prompts=("an endoscopic image of a colon polyp", "an endoscopic image of normal colon mucosa")),
    "isic2018": dict(
        images="isic/ISIC2018_Task1-2_Test_Input/*.jpg",
        mask=lambda p: p.replace("ISIC2018_Task1-2_Test_Input", "ISIC2018_Task1_Test_GroundTruth")
                        .replace(".jpg", "_segmentation.png"),
        prompts=("a dermoscopic image of a skin lesion", "a dermoscopic image of normal skin")),
}
METHODS = ("hilrp", "grad_cam", "input_x_gradient", "integrated_gradients", "center", "random", "edges")
SIDE = SE.SIDE


class ZeroShot(nn.Module):
    """Image -> [B, 2] zero-shot logits for (target, background); what SRG perturbs."""

    def __init__(self, visual, text, scale):
        super().__init__()
        self.visual, self.scale = visual, scale
        self.register_buffer("text", text)                      # [2, D], L2-normalized

    def forward(self, x):
        img = self.visual(x)
        img = img / img.norm(dim=-1, keepdim=True)
        return self.scale * img @ self.text.T


def load_pair(img_path, mask_path, mean, std):
    img = Image.open(img_path).convert("RGB").resize((SIDE, SIDE), Image.BICUBIC)
    m = Image.open(mask_path).convert("L").resize((SIDE, SIDE), Image.NEAREST)
    x = torch.from_numpy(np.asarray(img, np.float32) / 255.0).permute(2, 0, 1)[None]
    return (x - mean) / std, np.asarray(m) > 127


def build_method(name, model, visual, text, target_mode, attn="cp", gamma=0.25):
    """fn(x) -> (map [H, W] numpy, pixel sum / scalar or nan)."""
    t_pos, t_neg = text[0], text[1]
    direction = t_pos if target_mode == "cosine" else (t_pos - t_neg)

    def scalar(vis, x):
        img = vis(x)
        img = img / img.norm(dim=-1, keepdim=True).detach()       # scale-invariant: detach the norm
        return (img[0] * direction).sum()

    if name == "center":
        c = SE.centre_map()
        return lambda x: (c, np.nan)
    if name == "random":
        rng = np.random.default_rng(0)
        return lambda x: (rng.random((SIDE, SIDE)), np.nan)
    if name == "edges":
        from scipy import ndimage

        def e(x):
            g = x[0].mean(0).cpu().numpy()
            return np.hypot(ndimage.sobel(g, 0), ndimage.sobel(g, 1)), np.nan
        return e
    if name in ("input_x_gradient", "integrated_gradients"):
        steps = 1 if name == "input_x_gradient" else 32

        def grad_x(x):
            acc = torch.zeros_like(x)
            for a in torch.linspace(1.0 / steps, 1.0, steps):
                xi = (a * x).detach().requires_grad_(True)            # baseline: zero = dataset mean colour
                g, = torch.autograd.grad(scalar(visual, xi), xi)
                acc += g
            return (x * acc / steps)[0].sum(0).detach().cpu().numpy(), np.nan
        return grad_x
    if name == "grad_cam":                                         # ViT Grad-CAM: last block's norm1 tokens
        trunk = visual.trunk
        feats = {}
        trunk.blocks[-1].norm1.register_forward_hook(lambda m, i, o: feats.__setitem__("a", o))
        n_pre = getattr(trunk, "num_prefix_tokens", 1)

        def gc(x):
            s = scalar(visual, x)
            a = feats["a"]
            g, = torch.autograd.grad(s, a)
            a, g = a[:, n_pre:], g[:, n_pre:]
            h = int(round(a.shape[1] ** 0.5))
            a = a.transpose(1, 2).reshape(1, -1, h, h)
            g = g.transpose(1, 2).reshape(1, -1, h, h)
            cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
            return F.interpolate(cam, size=(SIDE, SIDE), mode="bilinear",
                                 align_corners=False)[0, 0].detach().cpu().numpy(), np.nan
        return gc
    if name == "hilrp":
        from hilrp import vit_lxt
        vit_lxt.ensure_patched()
        vit_lxt.ATTN_MODE = attn

        def h(x):
            xg = x.clone().detach().requires_grad_(True)
            with vit_lxt.make_composite(gamma).context(visual) as vis:
                s = scalar(vis, xg)
                vis.zero_grad(set_to_none=True)
                s.backward()
            pm = (xg * xg.grad)[0].sum(0).detach().cpu()
            return pm.numpy(), float(pm.sum() / s.detach().cpu()) if abs(float(s)) > 1e-12 else np.nan
        return h
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--target", default="contrast", choices=("contrast", "cosine"))
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/medical")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--attn", default="cp", choices=("cp", "attnlrp"), help="hilrp: attention rule")
    ap.add_argument("--gamma", type=float, default=0.25, help="hilrp: gamma of the Linear/Conv rule")
    ap.add_argument("--split", default="all", choices=("all", "dev", "test"),
                    help="dev = every 9th image (sorted file order), test = the rest; "
                         "HiLRP settings are chosen on dev only")
    a = ap.parse_args()
    tag = a.method + ("" if a.target == "contrast" else f"_target-{a.target}")
    if a.method == "hilrp":
        tag += ("" if a.attn == "cp" else f"_attn-{a.attn}") + ("" if a.gamma == 0.25 else f"_gamma-{a.gamma:g}")
    tag += "" if a.split == "all" else f"_{a.split}"
    out = os.path.join(a.out, f"{a.dataset}__biomedclip__{tag}.npz")
    if a.skip_existing and os.path.exists(out):
        print(f"skip {out}")
        return
    import open_clip
    import torchvision.transforms as T
    import torchvision.transforms.functional as TF

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = open_clip.create_model_from_pretrained(CKPT)
    tokenizer = open_clip.get_tokenizer(CKPT)
    model.eval().to(dev)
    norm = next(t for t in preprocess.transforms if isinstance(t, T.Normalize))
    mean = torch.tensor(norm.mean).view(1, 3, 1, 1)
    std = torch.tensor(norm.std).view(1, 3, 1, 1)
    cfg = DATASETS[a.dataset]
    with torch.no_grad():
        text = model.encode_text(tokenizer(list(cfg["prompts"])).to(dev)).float()
        text = text / text.norm(dim=-1, keepdim=True)
    scale = float(model.logit_scale.exp())
    zs = ZeroShot(model.visual, text, scale).to(dev).eval()

    paths = sorted(glob.glob(os.path.join(a.root, cfg["images"])))
    if a.split != "all":
        paths = [p for i, p in enumerate(paths) if (i % 9 == 0) == (a.split == "dev")]
    if a.limit:
        paths = paths[:a.limit]
    if not paths:
        raise SystemExit(f"no images for {a.dataset} under {a.root}")

    # forward equivalence: the HiLRP patches must not change the model's output
    x0, _ = load_pair(paths[0], cfg["mask"](paths[0]), mean, std)
    with torch.no_grad():
        ref = zs(x0.to(dev)).cpu()
    fn = None if a.method == "none" else build_method(a.method, model, model.visual, text, a.target, a.attn, a.gamma)
    with torch.no_grad():
        dev_after = float((zs(x0.to(dev)).cpu() - ref).abs().max())
    print(f"{a.dataset}: {len(paths)} images; prompts {cfg['prompts']}; logit scale {scale:.1f}; "
          f"forward change after patching {dev_after:.2e}")
    if dev_after > 1e-3:
        raise SystemExit("patched model is not forward-equivalent")

    blur = lambda x: TF.gaussian_blur(x, kernel_size=41, sigma=10.0)
    rows, t0 = [], time.time()
    for k, p in enumerate(paths):
        x, mask = load_pair(p, cfg["mask"](p), mean, std)
        x = x.to(dev)
        if not mask.any() or mask.all():
            continue
        with torch.no_grad():
            z = zs(x)[0].float().cpu()
        prob = float(z.softmax(-1)[0])
        pmap, cons = fn(x)
        pmap = np.nan_to_num(np.asarray(pmap, dtype=np.float64))
        row = {"index": k, "img_name": os.path.basename(p), "correct1": float(prob > 0.5),
               "prob_target": prob, "cos_target": float(z[0] / scale), "cos_background": float(z[1] / scale),
               "conservation": cons, "area": float(mask.mean())}
        row.update(SE.score(pmap, mask, np.zeros_like(mask)))
        row["srg"], row["auc_morf"], row["auc_lerf"] = SE.srg(zs, x, pmap, 0, blur(x))
        rows.append(row)
        model.zero_grad(set_to_none=True)
        if (k + 1) % 100 == 0:
            f = lambda key: np.nanmean([r[key] for r in rows])
            print(f"  {tag} {a.dataset} {k + 1} imgs ({time.time() - t0:.0f}s) zero-shot {f('correct1'):.3f} "
                  f"point {f('point'):.3f} RMA-a {f('energy_excess'):+.3f} RRA {f('rra'):.3f} SRG {f('srg'):+.3f}",
                  flush=True)
    os.makedirs(a.out, exist_ok=True)
    keys = sorted({kk for r in rows for kk in r})
    np.savez(out, **{kk: np.array([r.get(kk, np.nan) for r in rows]) for kk in keys})
    summ = {kk: np.nanmean([r[kk] for r in rows]) for kk in
            ("correct1", "point", "point_tol", "energy_excess", "rra", "prec_top1", "ap", "srg", "conservation")}
    print(f"DONE {a.dataset} biomedclip {tag} n={len(rows)} " +
          " ".join(f"{kk}={v:.3f}" for kk, v in summ.items()) + f" -> {out}")


if __name__ == "__main__":
    main()
