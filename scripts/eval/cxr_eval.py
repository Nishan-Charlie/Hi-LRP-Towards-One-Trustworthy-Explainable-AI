#!/usr/bin/env python
"""Chest X-ray evaluation: zero-shot transformers on radiologist-annotated findings.

Why chest X-rays: the findings are small and several per image (ChestX-Det test set:
median finding 1.8% of the image, 40% under 1%, median 3 findings per image, 76% of
images with 2+ finding types), which is the regime the paper's resolution claim is
about. Kvasir and ISIC (one large lesion per image) are reported only briefly.

Models, used as released, no fine-tuning:
  chexzero    CheXzero (Tiu et al., Nature BME 2022, MIT): CLIP ViT-B/32 trained on
              MIMIC-CXR image-report pairs. OpenAI-format weights, loaded into open_clip;
              HiLRP = the CLIP port (CP-LRP attention, identity rule on LayerNorm and
              QuickGELU, gamma rule on Linear/Conv). One checkpoint, fixed in advance:
              the highest validation AUC in the released file names (0.864, the first
              of the two tied names in sorted order).
  biomedclip  BiomedCLIP (Microsoft, MIT): ViT-B/16; HiLRP = the ViT port.

Unit of evaluation: one (image, finding type) pair. The finding's mask is the union of
its radiologist polygons; the other finding types in the image are the distractors.
Explained scalar: cos(img, t_pos) - cos(img, t_neg) with a fixed prompt pair per finding
(CheXzero's own published templates "{finding}" / "no {finding}"; for BiomedCLIP
"chest x-ray showing {finding}" / "chest x-ray showing no {finding}"), written down
before any result. SRG uses the zero-shot probability of the positive prompt.

Splits: `--split dev` = every 9th train image (HiLRP settings are chosen there only);
`--split test` = the official 553-image test set. `--split train` = the other train
images (extra evaluation data, never used for choices).

    python scripts/eval/cxr_eval.py --model chexzero --method hilrp --split test
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.eval import scene_eval as SE  # noqa: E402

ROOT = "/tmp/hilrp-e21283/cxr"
CHEXZERO_CKPT = "chexzero/best_64_0.0001_original_35000_0.864.pt"
BIOMEDCLIP = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
SIDE = SE.SIDE
METHODS = ("hilrp", "grad_cam", "input_x_gradient", "integrated_gradients", "smoothgrad", "saliency",
           "center", "random", "edges")
TEMPLATES = {"chexzero": ("{}", "no {}"),
             "biomedclip": ("chest x-ray showing {}", "chest x-ray showing no {}")}


class ZeroShot(nn.Module):
    """Image -> [B, 2] zero-shot logits (positive, negative prompt): what SRG perturbs."""

    def __init__(self, visual, text, scale):
        super().__init__()
        self.visual, self.scale = visual, scale
        self.register_buffer("text", text)

    def forward(self, x):
        img = self.visual(x)
        img = img / img.norm(dim=-1, keepdim=True)
        return self.scale * img @ self.text.T


def load_model(name, dev):
    import open_clip
    if name == "chexzero":
        # OpenAI-format CLIP ViT-B/32 (QuickGELU); keys match open_clip's exactly (strict load)
        sd = torch.load(os.path.join(ROOT, CHEXZERO_CKPT), map_location="cpu", weights_only=True)
        for k in ("input_resolution", "context_length", "vocab_size"):
            sd.pop(k, None)
        model = open_clip.create_model("ViT-B-32-quickgelu", pretrained=None)
        model.load_state_dict(sd, strict=True)
        tok = open_clip.get_tokenizer("ViT-B-32")
        # CheXzero's preprocessing: grayscale replicated, [0, 255] normalized by its own stats
        mean = torch.full((1, 3, 1, 1), 101.48761 / 255.0)
        std = torch.full((1, 3, 1, 1), 83.43944 / 255.0)
    else:
        import torchvision.transforms as T
        model, preprocess = open_clip.create_model_from_pretrained(BIOMEDCLIP)
        tok = open_clip.get_tokenizer(BIOMEDCLIP)
        norm = next(t for t in preprocess.transforms if isinstance(t, T.Normalize))
        mean = torch.tensor(norm.mean).view(1, 3, 1, 1)
        std = torch.tensor(norm.std).view(1, 3, 1, 1)
    return model.eval().to(dev), tok, mean, std


def records(split):
    """[(image path, {finding: mask 1024x1024 bool})] for the split, sorted by file name."""
    base = os.path.join(ROOT, "chestxdet")
    src = "test" if split == "test" else "train"
    ann = json.load(open(os.path.join(base, f"ChestX_Det_{src}.json")))
    ann = sorted((r for r in ann if r["syms"]), key=lambda r: r["file_name"])
    if split == "dev":
        ann = ann[::9]
    elif split == "train":
        ann = [r for i, r in enumerate(ann) if i % 9]
    out = []
    for r in ann:
        path = os.path.join(base, src, r["file_name"])
        if not os.path.exists(path):
            continue
        masks = {}
        for sym, poly in zip(r["syms"], r["polygons"]):
            if len(poly) < 3:
                continue
            m = masks.setdefault(sym, Image.new("L", (1024, 1024), 0))
            ImageDraw.Draw(m).polygon([tuple(p) for p in poly], fill=1)
        out.append((path, {k: np.asarray(v.resize((SIDE, SIDE), Image.NEAREST)) > 0 for k, v in masks.items()}))
    return out


def load_image(path, mean, std):
    img = Image.open(path).convert("L").convert("RGB").resize((SIDE, SIDE), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(img, np.float32) / 255.0).permute(2, 0, 1)[None]
    return (x - mean) / std


def grad_cam_layer(model_name, visual):
    """The last block's first LayerNorm (token features that still reach the output)."""
    if model_name == "chexzero":
        return visual.transformer.resblocks[-1].ln_1, 1
    return visual.trunk.blocks[-1].norm1, getattr(visual.trunk, "num_prefix_tokens", 1)


def build_method(name, model_name, visual, direction, gamma=0.25, attn="cp"):
    """fn(x) -> (map [H, W] numpy, conservation or nan)."""

    def scalar(vis, x):
        img = vis(x)
        img = img / img.norm(dim=-1, keepdim=True).detach()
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
    if name in ("input_x_gradient", "integrated_gradients", "saliency"):
        steps = 32 if name == "integrated_gradients" else 1

        def grad_x(x):
            acc = torch.zeros_like(x)
            for a in torch.linspace(1.0 / steps, 1.0, steps):
                xi = (a * x).detach().requires_grad_(True)
                g, = torch.autograd.grad(scalar(visual, xi), xi)
                acc += g
            if name == "saliency":
                return acc[0].abs().amax(0).cpu().numpy(), np.nan
            return (x * acc / steps)[0].sum(0).detach().cpu().numpy(), np.nan
        return grad_x
    if name == "smoothgrad":
        def sg(x, n=20, sigma=0.15):
            acc = torch.zeros_like(x)
            spread = sigma * (x.max() - x.min())
            gen = torch.Generator(device=x.device).manual_seed(0)
            for _ in range(n):
                xi = (x + spread * torch.randn(x.shape, generator=gen, device=x.device)).detach().requires_grad_(True)
                g, = torch.autograd.grad(scalar(visual, xi), xi)
                acc += g.abs()
            return (acc / n)[0].sum(0).cpu().numpy(), np.nan
        return sg
    if name == "grad_cam":
        layer, n_pre = grad_cam_layer(model_name, visual)
        feats = {}
        layer.register_forward_hook(lambda m, i, o: feats.__setitem__("a", o))

        def gc(x):
            s = scalar(visual, x)
            a = feats["a"]
            g, = torch.autograd.grad(s, a)
            if a.shape[0] != 1:                       # [L, N, C] layouts (older open_clip)
                a, g = a.transpose(0, 1), g.transpose(0, 1)
            a, g = a[:, n_pre:], g[:, n_pre:]
            h = int(round(a.shape[1] ** 0.5))
            a = a.transpose(1, 2).reshape(1, -1, h, h)
            g = g.transpose(1, 2).reshape(1, -1, h, h)
            cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
            return F.interpolate(cam, size=(SIDE, SIDE), mode="bilinear",
                                 align_corners=False)[0, 0].detach().cpu().numpy(), np.nan
        return gc
    if name == "hilrp":
        if model_name == "chexzero":
            from hilrp import clip_lxt as port
            if attn != "cp":
                raise ValueError("the CLIP port implements CP-LRP attention only")
        else:
            from hilrp import vit_lxt as port
            port.ATTN_MODE = attn
        port.ensure_patched()

        def h(x):
            xg = x.clone().detach().requires_grad_(True)
            with port.make_composite(gamma).context(visual) as vis:
                s = scalar(vis, xg)
                vis.zero_grad(set_to_none=True)
                s.backward()
            pm = (xg * xg.grad)[0].sum(0).detach().cpu()
            return pm.numpy(), float(pm.sum() / s.detach().cpu()) if abs(float(s)) > 1e-12 else np.nan
        return h
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(TEMPLATES))
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--split", default="test", choices=("dev", "test", "train"))
    ap.add_argument("--gamma", type=float, default=0.25)
    ap.add_argument("--attn", default="cp", choices=("cp", "attnlrp"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/cxr")
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()
    tag = a.method
    if a.method == "hilrp":
        tag += ("" if a.attn == "cp" else f"_attn-{a.attn}") + ("" if a.gamma == 0.25 else f"_gamma-{a.gamma:g}")
    out = os.path.join(a.out, f"chestxdet_{a.split}__{a.model}__{tag}.npz")
    if a.skip_existing and os.path.exists(out):
        print(f"skip {out}")
        return
    import torchvision.transforms.functional as TF

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok, mean, std = load_model(a.model, dev)
    recs = records(a.split)
    if a.limit:
        recs = recs[:a.limit]
    findings = sorted({f for _, ms in recs for f in ms})
    pos_t, neg_t = TEMPLATES[a.model]
    with torch.no_grad():
        def embed(texts):
            t = model.encode_text(tok(texts).to(dev)).float()
            return t / t.norm(dim=-1, keepdim=True)
        T_pos = embed([pos_t.format(f.lower()) for f in findings])
        T_neg = embed([neg_t.format(f.lower()) for f in findings])
    scale = float(model.logit_scale.exp())

    # forward equivalence: patching must not change the model's output
    x0 = load_image(recs[0][0], mean, std).to(dev)
    with torch.no_grad():
        ref = model.visual(x0).cpu()
    fns = {}                                             # one method object per finding direction
    blur = lambda x: TF.gaussian_blur(x, kernel_size=41, sigma=10.0)
    rows, t0, n_img = [], time.time(), 0
    for k, (path, masks) in enumerate(recs):
        x = load_image(path, mean, std).to(dev)
        for f, mask in masks.items():
            if not mask.any():
                continue
            j = findings.index(f)
            text = torch.stack([T_pos[j], T_neg[j]])
            zs = ZeroShot(model.visual, text, scale).to(dev).eval()
            if f not in fns:
                fns[f] = build_method(a.method, a.model, model.visual, (T_pos[j] - T_neg[j]).detach(),
                                      a.gamma, a.attn)
                if not rows and not fns.get("_checked"):
                    with torch.no_grad():
                        change = float((model.visual(x0).cpu() - ref).abs().max())
                    print(f"{a.model}: {len(recs)} images, {len(findings)} findings; forward change after "
                          f"building the method {change:.2e}", flush=True)
                    if change > 1e-3:
                        raise SystemExit("patched model is not forward-equivalent")
                    fns["_checked"] = True
            with torch.no_grad():
                z = zs(x)[0].float().cpu()
            prob = float(z.softmax(-1)[0])
            pmap, cons = fns[f](x)
            pmap = np.nan_to_num(np.asarray(pmap, dtype=np.float64))
            others = np.zeros_like(mask)
            for g, m2 in masks.items():
                if g != f:
                    others |= m2 & ~mask
            row = {"index": k, "img_name": os.path.basename(path), "finding": f, "correct1": float(prob > 0.5),
                   "prob_target": prob, "conservation": cons, "area": float(mask.mean()),
                   "n_findings": len(masks)}
            row.update(SE.score(pmap, mask, others))
            row["srg"], row["auc_morf"], row["auc_lerf"] = SE.srg(zs, x, pmap, 0, blur(x))
            rows.append(row)
        model.zero_grad(set_to_none=True)
        n_img += 1
        if n_img % 50 == 0:
            m = lambda key: np.nanmean([r[key] for r in rows])
            print(f"  {a.model} {tag} {a.split} {n_img} imgs / {len(rows)} findings ({time.time() - t0:.0f}s) "
                  f"zero-shot {m('correct1'):.3f} point {m('point'):.3f} RMA-a {m('energy_excess'):+.3f} "
                  f"SRG {m('srg'):+.3f}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    keys = sorted({kk for r in rows for kk in r})
    np.savez(out, **{kk: np.array([r.get(kk, np.nan) for r in rows]) for kk in keys})
    summ = {kk: np.nanmean([r[kk] for r in rows]) for kk in
            ("correct1", "point", "point_tol", "point_smooth", "energy_excess", "rra", "prec_top1", "srg",
             "conservation")}
    small = [r for r in rows if r["area"] < 0.01]
    print(f"DONE chestxdet_{a.split} {a.model} {tag} images={n_img} findings={len(rows)} " +
          " ".join(f"{kk}={v:.3f}" for kk, v in summ.items()) +
          f" | <1% area n={len(small)} point={np.nanmean([r['point'] for r in small]):.3f}"
          f" RMA-a={np.nanmean([r['energy_excess'] for r in small]):+.3f} -> {out}")


if __name__ == "__main__":
    main()
