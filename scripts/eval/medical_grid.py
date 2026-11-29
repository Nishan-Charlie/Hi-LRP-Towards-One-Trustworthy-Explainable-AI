#!/usr/bin/env python
"""Qualitative grid for the medical evaluation: BiomedCLIP maps on Kvasir-SEG / ISIC 2018.

Images are picked by a fixed rule, written before looking at any map: `--n` images evenly
spaced over the sorted file list. Each panel shows the positive part of the map over the
image, the expert mask as a contour, and the panel's RMA - area (relevance mass inside the
mask minus the mask's area) and whether the map's peak falls inside the mask.

Baselines are computed before HiLRP, because HiLRP's patches are class-level and process-wide.

    python scripts/eval/medical_grid.py --dataset kvasir --n 8 --out figures/medical/kvasir_grid.png
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.eval import medical_eval as ME  # noqa: E402
from scripts.eval import scene_eval as SE  # noqa: E402

COLUMNS = (("grad_cam", {}, "Grad-CAM"),
           ("input_x_gradient", {}, "Input x Grad"),
           ("integrated_gradients", {}, "Integrated Grad."),
           ("hilrp", {"attn": "cp"}, "HiLRP (CP-LRP attn.)"),
           ("hilrp", {"attn": "attnlrp"}, "HiLRP (AttnLRP attn.)"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(ME.DATASETS))
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--root", default=ME.ROOT)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-npz", default=None, help="also save the raw maps (for the website)")
    a = ap.parse_args()

    import glob
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import open_clip
    import torchvision.transforms as T

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = open_clip.create_model_from_pretrained(ME.CKPT)
    tok = open_clip.get_tokenizer(ME.CKPT)
    model.eval().to(dev)
    norm = next(t for t in preprocess.transforms if isinstance(t, T.Normalize))
    mean = torch.tensor(norm.mean).view(1, 3, 1, 1)
    std = torch.tensor(norm.std).view(1, 3, 1, 1)
    cfg = ME.DATASETS[a.dataset]
    with torch.no_grad():
        text = model.encode_text(tok(list(cfg["prompts"])).to(dev)).float()
        text = text / text.norm(dim=-1, keepdim=True)
    scale = float(model.logit_scale.exp())
    zs = ME.ZeroShot(model.visual, text, scale).to(dev).eval()

    paths = sorted(glob.glob(os.path.join(a.root, cfg["images"])))
    pick = [paths[i] for i in np.linspace(0, len(paths) - 1, a.n).round().astype(int)]
    data = [ME.load_pair(p, cfg["mask"](p), mean, std) for p in pick]
    probs = []
    with torch.no_grad():
        for x, _ in data:
            probs.append(float(zs(x.to(dev))[0].softmax(-1)[0]))

    maps = {}                                           # column index -> list of maps
    for c, (name, kw, _) in enumerate(COLUMNS):         # HiLRP columns come last
        fn = ME.build_method(name, model, model.visual, text, "contrast", **kw)
        maps[c] = [np.nan_to_num(np.asarray(fn(x.to(dev))[0], np.float64)) for x, _ in data]
        model.zero_grad(set_to_none=True)

    rows, cols = len(pick), len(COLUMNS) + 1
    fig, axes = plt.subplots(rows, cols, figsize=(2.1 * cols, 2.1 * rows))
    for r, ((x, mask), p) in enumerate(zip(data, pick)):
        img = (x[0] * std[0] + mean[0]).permute(1, 2, 0).clamp(0, 1).numpy()
        ax = axes[r, 0]
        ax.imshow(img)
        ax.contour(mask, levels=[0.5], colors="lime", linewidths=1.0)
        ax.set_title(f"{os.path.basename(p)[:14]}\np(target)={probs[r]:.2f}", fontsize=7)
        for c in range(len(COLUMNS)):
            m = maps[c][r]
            s = SE.score(m, mask, np.zeros_like(mask))
            pos = np.clip(m, 0, None)
            pos = pos / pos.max() if pos.max() > 0 else pos
            ax = axes[r, c + 1]
            ax.imshow(img)
            ax.imshow(pos, cmap="jet", alpha=0.5, vmin=0, vmax=1)
            ax.contour(mask, levels=[0.5], colors="white", linewidths=0.8)
            ax.set_title(f"RMA-a {s['energy_excess']:+.2f}  {'hit' if s['point'] else 'miss'}", fontsize=7,
                         color="black" if s["point"] else "red")
            if r == 0:
                ax.set_xlabel("")
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    for c, (_, _, label) in enumerate(COLUMNS):
        axes[0, c + 1].annotate(label, (0.5, 1.32), xycoords="axes fraction", ha="center", fontsize=8,
                                fontweight="bold")
    axes[0, 0].annotate("Image + expert mask", (0.5, 1.32), xycoords="axes fraction", ha="center",
                        fontsize=8, fontweight="bold")
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=130)
    if a.save_npz:
        np.savez_compressed(a.save_npz, names=np.array([os.path.basename(p) for p in pick]),
                            images=np.stack([(x[0] * std[0] + mean[0]).permute(1, 2, 0).clamp(0, 1).numpy()
                                             for x, _ in data]).astype(np.float16),
                            masks=np.stack([m for _, m in data]),
                            **{f"map_{c}": np.stack(maps[c]).astype(np.float32) for c in maps},
                            labels=np.array([l for _, _, l in COLUMNS]))
    print("saved", a.out)


if __name__ == "__main__":
    main()
