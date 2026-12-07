"""Multi-modal HiLRP on CLIP (ViT-B/16), text-conditioned attribution on clean
single-object images (koala, panda, owl). Qualitative demonstration: a caption
matching the image concentrates positive relevance on the object; an unrelated
caption does not. Regenerates figures/hilrp/clip_multimodal.{png,pdf}.

Maps are cached to results/figure_cache/clip_multimodal.npz on the first run:

  python scripts/hilrp/clip_custom_images.py            compute + plot
  python scripts/hilrp/clip_custom_images.py --replot   plot from the cache
  --images DIR   folder holding koala.jpg, panda.jpg and owl.jpg (default: images)
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))                       # <repo>/scripts

import numpy as np
from PIL import Image

from figstyle import apply_paper_style, lxt_transformers_shim, save, FS_ANNOT, FS_TITLE

lxt_transformers_shim()
import torch
import open_clip

from hilrp.viz import normalize_for_display

apply_paper_style()
import matplotlib.pyplot as plt

OUT = "figures/hilrp"
CACHE = os.path.join("results", "figure_cache", "clip_multimodal.npz")
os.makedirs(OUT, exist_ok=True)

IMG_DIR = sys.argv[sys.argv.index("--images") + 1] if "--images" in sys.argv else "images"
# (image file, matching caption, unrelated caption)
ITEMS = [
    ("koala.jpg", "a photo of a koala", "a photo of a car"),
    ("panda.jpg", "a photo of a giant panda", "a photo of a car"),
    ("owl.jpg",   "a photo of an owl", "a photo of a car"),
]
PATCH = 16      # CLIP ViT-B/16 sees the image as a 14 x 14 grid of 16-pixel patches


def compute():
    from hilrp.clip_lxt import attribute_clip_image_text, ensure_patched
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
    model.eval()
    tok = open_clip.get_tokenizer("ViT-B-16")
    ensure_patched()

    rows, store = [], {}
    for i, (path, cap_ok, cap_no) in enumerate(ITEMS):
        pil = Image.open(os.path.join(IMG_DIR, path)).convert("RGB")
        x = preprocess(pil).unsqueeze(0)                      # CLIP-normalized [1,3,224,224]
        # display the same resize + centre crop the model sees (no normalization)
        crop = preprocess.transforms[:2]
        for tf in crop:
            pil = tf(pil)
        disp = np.asarray(pil, dtype=np.float64) / 255.0
        with torch.no_grad():
            te = model.encode_text(tok([cap_ok, cap_no]))
            te = te / te.norm(dim=-1, keepdim=True)
        r_ok = attribute_clip_image_text(model, x, te[0].detach())
        r_no = attribute_clip_image_text(model, x, te[1].detach())
        m_ok = np.asarray(r_ok["pixel_map"])
        m_no = np.asarray(r_no["pixel_map"])
        rows.append((disp, cap_ok, m_ok, float(r_ok["similarity"]),
                     cap_no, m_no, float(r_no["similarity"])))
        store.update({f"img{i}": disp, f"ok{i}": m_ok, f"no{i}": m_no,
                      f"sim{i}": np.array([r_ok["similarity"], r_no["similarity"]],
                                          dtype=np.float64)})
        print(f"{path}: sim(ok)={r_ok['similarity']:.2f} sim(no)={r_no['similarity']:.2f}",
              flush=True)

    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez_compressed(CACHE, **store)
    print(f"cached maps -> {CACHE}")
    return rows


def from_cache():
    z = np.load(CACHE)
    rows = []
    for i, (_, cap_ok, cap_no) in enumerate(ITEMS):
        sim = z[f"sim{i}"]
        rows.append((z[f"img{i}"], cap_ok, z[f"ok{i}"], float(sim[0]),
                     cap_no, z[f"no{i}"], float(sim[1])))
    return rows


def patch_map(m):
    """Sum the pixel relevance over each 16 x 16 patch (sums are what LRP conserves), then
    upsample bilinearly for display: the per-pixel map is dominated by the patch-embedding
    stride pattern, which is noise for reading where the evidence lies."""
    import torch.nn.functional as F
    m = torch.as_tensor(np.asarray(m, dtype=np.float32))[None, None]
    g = F.avg_pool2d(m, PATCH) * PATCH * PATCH
    return F.interpolate(g, size=m.shape[-2:], mode="bilinear", align_corners=False)[0, 0].numpy()


def overlay(ax, disp, m, v):
    """Signed relevance on a lightened grey copy of the image; opacity grows with |R|."""
    grey = disp.mean(-1, keepdims=True).repeat(3, -1) * 0.55 + 0.45
    ax.imshow(grey)
    rgba = plt.colormaps["bwr"](np.clip(m / v, -1, 1) * 0.5 + 0.5)
    rgba[..., 3] = np.clip(np.abs(m) / v, 0, 1) ** 0.8 * 0.85
    ax.imshow(rgba)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4); s.set_color("0.6")


def make_figure(rows):
    n = len(rows)
    W = 3.6                       # printed width in inches (\includegraphics at this width)
    left = 0.30                   # room for the row labels
    panel = (W - left) / n
    fig, ax = plt.subplots(2, n, figsize=(W, 2 * panel + 0.18),
                           gridspec_kw=dict(left=left / W, right=1, bottom=0, top=1 - 0.18 / (2 * panel + 0.18),
                                            wspace=0.03, hspace=0.03))
    for c, (disp, cap_ok, m_ok, sim_ok, cap_no, m_no, sim_no) in enumerate(rows):
        g_ok, g_no = patch_map(m_ok), patch_map(m_no)
        v = np.percentile(np.abs(np.concatenate([g_ok.ravel(), g_no.ravel()])), 99.5)   # one scale per object
        for r, (g, sim) in enumerate([(g_ok, sim_ok), (g_no, sim_no)]):
            overlay(ax[r, c], disp, g, v)
            ax[r, c].text(0.97, 0.04, f"$s$ = {sim:.2f}", transform=ax[r, c].transAxes,
                          ha="right", va="bottom", fontsize=FS_ANNOT,
                          bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        ax[0, c].set_title(cap_ok.replace("a photo of ", "").replace("a ", "").replace("an ", ""),
                           fontsize=FS_TITLE, pad=2)
    ax[0, 0].set_ylabel("Matching", fontsize=FS_TITLE, labelpad=2)
    ax[1, 0].set_ylabel("“a photo of a car”", fontsize=FS_TITLE, labelpad=2)
    save(fig, os.path.join(OUT, "clip_multimodal"), also_pdf=True)


if __name__ == "__main__":
    if "--replot" in sys.argv and os.path.exists(CACHE):
        make_figure(from_cache())
    else:
        make_figure(compute())
