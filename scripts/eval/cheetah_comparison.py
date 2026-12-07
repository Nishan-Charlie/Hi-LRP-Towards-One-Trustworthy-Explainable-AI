"""Cross-architecture comparison figure (paper Fig. 1) on one photo (default images/cheetah.jpg).

HiLRP's class-level LRP patches would perturb the baselines' gradients if run in the same
process, and hilrp.variants allows one configuration per process, so the maps are made in
separate runs, HiLRP at the final settings of the revision (FINAL below, as in the 1,000-image
grid):

  python scripts/eval/cheetah_comparison.py baselines            # vanilla models, all four
  python scripts/eval/cheetah_comparison.py hilrp <backbone>      # one process per backbone
  python scripts/eval/cheetah_comparison.py assemble              # grid PDF/PNG + input thumbnail

Grid: rows = Swin-B, PVT-v2-b2, EfficientViT-B2, MobileViT-v2; columns = HiLRP, Grad-CAM,
Grad-CAM++, Integrated Grad, SmoothGrad. Same image and same (predicted) class in every row, so
Grad-CAM's collapse on EfficientViT's linear attention is directly comparable. The input is
written once, as a separate thumbnail, for the figure's side column. The badges carry the
dataset-level Pointing scores of the 1,000-image grid (results/summary1000.json).

Override the image with QUAL_IMG (path). Assumes CWD = repo root.
"""
import os
import sys
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # scripts/ (figstyle)

IMG = os.environ.get("QUAL_IMG", "images/cheetah.jpg")
TMP = os.path.join("results", "cheetah_tmp")
OUT_DIR = os.path.join("figures", "eval")
os.makedirs(TMP, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

MODELS = ["swin_base_patch4_window7_224", "pvt_v2_b2", "efficientvit_b2", "mobilevitv2_100"]
LABELS = {"swin_base_patch4_window7_224": "Swin-B", "pvt_v2_b2": "PVT-v2-b2",
          "efficientvit_b2": "EfficientViT-B2", "mobilevitv2_100": "MobileViT-v2"}
BASELINES = ["grad_cam", "grad_cam_plus_plus", "integrated_gradients", "smoothgrad"]
TITLES = ["HiLRP (ours)", "Grad-CAM", "Grad-CAM++", "Integr. Grad", "SmoothGrad"]
FINAL = {"swin_base_patch4_window7_224": {"gamma": 0.1}, "pvt_v2_b2": {"gamma": 0.1},
         "efficientvit_b2": {"attn": "attnlrp", "conv_gamma": 0.02, "gamma": 0.1},
         "mobilevitv2_100": {"gamma": 0.1}}
BADGES = {(2, 0): ("#1a7f37", "Pointing 0.87"), (2, 1): ("#c62828", "Pointing 0.32")}   # EfficientViT-B2
COLLAPSE_ROW = 2  # EfficientViT-B2
SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def _preprocess():
    from PIL import Image
    from torchvision import transforms
    t = transforms.Compose([transforms.Resize((SIZE, SIZE)), transforms.ToTensor(),
                            transforms.Normalize(mean=list(MEAN), std=list(STD))])
    return t(Image.open(IMG).convert("RGB")).unsqueeze(0)


def _map2d(m):
    m = m[0] if getattr(m, "ndim", 2) == 3 else m
    return m.detach().cpu().numpy() if torch.is_tensor(m) else np.asarray(m)


def run_baselines():
    from xai_bench.registry import MODELS as REG, METHODS
    device = "cuda" if torch.cuda.is_available() else "cpu"
    xn = _preprocess()
    rgb = np.clip(xn[0].numpy().transpose(1, 2, 0) * STD + MEAN, 0, 1)
    np.save(os.path.join(TMP, "__input.npy"), rgb)
    for name in MODELS:
        mw = REG.get(name)(); mw.model.eval().to(device)
        x = xn.to(device)
        with torch.no_grad():
            t = int(mw(x).argmax())
        for meth in BASELINES:
            fn = METHODS.get(meth)(model_wrapper=mw, model=mw.model)
            np.save(os.path.join(TMP, f"{name}__{meth}.npy"), _map2d(fn(x, t)))
        print(f"baselines {LABELS[name]}: pred {t} done", flush=True)


def run_hilrp(name):
    from figstyle import lxt_transformers_shim
    lxt_transformers_shim()
    from xai_bench.registry import MODELS as REG
    from xai_bench.models.timm_models import InputStatsAdapter
    from scripts.eval.scene_eval import build_method
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mw = REG.get(name)(); mw.model.eval().to(device)
    inner, adapter = mw.model, None
    if isinstance(inner, InputStatsAdapter):
        adapter, inner = inner, inner.model
    x = _preprocess().to(device)
    with torch.no_grad():
        t = int(mw(x).argmax())
    pm, cons = build_method("hilrp", mw, inner, adapter, FINAL[name])(x, t)
    np.save(os.path.join(TMP, f"{name}__hilrp.npy"), pm)
    print(f"hilrp {LABELS[name]} {FINAL[name]}: pred {t}, pixel sum / logit {cons:.2f}", flush=True)


def _heat(mp):
    from scipy.ndimage import gaussian_filter, zoom
    h = np.abs(np.asarray(mp, dtype=np.float64))
    if h.shape[0] != SIZE:
        h = zoom(h, SIZE / h.shape[0], order=1)
    h = gaussian_filter(h, sigma=2.5)
    return np.clip(h / (np.percentile(h, 99.0) + 1e-12), 0, 1)


def assemble():
    from figstyle import apply_paper_style
    apply_paper_style()
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    rgb = np.load(os.path.join(TMP, "__input.npy"))
    plt.imsave(os.path.join(OUT_DIR, "arch_method_input.png"), rgb)
    cols = ["hilrp"] + BASELINES
    n_r, n_c = len(MODELS), len(cols)
    W, left, top = 3.30, 0.17, 0.16                 # printed size in inches: authored at 1:1
    panel = (W - left) / n_c
    H = panel * n_r + top
    fig, ax = plt.subplots(n_r, n_c, figsize=(W, H),
                           gridspec_kw=dict(left=left / W, right=1, bottom=0, top=1 - top / H,
                                            wspace=0.025, hspace=0.025))
    gray = rgb.mean(2, keepdims=True).repeat(3, 2) * 0.55 + 0.15
    for r, key in enumerate(MODELS):
        for c, meth in enumerate(cols):
            a = ax[r, c]
            a.imshow(gray)
            p = os.path.join(TMP, f"{key}__{meth}.npy")
            if os.path.exists(p):
                h = _heat(np.load(p))
                a.imshow(h, cmap="turbo", alpha=np.clip(h * 1.1, 0, 1))
            a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
        ax[r, 0].set_ylabel(LABELS[key], fontsize=7, labelpad=2)
    for c, title in enumerate(TITLES):
        ax[0, c].set_title(title, fontsize=7, pad=2)
    for (r, c), (color, text) in BADGES.items():
        a = ax[r, c]
        a.add_patch(Rectangle((1, 1), SIZE - 3, SIZE - 3, fill=False, edgecolor=color, linewidth=1.6, zorder=10))
        a.text(0.5, 0.955, text, transform=a.transAxes, ha="center", va="top", fontsize=5.5,
               color="white", fontweight="bold", zorder=11,
               bbox=dict(boxstyle="round,pad=0.18", facecolor=color, edgecolor="none"))
    out = os.path.join(OUT_DIR, "arch_method_comparison")
    fig.savefig(out + ".png", dpi=400)
    fig.savefig(out + ".pdf", dpi=400)
    print("wrote", out + ".pdf", f"({W:.2f} x {H:.2f} in)")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "assemble"
    if mode == "hilrp":
        run_hilrp(sys.argv[2])
    else:
        {"baselines": run_baselines, "assemble": assemble}[mode]()
