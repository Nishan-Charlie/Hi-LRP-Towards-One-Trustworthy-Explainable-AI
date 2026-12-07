#!/usr/bin/env python
"""Paper figure: qualitative comparison with failure cases (R1.2), authored at its printed size.

Two steps, so the layout can be changed without recomputing a map:

  compute  (GPU, one process per panel)  maps for the images picked by a fixed rule and seed
           python scripts/eval/figure_qualitative.py compute --dataset coco_val \
               --model swin_base_patch4_window7_224 --rule multi --hilrp-config gamma=0.1 --out a.npz
  plot     (CPU)  python scripts/eval/figure_qualitative.py plot a.npz b.npz --out fig.pdf

Worst cases (R1.2): --rule worst takes the correctly classified images with the lowest HiLRP
RMA-area in the stored full-set results (--scores, one or more scene_eval files), one panel file per
backbone; merge then puts one column per backbone into a single panel:
  python scripts/eval/figure_qualitative.py compute --dataset imagenets_full --model pvt_v2_b2       --rule worst --n 1 --scores 'results/scene/imagenets_full__pvt_v2_b2__hilrp_gamma-0.1_part*'       --hilrp-config gamma=0.1 --out w_pvt.npz
  python scripts/eval/figure_qualitative.py merge w_swin.npz w_pvt.npz ... --out worst.npz

The images are the same as qualitative_grid.py's (same rule, seed and target choice). Every metric and
every peak marker is computed on the raw map; only the drawn pixel-level maps are lightly blurred.
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
METHODS = ("hilrp", "grad_cam", "integrated_gradients")
ROWS = {"hilrp": "HiLRP\n(ours)", "grad_cam": "Grad-CAM", "integrated_gradients": "Integrated\nGradients"}
MODEL_LABEL = {"swin_base_patch4_window7_224": "Swin-B", "efficientvit_b2": "EfficientViT-B2", "pvt_v2_b2": "PVT-v2",
               "maxvit_small_tf_224": "MaxViT-S", "vit_base_patch16_224": "ViT-B/16"}
RULE_LABEL = {"multi": "Multi-object scenes", "small": "Scenes with a small object", "random": "Random images",
              "worst": "Worst case per backbone"}
DATA_LABEL = {"coco_val": "COCO val", "imagenets_full": "ImageNet-S val"}


def pick_worst(dataset, n, scores, data=None):
    """The n correctly classified images with the lowest HiLRP RMA-area in the stored results."""
    import glob
    from scripts.eval.scene_eval import iter_records, shard_paths
    idx, rma = [], []
    for f in sorted(glob.glob(scores)):
        z = np.load(f)
        ok = (z["correct1"] == 1) & np.isfinite(z["energy_excess"])
        idx += list(z["index"][ok]); rma += list(z["energy_excess"][ok])
    order = [int(idx[i]) for i in np.argsort(rma)[:n]]
    found = {k: rec for k, rec in iter_records(shard_paths(dataset, data), 0, 1, 0) if k in order}
    print("worst indices", order, "RMA-area", [round(float(v), 3) for v in np.sort(rma)[:n]])
    return [found[k] for k in order], len(rma)
BLUR = 1.5                                   # display only, HiLRP and Integrated Gradients


def compute(a):
    import torch
    from scripts.eval.qualitative_grid import build_method, class_name, pick, score
    from scripts.eval.scene_eval import IM_MEAN, IM_STD, groups_of
    from xai_bench.registry import MODELS
    import xai_bench.models  # noqa: F401
    from xai_bench.models.timm_models import InputStatsAdapter

    cfg = {}
    for kv in filter(None, a.hilrp_config.split(",")):
        k, v = kv.split("=")
        cfg[k] = float(v) if k in ("gamma", "conv_gamma") else v
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mw = MODELS.get(a.model)()
    mw.model.eval().to(dev)
    inner, adapter = mw.model, None
    if isinstance(inner, InputStatsAdapter):
        adapter, inner = inner, inner.model
    recs, pool = (pick_worst(a.dataset, a.n, a.scores, a.data) if a.rule == "worst"
                  else pick(a.dataset, a.rule, a.n, a.seed, a.data))
    print(f"{len(recs)} of {pool} images matching rule '{a.rule}'")
    items = []
    for rec in recs:
        img = rec["image"].float() / 255
        x = ((img[None] - IM_MEAN) / IM_STD).to(dev)
        groups, _ = groups_of(rec)
        ids = sorted({i for g in groups for i in g[1]})
        with torch.no_grad():
            logits = mw.model(x)[0]
        t = ids[int(logits[ids].argmax())]
        region = next(g[2] for g in groups if t in g[1])
        others = np.zeros_like(region)
        for g in groups:
            if t not in g[1]:
                others |= g[2]
        items.append(dict(img=img.permute(1, 2, 0).numpy(), x=x, t=t, region=region, others=others,
                          name=class_name(t), correct=int(logits.argmax()) == t))
    out = dict(img=[i["img"] for i in items], region=[i["region"] for i in items],
               others=[i["others"] for i in items], name=[i["name"] for i in items],
               correct=[i["correct"] for i in items])
    for m in ("grad_cam", "integrated_gradients", "hilrp"):       # HiLRP last: its rules are class-level patches
        fn = build_method(m, mw, inner, adapter, cfg if m == "hilrp" and cfg else None)
        maps, rma, hit, peak = [], [], [], []
        for it in items:
            pm = np.nan_to_num(np.asarray(fn(it["x"], it["t"])[0], dtype=np.float64))
            s = score(pm, it["region"], it["others"])
            maps.append(pm); rma.append(s["energy_excess"]); hit.append(bool(s["point"]))
            peak.append(np.unravel_index(np.argmax(pm), pm.shape))
        out.update({m: maps, m + "_rma": rma, m + "_hit": hit, m + "_peak": peak})
        print(m, "hits", sum(hit), "of", len(hit), "mean RMA-a %.3f" % np.mean(rma))
    np.savez_compressed(a.out, model=a.model, rule=a.rule, config=a.hilrp_config, seed=a.seed, dataset=a.dataset,
                        **{k: np.asarray(v) for k, v in out.items()})
    print("saved", a.out)


def merge(a):
    """One panel from several single-backbone panel files: column c is panel c's first image, headed by
    its backbone and class."""
    zs = [np.load(p) for p in a.panels]
    keys = [k for k in zs[0].files if k not in ("model", "rule", "config", "seed", "dataset", "name")]
    out = {k: np.stack([z[k][0] for z in zs]) for k in keys}
    out["name"] = np.array([MODEL_LABEL.get(str(z["model"]), str(z["model"])) + ": " + str(z["name"][0]) for z in zs])
    np.savez_compressed(a.out, model="five backbones", rule=str(zs[0]["rule"]), dataset=str(zs[0]["dataset"]),
                        config=";".join(str(z["config"]) for z in zs), seed=0, **out)
    print("merged", len(zs), "->", a.out)


def plot(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.lines import Line2D
    from matplotlib.colors import LinearSegmentedColormap
    from scipy.ndimage import gaussian_filter

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "pdf.fonttype": 42, "axes.linewidth": 0.5})
    INK, MUTED = "#1a1a1a", "#555555"
    POS, NEG = (0.79, 0.09, 0.11), (0.10, 0.32, 0.75)
    TARGET, OTHER, HIT, MISS = "#19d24b", "#19c5e6", "#ffd400", "#ffffff"
    cmap = LinearSegmentedColormap.from_list("ev", [NEG, (1, 1, 1), POS])
    panels = [np.load(p) for p in a.panels]
    n = len(panels[0]["name"])
    W = a.width
    left, right, gap, head, strip, foot = 0.48, 0.03, 0.03, 0.29, 0.24, 0.47      # inches
    cell = (W - left - right - gap * (n - 1)) / n
    panel_h = head + strip + 4 * cell + 3 * gap
    H = len(panels) * panel_h + 0.10 * (len(panels) - 1) + foot
    fig = plt.figure(figsize=(W, H))

    def axes(x, y_top, w, h):
        ax = fig.add_axes([x / W, 1 - (y_top + h) / H, w / W, h / H])
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#b5b5b5")
        return ax

    def outline(ax, mask, color, lw, ls="solid"):
        if mask.any() and not mask.all():
            ax.contour(mask.astype(float), levels=[0.5], colors="black", linewidths=lw + 0.9, alpha=0.55,
                       linestyles="solid" if ls == "solid" else ls)
            ax.contour(mask.astype(float), levels=[0.5], colors=color, linewidths=lw, linestyles=ls)

    def evidence(ax, img, pm, method):
        gray = img.mean(-1, keepdims=True).repeat(3, -1) * 0.55 + 0.42
        ax.imshow(gray)
        v = pm if method == "grad_cam" else gaussian_filter(pm, BLUR)
        lim = np.percentile(np.abs(v), 99.5) + 1e-12
        u = np.clip(v / lim, -1, 1)
        rgba = np.zeros(u.shape + (4,))
        rgba[u >= 0, :3], rgba[u < 0, :3] = POS, NEG
        rgba[..., 3] = np.abs(u) * 0.95
        ax.imshow(rgba)

    def corner(region, peaks):
        # the corner (the same for a whole column) whose badge hides least of the target and of the peaks
        S = region.shape[0]
        bw, bh = int(0.44 * S), int(0.22 * S)

        def cost(rl):
            xs = slice(S - bw, S) if rl[0] else slice(0, bw)
            ys = slice(S - bh, S) if rl[1] else slice(0, bh)
            hit = sum(xs.start - 12 <= px < xs.stop + 12 and ys.start - 12 <= py < ys.stop + 12 for py, px in peaks)
            return hit + 3 * region[ys, xs].mean()
        return min([(True, True), (False, True), (True, False), (False, False)], key=cost)

    y = 0.0
    for p_i, z in enumerate(panels):
        if len(panels) > 1:
            fig.text(0.0, 1 - (y + 0.14) / H, f"({'ab'[p_i]})", fontsize=10.5, fontweight="bold", color=INK,
                     va="center")
        fig.text((0.30 if len(panels) > 1 else 0.0) / W, 1 - (y + 0.14) / H, RULE_LABEL[str(z["rule"])],
                 fontsize=10.5, fontweight="bold", color=INK, va="center")
        where = DATA_LABEL.get(str(z["dataset"]), str(z["dataset"]))
        if str(z["model"]) in MODEL_LABEL:
            where = MODEL_LABEL[str(z["model"])] + ", " + where
        fig.text(1 - right / W, 1 - (y + 0.14) / H, where,
                 fontsize=9.5, color=MUTED, va="center", ha="right")
        fig.add_artist(Line2D([0, 1], [1 - (y + 0.29) / H] * 2, color="#c9c9c9", lw=0.6))
        y0 = y + head + strip
        for c in range(n):
            x = left + c * (cell + gap)
            words = str(z["name"][c]).replace("_", " ")
            if len(words) > 11 and " " in words:
                k = min((i for i, ch in enumerate(words) if ch == " "), key=lambda i: abs(i - len(words) / 2))
                words = words[:k] + "\n" + words[k + 1:]
            elif len(words) > 13:
                words = words[:12] + "."
            fig.text((x + cell / 2) / W, 1 - (y0 - 0.04) / H, words, fontsize=7.8, color=INK, ha="center", va="bottom",
                     linespacing=0.95)
            ax = axes(x, y0, cell, cell)
            ax.imshow(z["img"][c])
            outline(ax, z["others"][c], OTHER, 0.7, "dashed")
            outline(ax, z["region"][c], TARGET, 1.0)
            for r, m in enumerate(METHODS, start=1):
                ax = axes(x, y0 + r * (cell + gap), cell, cell)
                evidence(ax, z["img"][c], z[m][c], m)
                outline(ax, z["region"][c], TARGET, 0.8)
                py, px = z[m + "_peak"][c]
                hit = bool(z[m + "_hit"][c])
                if hit:
                    ax.plot(px, py, "o", mfc=HIT, mec="black", mew=0.8, ms=5.2, clip_on=False, zorder=10)
                else:
                    ax.plot(px, py, "X", mfc=MISS, mec="black", mew=0.8, ms=6.0, clip_on=False, zorder=10)
                rma = [round(float(z[q + "_rma"][c]), 2) for q in METHODS]
                best = round(float(z[m + "_rma"][c]), 2) == max(rma)
                right_, low = corner(z["region"][c], [z[q + "_peak"][c] for q in METHODS])
                ax.text(0.97 if right_ else 0.03, 0.03 if low else 0.97,
                        f"{z[m + '_rma'][c]:+.2f}".replace("-", "−"), transform=ax.transAxes,
                        fontsize=7.5, ha="right" if right_ else "left", va="bottom" if low else "top", color=INK,
                        fontweight="bold" if best else "normal",
                        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88))
        for r, lab in enumerate(["Input"] + [ROWS[m] for m in METHODS]):
            yc = y0 + r * (cell + gap) + cell / 2
            fig.text((left - 0.21) / W, 1 - yc / H, lab, fontsize=9, color=INK, rotation=90, ha="center", va="center",
                     linespacing=1.0, fontweight="bold" if "HiLRP" in lab else "normal")
        y = y0 + 4 * cell + 3 * gap + 0.10

    # one legend for both panels
    yl = H - foot + 0.10
    h = [Line2D([], [], color=TARGET, lw=1.8, path_effects=[pe.withStroke(linewidth=2.8, foreground="#444444")], label="Target"),
         Line2D([], [], color=OTHER, lw=1.5, ls=(0, (2.2, 1.4)), label="Other objects"),
         Line2D([], [], marker="o", ls="", mfc=HIT, mec="black", ms=6, label="Peak on target"),
         Line2D([], [], marker="X", ls="", mfc=MISS, mec="black", ms=6.5, label="Peak off target")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.0, 1 - (yl - 0.06) / H), ncol=2, frameon=False, fontsize=8.5,
               handlelength=1.6, columnspacing=1.2, handletextpad=0.5, borderaxespad=0, labelspacing=0.35)
    cb_w = 1.35
    cax = fig.add_axes([1 - (cb_w + 0.33) / W, 1 - (yl + 0.11) / H, cb_w / W, 0.11 / H])
    cax.imshow(np.linspace(-1, 1, 256)[None], aspect="auto", cmap=cmap, extent=[0, 1, 0, 1])
    cax.set_yticks([]); cax.set_xticks([0, 0.5, 1]); cax.set_xticklabels(["against", "0", "for class"], fontsize=8.5)
    cax.tick_params(length=2, width=0.5, pad=1.5, color=MUTED)
    fig.savefig(a.out, dpi=300)
    if a.out.endswith(".pdf"):
        fig.savefig(a.out[:-4] + ".png", dpi=200)
    print("saved", a.out, "%.2f x %.2f in" % (W, H))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compute")
    c.add_argument("--dataset", default="coco_val"); c.add_argument("--model", required=True)
    c.add_argument("--rule", required=True, choices=("small", "multi", "random", "worst"))
    c.add_argument("--scores", default=None, help="--rule worst: glob of scene_eval result files")
    c.add_argument("--n", type=int, default=6); c.add_argument("--seed", type=int, default=0)
    c.add_argument("--data", default=None); c.add_argument("--hilrp-config", default="")
    c.add_argument("--out", required=True)
    p = sub.add_parser("plot")
    p.add_argument("panels", nargs="+"); p.add_argument("--out", required=True)
    p.add_argument("--width", type=float, default=4.8, help="printed width in inches (\\linewidth)")
    m = sub.add_parser("merge")
    m.add_argument("panels", nargs="+"); m.add_argument("--out", required=True)
    a = ap.parse_args()
    {"compute": compute, "plot": plot, "merge": merge}[a.cmd](a)
