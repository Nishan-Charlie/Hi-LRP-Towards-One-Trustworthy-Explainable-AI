"""Plot the layer-wise conservation trace (R1.3) from results/constrace/*.json.

One row of panels, one per backbone, authored at the printed width (\\linewidth, 4.77 in) so the
type stays at 7-8 pt. x runs from the pixels (left) to the output (right) on a common axis:
pixels, the stem or patch embedding, then the outputs of stages 1-4. y is sum(R) / logit, median
over images with the interquartile band, on one shared scale (0-2); 1 is exact. Points above the
scale are drawn at the edge with their value.
Writes HiLRP_PatternRecognition__2nd_Copy_/revision_figures/conservation_trace.{pdf,png}.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from figstyle import apply_paper_style  # noqa: E402

apply_paper_style()
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.join(ROOT, "HiLRP_PatternRecognition__2nd_Copy_", "revision_figures", "conservation_trace")
ORDER = [("swin_base_patch4_window7_224", "Swin-B"), ("pvt_v2_b2", "PVT-v2-b2"),
         ("maxvit_small_tf_224", "MaxViT-S"), ("efficientvit_b2", "EfficientViT-B2")]
# ViT has no stages (one pixel-level value, given in the text); MobileViT is outside the primitives
TICKS = ["Px", "0", "1", "2", "3", "4"]             # Px = pixels; 0 = stem / patch embedding; 1-4 = stage outputs
STYLE = {"hilrp": dict(color="#1f5fbf", ls="-", marker="o", label="HiLRP"),
         "naive": dict(color="#d9531e", ls="--", marker="s", label="A0 (all three replaced)")}
INK, GRID = "#1a1a1a", "#e2e2e2"
YMAX = 2.0


def load(arch, cfg):
    p = os.path.join(ROOT, "results", "constrace", f"{arch}__{cfg}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def series(r):
    """Ratios ordered pixels -> output: the pixel level, then the captures fine -> coarse."""
    vals = np.column_stack([np.array(r["pixel_ratio"], float), np.array(r["stage_ratios"], float)])
    assert vals.shape[1] == len(TICKS), (r["arch"], r["stage_names"])
    return vals


def main():
    W, H = 4.77, 1.72
    fig, axes = plt.subplots(1, len(ORDER), figsize=(W, H), sharey=True,
                             gridspec_kw=dict(left=0.085, right=0.995, bottom=0.25, top=0.80, wspace=0.24))
    x = np.arange(len(TICKS))
    for ax, (arch, title) in zip(axes, ORDER):
        for cfg in ("naive", "hilrp"):
            r = load(arch, cfg)
            if r is None:
                continue
            vals = series(r)
            med = np.nanmedian(vals, 0)
            q1, q3 = np.nanpercentile(vals, 25, 0), np.nanpercentile(vals, 75, 0)
            s = STYLE[cfg]
            ax.fill_between(x, q1, np.minimum(q3, YMAX), color=s["color"], alpha=0.16, lw=0)
            ax.plot(x, np.minimum(med, YMAX), color=s["color"], ls=s["ls"], lw=1.3, marker=s["marker"], ms=3.2,
                    label=s["label"], zorder=3, clip_on=False)
            off = [(xi, m) for xi, m in zip(x, med) if m > YMAX]
            for xi, m in off:                               # off-scale point: drawn at the edge, value beside it
                ax.text(xi - 0.25, YMAX - 0.04, f"↑ {m:.1f}", fontsize=7, color=INK, ha="right", va="top")
        ax.axhline(1.0, color=INK, lw=0.6, ls=":", zorder=1)
        ax.set_ylim(-0.05, YMAX)
        ax.set_xlim(-0.3, len(TICKS) - 0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(TICKS, fontsize=7)
        ax.set_title(title, fontsize=8, color=INK, pad=3)
        ax.tick_params(axis="both", length=2, width=0.5, pad=1.5, labelsize=7, colors=INK)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_linewidth(0.5)
    axes[0].set_ylabel(r"$\sum R\,/\,$logit", fontsize=8, labelpad=2)
    axes[0].set_yticks([0, 0.5, 1, 1.5, 2])
    fig.text(0.54, 0.035, "Pixels (Px), stem (0) and stage outputs 1–4", ha="center", va="bottom", fontsize=8, color=INK)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.54, 1.02),
               fontsize=8, handlelength=2.2, columnspacing=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}.{ext}", dpi=400)
    print("saved", OUT, f"({W} x {H} in)")


if __name__ == "__main__":
    main()
