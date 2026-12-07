#!/usr/bin/env python
"""Write the data tables of the Supplementary Material (LaTeX) from results/supp_numbers.json,
results/summary1000.json and the cost files.

  python scripts/hilrp/make_supp_tables.py supp_numbers.json summary1000.json out.tex [cost_dir]
"""
import glob
import json
import os
import sys

J = json.load(open(sys.argv[1]))
G = json.load(open(sys.argv[2]))["grid"]
OUT = sys.argv[3]
COST = sys.argv[4] if len(sys.argv) > 4 else None
L = []
add = L.append
NAME = {"swin_tiny_patch4_window7_224": "Swin-T", "swin_base_patch4_window7_224": "Swin-B", "pvt_v2_b2": "PVT-v2-b2",
        "maxvit_small_tf_224": "MaxViT-S", "efficientvit_b2": "EfficientViT-B2", "efficientvit_b1": "EfficientViT-B1",
        "vit_base_patch16_224": "ViT-B/16", "deit_base_patch16_224": "DeiT-B", "mobilevitv2_100": "MobileViT-v2",
        "resnet50": "ResNet-50", "convnext_base": "ConvNeXt-B", "mobilevit_s": "MobileViT-v1-S"}


def table(num, caption, label, spec, header, rows, size="\\footnotesize", star=False):
    L.clear()
    add(f"\\setcounter{{table}}{{{num - 1}}}")
    add("\\begin{table}[!tbp]\n  \\centering\n  " + size)
    add(f"  \\caption{{{caption}}}\n  \\label{{{label}}}")
    add(f"  \\begin{{tabular*}}{{\\linewidth}}{{@{{\\extracolsep{{\\fill}}}}{spec}@{{}}}}\n    \\toprule")
    add("    " + header + " \\\\\n    \\midrule")
    for r in rows:
        add("    " + r if r.startswith("\\") else "    " + r + " \\\\")
    add("    \\bottomrule\n  \\end{tabular*}\n\\end{table}\n")
    os.makedirs(OUT, exist_ok=True)                  # OUT is a folder: one file per table, named after its label
    open(os.path.join(OUT, label.replace(":", "-") + ".tex"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")


# ---------------------------------------------------------------- S3 Shapley
order = ["swin_tiny_patch4_window7_224", "swin_base_patch4_window7_224", "pvt_v2_b2", "maxvit_small_tf_224", "efficientvit_b2"]
final = {"swin_tiny_patch4_window7_224": "hilrp_gamma-0.1", "swin_base_patch4_window7_224": "hilrp_gamma-0.1",
         "pvt_v2_b2": "hilrp_gamma-0.1", "maxvit_small_tf_224": "hilrp_attn-attnlrp_gamma-0.1",
         "efficientvit_b2": "hilrp_attn-attnlrp_conv_gamma-0.02_gamma-0.1"}
cfgs = [("HiLRP (final)", None), ("$\\gamma$-CP-LRP, $\\gamma{=}0.1$", "hilrp_gamma-0.1_guard-naive"),
        ("$\\gamma$-CP-LRP, $\\gamma{=}0.25$", "hilrp_gamma-0.25_guard-naive"),
        ("A0: AttnLRP attention, no guard, LRP-0 reduction", "a0"), ("AttnLRP (generic recipe, baseline)", "naive_gamma-0.25"),
        ("Grad-CAM", "grad_cam"), ("Integrated Gradients", "ig"), ("SmoothGrad", "smoothgrad"), ("Saliency", "saliency")]
S, P = J["shapley"], J["shapley_paired_minus_hilrp"]
rows = []
for label, key in cfgs:
    cells = []
    for m in order:
        if key is None:
            v = S[m][final[m]]
            cells.append(f"{v[0]:.3f}")  # no bold: other rows can be higher (A0 on EfficientViT-B2)
            continue
        k = key if key != "a0" else next((t for t in S[m] if "guard-naive_rr-lrp0" in t), None)
        if m.startswith("efficientvit") and key.startswith("hilrp_gamma-") and key.endswith("_guard-naive"):
            g = key[len("hilrp_gamma-"):-len("_guard-naive")]      # gamma-CP-LRP: ONE gamma, the convolutions included
            k = f"hilrp_conv_gamma-{g}_gamma-{g}_guard-naive"
        if k is None or k not in S[m]:
            cells.append("--")
            continue
        v, d = S[m][k], P[m].get(k)
        sig = "" if d is None or (d[1] <= 0 <= d[2]) else ("$^{+}$" if d[0] > 0 else "$^{-}$")
        cells.append(f"{v[0]:.3f}{sig}")
    rows.append(label + " & " + " & ".join(cells))
table(3, "\\textbf{Shapley agreement} (Spearman correlation with sampled Shapley values over SLIC regions; 1,000 ImageNet-S "
      "validation images, 64 permutations, predicted class). $^{+}$/$^{-}$: higher/lower than HiLRP, paired 95\\% bootstrap "
      "interval excluding zero (2,000 resamples). Per-cell intervals are about $\\pm0.013$. $\\gamma$-CP-LRP: CP-LRP attention, the "
      "$\\gamma$-rule on every linear and convolutional layer, identity rules on the \\texttt{torch} normalization and activation "
      "classes only, no guard; CP-LRP runs inside HiLRP's attention ports, without which it has no rule for windowed, spatial-reduction, linear, or multi-axis attention.",
      "tab:s-shapley", "l ccccc", "Method & Swin-T & Swin-B & PVT-v2-b2 & MaxViT-S & EfficientViT-B2", rows)

# ---------------------------------------------------------------- S4 pretraining
rows = []
for r in J["pretraining"]:
    rows.append(f"{r['objective']} & {float(r['similarity']):.3f} & {float(r['labelfree_pointing']):.3f} & {float(r['pixel_cons']):.3f}")
table(4, "\\textbf{Label-free attribution across pretraining objectives} (ViT-B, 1,000 ImageNet-S images). The explained "
      "scalar is the cosine similarity between the \\textsc{cls} embeddings of an image and its horizontal flip (flip "
      "detached). Label-free pointing: the map's maximum inside the bounding box of the ground-truth mask; Pixel sum: relevance at the pixels "
      "divided by the scalar.", "tab:s-pretrain", "l ccc", "Objective & Similarity & Label-free pointing & Pixel sum", rows)

# ---------------------------------------------------------------- S7 checkpoints
rows = [f"{NAME.get(m, m)} & \\texttt{{{t.replace('_', chr(92) + '_')}}}" for m, t in J["timm_tags"].items()]
table(7, "\\textbf{Checkpoints.} Every model is the public \\texttt{timm} checkpoint listed (Hugging Face hub identifier).",
      "tab:s-ckpt", "l l", "Backbone & Checkpoint", rows)

# ---------------------------------------------------------------- S8 grid, box and mask pointing
COLS = ["resnet50", "convnext_base", "vit_base_patch16_224", "deit_base_patch16_224", "swin_base_patch4_window7_224",
        "pvt_v2_b2", "mobilevitv2_100", "efficientvit_b1", "efficientvit_b2", "maxvit_small_tf_224"]
MET = [("grad_cam", "Grad-CAM"), ("grad_cam_plus_plus", "Grad-CAM++"), ("attention_rollout", "Attn.\\ Rollout"),
       ("attention_gradient", "Attn.\\ Grad"), ("saliency", "Saliency"), ("input_x_gradient", "Input$\\times$Grad"),
       ("integrated_gradients", "Integr.\\ Grad"), ("smoothgrad", "SmoothGrad"), ("vargrad", "VarGrad"),
       ("gradient_shap", "GradientSHAP"), ("occlusion", "Occlusion"), ("rise", "RISE"), ("lime", "LIME"),
       ("attnlrp", "AttnLRP"), ("hilrp", "HiLRP")]
rows = []
for k, lab in MET:
    cells = []
    for m in COLS:
        c = G.get(f"{m}|{k}")
        cells.append(f"{c['point_box']:.2f}" if c else "--")
    rows.append(lab + " & " + " & ".join(cells))
undef = [f"{NAME.get(k.split('|')[0])} {k.split('|')[1].replace('_', ' ')} ({v['undefined']})"
         for k, v in G.items() if v["undefined"]]
table(8, "\\textbf{Benchmark grid scored against bounding boxes} (the submission's protocol), on the same 1,000 images as "
      "Table~2 of the main text, which scores against the pixel masks. A method that returns no usable map scores a miss; "
      "this happened for " + "; ".join(undef) + " of the 1,000 images. A uniformly random point scores 0.29 against the masks.",
      "tab:s-gridbox", "l cccccccccc", "Method & R50 & CNX & ViT & DeiT & Swin & PVT & MoV & EV1 & EV2 & MxV", rows, size="\\scriptsize")

# ---------------------------------------------------------------- S9 relevance budget
B = J["budget"]
rows = []
spec = [("swin_base_patch4_window7_224__gamma-0.1", "Swin-B"), ("pvt_v2_b2__gamma-0.1", "PVT-v2-b2"),
        ("vit_base_patch16_224__gamma-0.1", "ViT-B/16"), ("maxvit_small_tf_224__attn-attnlrp_gamma-0.1", "MaxViT-S"),
        ("efficientvit_b2__attn-attnlrp_conv_gamma-0.02_gamma-0.1", "EfficientViT-B2 (final)")]
for g in ("0.0", "0.1", "0.25", "0.5", "1.0"):
    spec.append((f"efficientvit_b2__attn-attnlrp_conv_gamma-{g}_gamma-{g}", f"EfficientViT-B2, $\\gamma{{=}}\\gamma_{{\\text{{conv}}}}{{=}}{g}$"))
for i, (k, lab) in enumerate(spec):
    if k not in B:
        continue
    d = B[k]
    f = lambda c: round(d.get(c, [0.0])[0], 2) + 0.0         # + 0.0 turns -0.0 into 0.0
    if i == 5:
        rows.append("\\midrule")
    rows.append(f"{lab} & {f('pixels'):.2f} & {f('linear|bias'):+.2f} & {f('norm|all'):+.2f} & {f('act|all'):+.2f} & {f('other'):+.2f}")
table(9, "\\textbf{Relevance budget} (medians over 1,000 ImageNet-S images, as shares of the logit). Pixels: relevance reaching "
      "the input. The other columns are the relevance each kind of module absorbs (positive) or creates (negative): "
      "linear and convolutional layers through their (BatchNorm-folded, $\\gamma$-modified) biases; normalizations through "
      "their affine terms; activations (identity rule). Other: what no module accounts for (attention products, the "
      "position embedding and class token, gate products). Per image the columns sum to 1 by construction.",
      "tab:s-budget", "l ccccc", "Backbone & Pixels & Biases & Norms & Activations & Other", rows)

# ---------------------------------------------------------------- S10 Grad-CAM layers
rows = []
for m in ("efficientvit_b2", "efficientvit_b1"):
    for lay, d in J["gradcam_layers"][m].items():
        rows.append(f"{NAME[m]} & \\texttt{{{lay.replace('_', chr(92) + '_')}}} & {d['point']:.3f} & {d['rma']:+.3f} & {d['rra']:.3f} & {d['blank']:.3f}")
    if m == "efficientvit_b2":
        rows.append("\\midrule")
table(10, "\\textbf{Grad-CAM read at every stage of EfficientViT} (1,000 ImageNet-S images, ground-truth class). The paper's "
      "Grad-CAM reads the last stage (\\texttt{stage3}). Blank: share of all-zero maps (scored as misses). HiLRP points at "
      "0.87 (B2) and 0.86 (B1) on the same images.", "tab:s-gclayers", "l l cccc",
      "Backbone & Layer & Pointing & RMA$-$area & RRA & Blank", rows)

# ---------------------------------------------------------------- S11 subgroups (SRG)
SUB = [r for r in J["subgroups"] if r["metric"] == "SRG"]
SETS = ["ImageNet-S", "COCO val", "VOC 2007"]
MODS = ["swin_base_patch4_window7_224", "pvt_v2_b2", "efficientvit_b2", "maxvit_small_tf_224", "vit_base_patch16_224"]
rows = []
for s in SETS:
    for grp in ("central", "off-centre", "single", "multi-object"):
        cells = []
        for m in MODS:
            r = next((x for x in SUB if x["set"] == s and x["subgroup"] == grp and x["backbone"] == m), None)
            if r is None:
                cells.append("--")
                continue
            d, lo, hi = float(r["diff"]), float(r["lo"]), float(r["hi"])
            sig = "" if lo <= 0 <= hi else "$^{*}$"
            cells.append(f"{d:+.3f}{sig}")
        if s == "ImageNet-S" and grp == "multi-object":
            continue
        rows.append(f"{s} & {grp} ({next((x['n'] for x in SUB if x['set'] == s and x['subgroup'] == grp), '')}) & " + " & ".join(cells))
    if s != SETS[-1]:
        rows.append("\\midrule")
table(11, "\\textbf{Off-centre and multi-object subgroups.} HiLRP minus Grad-CAM in SRG on the full sets (number of images in "
      "brackets). Off-centre: centroid of the annotated objects (all classes together on COCO and VOC) at least 0.3 from the "
      "image centre (0 = centre, 1 = corner); multi-object: two or more annotated classes (ImageNet-S has none). Thresholds "
      "fixed before any subgroup result was seen. $^{*}$: paired 95\\% bootstrap interval excludes zero (2,000 resamples).", "tab:s-subgroups", "l l ccccc",
      "Set & Subgroup ($n$) & Swin-B & PVT-v2 & EffViT-B2 & MaxViT-S & ViT-B/16", rows)

# ---------------------------------------------------------------- S12 Q/K share (when available)
QK = J.get("qk_share", {})
if QK:
    rows = []
    for k, d in sorted(QK.items()):
        m = k.split("__")[0]
        rows.append(f"{NAME.get(m, m)} & {d['share_median']:.3f} & {min(d['per_layer']):.3f}--{max(d['per_layer']):.3f}")
    table(12, "\\textbf{Relevance on the query and key path.} Run with AttnLRP's attention rule (which propagates through the "
          "softmax), the share of absolute relevance arriving at the query and key projections, $(|R_q|+|R_k|)/(|R_q|+|R_k|+|R_v|)$: "
          "median over 1,000 images of the mean over layers, and the range of the per-layer medians. CP-LRP sends this share "
          "through the value path instead (with CP-LRP the measured share is exactly 0).",
          "tab:s-qk", "l cc", "Backbone & Q/K share & Range over layers", rows)

# ---------------------------------------------------------------- S13 randomization (when available)
RA = J.get("randomization", {})
if RA:
    rows = [f"{NAME.get(m, m)} & {d['rho_abs'][0]:+.3f} & {d['rho_signed'][0]:+.3f} & {d['top5'][1]:.3f}" for m, d in RA.items()]
    table(13, "\\textbf{Model-parameter randomization} \\citep{adebayo2018sanity}: similarity between HiLRP's map on the trained "
          "model and on a randomly initialised model of the same architecture (1,000 images, the trained model's predicted "
          "class). Spearman correlations of the absolute and signed maps (median over images; maps average-pooled to "
          "$56{\\times}56$) and the overlap of the 5\\% highest-relevance pixels (mean; chance 0.05).",
          "tab:s-random", "l ccc", "Backbone & Spearman, $|$map$|$ & Spearman, signed & Top-5\\% overlap", rows)

# ---------------------------------------------------------------- S14 cost (when available)
if COST and glob.glob(os.path.join(COST, "cost__*.json")):
    c = {}
    for f in glob.glob(os.path.join(COST, "cost__*.json")):
        c.update(json.load(open(f)))
    LAB = dict(MET) | {"hilrp": "HiLRP"}
    rows = [f"{LAB.get(k, k)} & {v[0] * 1000:.0f} & {v[1] * 1000:.0f}--{v[2] * 1000:.0f}" for k, v in sorted(c.items(), key=lambda kv: kv[1][0])]
    table(14, "\\textbf{Cost of one attribution} on Swin-B (seconds per image converted to milliseconds; median and IQR over "
          "1,000 images, attribution only, on one NVIDIA RTX 6000 Ada shared with other jobs).",
          "tab:s-cost", "l cc", "Method & Median (ms) & IQR (ms)", rows)

print("wrote", sorted(os.listdir(OUT)))
