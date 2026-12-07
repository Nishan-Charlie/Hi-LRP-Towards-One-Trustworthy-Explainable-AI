"""Layer-wise conservation trace (R1.3): sum(R) / logit at every captured stage.

One backbone and one configuration per process (the patches are class-level):

    python scripts/hilrp/conservation_trace.py ARCH {hilrp,naive} [N]

  hilrp  the final per-family setting chosen on the dev split: gamma 0.1 on the
         Linear layers and on the Conv2d layers, except conv gamma 0.02 for
         EfficientViT (CONV_GAMMA); CP-LRP attention, except AttnLRP attention
         for EfficientViT, MobileViT-v1 and MaxViT (FINAL_ATTN)
  naive  naive AttnLRP inside the same port, the ablation's A0: AttnLRP attention,
         guard on the torch classes only, LRP-0 on the resolution-reduction layers,
         same gamma, so only HiLRP's three components differ

Images: the first N of a seeded random sample of 1,000 ImageNet-S validation images
(no HiLRP setting of the revision was chosen on validation images), explaining the
ground-truth class. Writes results/constrace/ARCH__CONFIG.json
with every image's stage ratios and its pixel-level ratio. Plot with
scripts/hilrp/plot_conservation_trace.py.
"""
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np
import timm
import torch

from hilrp import variants

FINAL_ATTN = {"efficientvit_b2": "attnlrp", "mobilevit_s": "attnlrp", "maxvit_small_tf_224": "attnlrp"}
CONV_GAMMA = {"efficientvit_b2": 0.02}      # other ports: the Linear gamma
GAMMA = 0.1
CACHE = os.environ.get("TRACE_CACHE", os.path.join(ROOT, "data", "ImageNetS", "sample1000.pt"))


def main():
    arch, config = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    cg = CONV_GAMMA.get(arch)
    if config == "hilrp":
        attribute = variants.configure(arch, attn=FINAL_ATTN.get(arch, "cp"), gamma=GAMMA, conv_gamma=cg)
    elif config == "naive":
        attribute = variants.configure(arch, attn="attnlrp", guard="naive", rr="lrp0", gamma=GAMMA, conv_gamma=cg)
    else:
        raise SystemExit(f"unknown config {config}")

    try:
        data = torch.load(CACHE, map_location="cpu", weights_only=True)
    except Exception:
        data = torch.load(CACHE, map_location="cpu", weights_only=False)  # trusted cache built by this repo
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = timm.create_model(arch, pretrained=True).eval().to(dev)
    cfg = model.pretrained_cfg
    im_mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    mean, std = torch.tensor(cfg["mean"]).view(3, 1, 1), torch.tensor(cfg["std"]).view(3, 1, 1)

    names, stages, pixel, logits = None, [], [], []
    for i in range(min(n, len(data))):
        img = data[i]["image"]
        raw = img.float() / 255 if img.dtype == torch.uint8 else img * im_std + im_mean   # else ImageNet-normalized
        img = (raw - mean) / std
        x = img.unsqueeze(0).to(dev)
        target = int(data[i]["label"])
        res = attribute(model, x, target=target)
        ss = res["stage_sums"]
        if names is None:
            names = [s[0] for s in ss]
        elif [s[0] for s in ss] != names:                 # a port drops captures whose grad is None
            raise RuntimeError(f"image {i}: stages {[s[0] for s in ss]} differ from {names}")
        logit = res.get("logit")
        ok = logit is not None and abs(float(logit)) > 1e-12
        # the ports return stage_sums / logit, but the raw sum when |logit| <= 1e-12; drop those images
        stages.append([float(s[1]) if ok else float("nan") for s in ss])
        logits.append(float(logit) if logit is not None else float("nan"))
        pixel.append(float(res["pixel_map"].sum()) / float(logit) if ok else float("nan"))

    out_dir = os.path.join(ROOT, "results", "constrace")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{arch}__{config}.json")
    conv_gamma = GAMMA if cg is None else cg
    json.dump(dict(arch=arch, config=config, gamma=GAMMA, conv_gamma=conv_gamma, attn=attribute.config["attn"],
                   n=len(stages),
                   stage_names=names, stage_ratios=stages, pixel_ratio=pixel, logit=logits), open(out, "w"))
    st = np.array(stages)
    print(f"{arch} {config} n={len(stages)} stages={names}")
    print("  median per stage:", " ".join(f"{v:+.3f}" for v in np.nanmedian(st, 0)),
          f"| pixel {np.nanmedian(pixel):+.3f}")
    print("TRACE_DONE", out)


if __name__ == "__main__":
    main()
