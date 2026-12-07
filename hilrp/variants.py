"""Rule variants of HiLRP, for the component ablation and the development-set study.

Each switch replaces one HiLRP component by the treatment an unsupported
operation gets without it, so the ablation can separate what each rule adds:

  attn   'cp'       HiLRP: CP-LRP in every family's attention (softmax / kernel
                    weights treated as constants, relevance through the values)
         'attnlrp'  AttnLRP's rules in the same ports (softmax Taylor rule,
                    uniform split on the bilinear products)
  guard  'full'     HiLRP: identity rule on every normalization and element-wise
                    activation class the model executes, including timm's own
                    subclasses (LayerNorm, LayerNorm2d, GroupNorm1, GELUTanh, ...),
                    and the gating rule on squeeze-excitation
         'naive'    only the torch classes (nn.LayerNorm, nn.GELU, nn.SiLU,
                    nn.Hardswish): what a generic recipe reaches; timm's
                    subclasses then run with their plain gradient
  rr     'gamma'    HiLRP: the gamma rule on the resolution-reduction layers
                    (every strided conv: patch embeddings, PVT spatial
                    reduction, strided downsampling; Swin's patch-merging
                    reduction), the same rule as the other linear layers
         'lrp0'     LRP-0 (epsilon 1e-6) on those layers instead
  pixel  'gamma'    the gamma rule on the pixel layer (HiLRP's published setting)
         'zbox'     the bounded z^B rule there (Montavon et al., 2019)
  gamma  the gamma of the Linear rule, and of the Conv2d rule unless the port
         sets its own conv gamma (default 0.25)
  conv_gamma  the gamma of the Conv2d rule; None keeps the port's default, which
         is `gamma` everywhere except EfficientViT (0.05, its documented
         split-gamma setting, see efficientvit_lxt.make_composite)
  target 'logit'    explain the raw logit z_c (HiLRP's published setting)
         'centred'  explain z_c - mean_k z_k, the softmax-invariant part of the
                    logit (the contrastive target of CLRP / SGLRP up to a factor
                    (K-1)/K). The generalized gamma rule amplifies contributions
                    that share the output's sign, so a negative raw logit (6.5%
                    of EfficientViT-B2's dev targets; every SegFormer-ADE20K
                    logit) fills the map with negative relevance. The centred
                    logit is positive whenever the class is the argmax.

The patches are class-level, so a process holds ONE configuration: call
`configure` once, before the first attribution, and use what it returns.

    from hilrp import variants
    attribute = variants.configure("pvt_v2_b2", attn="cp", guard="naive")
    res = attribute(model, x, target=t)
"""
import re
import sys

import torch
import torch.nn as nn

from .api import attributor_for

RR_LINEAR = re.compile(r"downsample\.reduction$")         # Swin patch merging
TORCH_CLASSES = (nn.LayerNorm, nn.GELU, nn.SiLU, nn.Hardswish, nn.ReLU)
_CONFIGURED = None


def is_resolution_reduction(name, module):
    if isinstance(module, nn.Conv2d):
        return any(s > 1 for s in module.stride)
    return isinstance(module, nn.Linear) and bool(RR_LINEAR.search(name))


def configure(arch, attn="cp", guard="full", rr="gamma", pixel="gamma", gamma=0.25, target="logit",
              conv_gamma=None):
    """Return an attribute(model, x, target) function for this configuration."""
    global _CONFIGURED
    cfg = dict(arch=arch, attn=attn, guard=guard, rr=rr, pixel=pixel, gamma=gamma, target=target,
               conv_gamma=conv_gamma)
    if _CONFIGURED is not None and _CONFIGURED != cfg:
        raise RuntimeError(f"one configuration per process: already {_CONFIGURED}")
    _CONFIGURED = cfg
    assert attn in ("cp", "attnlrp") and guard in ("full", "naive")
    assert rr in ("gamma", "lrp0") and pixel in ("gamma", "zbox") and target in ("logit", "centred")

    base = attributor_for(arch)
    port = sys.modules[base.__module__]
    if getattr(port, "_PATCHED", False):
        raise RuntimeError("configure() must run before the port's first attribution")

    if guard == "naive":
        pmap = next(v for k, v in vars(port).items() if k.endswith("_PATCH_MAP"))
        for cls in list(pmap):
            is_attention = "attention" in cls.__name__.lower() or cls.__name__ in ("LiteMLA", "AttentionCl")
            if not is_attention and cls not in TORCH_CLASSES:
                del pmap[cls]

    state = {}
    if rr != "gamma" or pixel != "gamma":
        from zennit.core import Composite
        from zennit.rules import Epsilon, ZBox
        original = port.make_composite

        def make_composite(*args, **kwargs):
            c = original(*args, **kwargs)
            model = state["model"]
            first = next(n for n, m in model.named_modules() if isinstance(m, nn.Conv2d))
            if pixel == "zbox":
                cfg_ = model.pretrained_cfg
                mean = torch.tensor(cfg_["mean"]).view(1, 3, 1, 1).to(state["x"])
                std = torch.tensor(cfg_["std"]).view(1, 3, 1, 1).to(state["x"])
                shape = state["x"].shape
                low = ((0 - mean) / std).expand(shape).contiguous()
                high = ((1 - mean) / std).expand(shape).contiguous()
                zbox = ZBox(low, high)
            eps = Epsilon(1e-6)

            def module_map(ctx, name, module):
                if pixel == "zbox" and name == first:
                    return zbox
                if rr == "lrp0" and is_resolution_reduction(name, module):
                    return eps
                for typ, rule in c.layer_map:
                    if isinstance(module, typ):
                        return rule
                return None
            return Composite(module_map=module_map, canonizers=c.canonizers)
        port.make_composite = make_composite

    takes_attn = "attn_mode" in base.__code__.co_varnames
    if attn != "cp" and not takes_attn:
        raise ValueError(f"{arch}: the port has no attn_mode switch")
    if conv_gamma is not None and "conv_gamma" not in base.__code__.co_varnames:
        raise ValueError(f"{arch}: the port has no conv_gamma switch")

    def centre(module, args, out):                 # linear and parameter-free: forward-exact up to the shift
        return out - out.mean(-1, keepdim=True)

    def attribute(model, x, target=None):
        state["model"], state["x"] = model, x
        kw = dict(gamma=gamma)
        if conv_gamma is not None:
            kw["conv_gamma"] = conv_gamma
        if takes_attn:
            kw["attn_mode"] = attn
        handle = model.register_forward_hook(centre) if cfg["target"] == "centred" else None
        try:
            return base(model, x, target=target, **kw)
        finally:
            if handle is not None:
                handle.remove()

    attribute.config = cfg
    return attribute
