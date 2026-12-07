"""HiLRP attribution for timm MaxViT (multi-axis: block + grid attention) via the
LXT efficient backend. Completes the benchmark: MaxViT alternates convolutional
MBConv stages with block-local and grid-global attention, exercising the full
union of mechanisms (conv stem, windowed attention, and a second permutation
axis, the dilated grid).

The multi-axis structure needs no new rule: block and grid partitioning are both
permutations of the token grid (Lemma 2), so autograd routes relevance through
them exactly. Architecture-specific patches:

  * element-wise activations -> identity rule: nn.SiLU (SE bottleneck) and
    timm's own GELUTanh / GELU / Tanh classes. The tf-ported MaxViTs build
    their activations from the string 'gelu_tanh', which yields timm's
    GELUTanh, NOT nn.GELU, so an nn.GELU patch alone never reaches them.
  * SEModule       -> gating rule: x * gate(x) with the gate treated as a
    constant (detached); relevance flows through x only
  * LayerNorm / timm LayerNorm / LayerNorm2d -> identity rule (all three, via the
    norm-subclass guard; LayerNorm2d normalizes over channels in NCHW)
  * AttentionCl    -> CP-LRP (softmax attention detached)
  * Conv2d/Linear  -> gamma. The eval-mode BatchNorms stay unfolded affine
    maps by default. Folding them into the adjacent convs (fold_bn=True, see
    MaxViTBatchNormFold) is exact in the forward pass, but at gamma=0.25 it makes
    the conv-stage relevance unstable on MaxViT: the merged BN shift enters the
    gamma denominator just before a GELU, where pre-activations cluster at zero
    (measured on 100 ImageNet-S images: median pixel sum -348x the logit,
    pointing 0.98 -> 0.73). Unlike MobileViT/EfficientViT, so the fold is opt-in.

`audit_coverage(model)` lists any activation, norm or gate whose executing
forward is not an LRP rule (and, with fold_bn=True, any BatchNorm left unfolded).
"""
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from lxt.efficient.core import monkey_patch
from lxt.efficient.patches import patch_method, layer_norm_forward
from .lxt_fixes import non_linear_forward  # in-place-safe identity rule (see lxt_fixes)
from lxt.efficient.rules import divide_gradient
from lxt.efficient.zennit_patches import monkey_patch_zennit
from zennit.canonizers import Canonizer
from zennit.composites import LayerMapComposite
from zennit.rules import Gamma

from timm.models import maxxvit as _mx_mod
from timm.models.maxxvit import AttentionCl
from timm.layers.activations import GELU as TimmGELU, GELUTanh, Tanh as TimmTanh
from timm.layers.norm import LayerNorm as TimmLayerNorm, LayerNorm2d
from timm.layers.squeeze_excite import SEModule


def ln2d_identity_forward(self, x):
    """LayerNorm2d with the identity rule: normalize over channels (NCHW) with
    the std detached, affine kept."""
    x = x.permute(0, 2, 3, 1)
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    x = (x - mean) / (var + self.eps).sqrt().detach()
    x = x * self.weight + self.bias
    return x.permute(0, 3, 1, 2)


# 'cp' (default, HiLRP) or 'attnlrp' (AttnLRP's rules, for the ablation)
ATTN_MODE = "cp"


def cp_attention_cl_forward(self, x, shared_rel_pos=None):
    """timm maxxvit.AttentionCl.forward (explicit path) with CP-LRP."""
    B = x.shape[0]
    restore_shape = x.shape[:-1]
    if self.head_first:
        q, k, v = self.qkv(x).view(B, -1, self.num_heads, self.dim_head * 3).transpose(1, 2).chunk(3, dim=3)
    else:
        q, k, v = self.qkv(x).reshape(B, -1, 3, self.num_heads, self.dim_head).transpose(1, 3).unbind(2)
    q = q * self.scale
    attn = q @ k.transpose(-2, -1)
    if ATTN_MODE == "attnlrp":
        attn = divide_gradient(attn, 2)
    if self.rel_pos is not None:
        attn = self.rel_pos(attn, shared_rel_pos=shared_rel_pos)
    elif shared_rel_pos is not None:
        attn = attn + shared_rel_pos
    attn = attn.softmax(dim=-1)
    attn = self.attn_drop(attn)
    x = attn.detach() @ v if ATTN_MODE == "cp" else divide_gradient(attn @ v, 2)   # CP-LRP / AttnLRP
    x = x.transpose(1, 2).reshape(restore_shape + (-1,))
    x = self.proj(x)
    x = self.proj_drop(x)
    return x


def se_gate_forward(self, x):
    """timm SEModule.forward with the gating rule: the channel gate is a
    constant multiplier, so relevance flows through x and none enters the
    squeeze branch. Forward numerics identical to timm."""
    x_se = x.mean((2, 3), keepdim=True)
    if self.add_maxpool:
        x_se = 0.5 * x_se + 0.5 * x.amax((2, 3), keepdim=True)
    x_se = self.fc1(x_se)
    x_se = self.act(self.bn(x_se))
    x_se = self.fc2(x_se)
    return x * self.gate(x_se).detach()


MAXVIT_PATCH_MAP = {
    nn.SiLU: partial(patch_method, non_linear_forward, keep_original=True),
    GELUTanh: partial(patch_method, non_linear_forward, keep_original=True),
    TimmGELU: partial(patch_method, non_linear_forward, keep_original=True),
    TimmTanh: partial(patch_method, non_linear_forward, keep_original=True),
    SEModule: partial(patch_method, se_gate_forward),
    nn.LayerNorm: partial(patch_method, layer_norm_forward),
    TimmLayerNorm: partial(patch_method, layer_norm_forward),
    LayerNorm2d: partial(patch_method, ln2d_identity_forward),
    AttentionCl: partial(patch_method, cp_attention_cl_forward),
}

_PATCHED = False


def ensure_patched(verbose=False):
    global _PATCHED
    if not _PATCHED:
        monkey_patch(_mx_mod, patch_map=MAXVIT_PATCH_MAP, verbose=verbose)
        monkey_patch_zennit(verbose=verbose)
        _PATCHED = True


_BN_KEYS = ("running_mean", "running_var", "weight", "bias", "eps")


def fold_specs(model):
    """(pre_bn, conv, post_bn) name triples covering every BatchNorm in a timm
    MaxViT: Stem conv1 -> norm1; MbConvBlock pre_norm -> conv1_1x1 -> norm1 and
    conv2_kxk -> norm2 (when no SE sits between them)."""
    specs = []
    for name, mod in model.named_modules():
        p = f"{name}." if name else ""
        if isinstance(mod, _mx_mod.Stem):
            specs.append((None, p + "conv1", p + "norm1"))
        elif isinstance(mod, _mx_mod.MbConvBlock):
            pre = p + "pre_norm" if isinstance(mod.down, nn.Identity) else None
            specs.append((pre, p + "conv1_1x1", p + "norm1"))
            if mod.se_early is None:
                specs.append((None, p + "conv2_kxk", p + "norm2"))
    return specs


class MaxViTBatchNormFold(Canonizer):
    """Fold each eval-mode BatchNorm into its adjacent conv, exactly.

    A BatchNorm after a conv is merged into the conv's output channels (the
    standard zennit merge). A BatchNorm *before* a padding-free 1x1 conv is
    merged into the conv's input channels: conv(a * x + c) = (W a) x + (b + W c).
    The folded BatchNorms compute the identity while registered. One instance
    owns every fold and restores the original tensors in reverse order, so two
    folds into the same conv cannot clobber each other on removal.
    """

    def __init__(self, specs):
        super().__init__()
        self.specs = specs
        self.saved = []

    def copy(self):
        return type(self)(self.specs)

    def apply(self, root_module):
        instance = self.copy()
        instance.register(dict(root_module.named_modules()))
        return [instance]

    @staticmethod
    def _affine(bn):
        scale = bn.weight / (bn.running_var + bn.eps) ** .5
        return scale, bn.bias - bn.running_mean * scale

    def _identity(self, bn):
        self.saved.append((bn, {k: getattr(bn, k) for k in _BN_KEYS}))
        for k, f in zip(_BN_KEYS, (torch.zeros_like, torch.ones_like, torch.ones_like, torch.zeros_like)):
            object.__setattr__(bn, k, f(getattr(bn, k)))
        object.__setattr__(bn, "eps", 0.)

    def register(self, lookup):
        self.saved = []
        for pre_name, conv_name, post_name in self.specs:
            conv = lookup[conv_name]
            self.saved.append((conv, {"weight": conv.weight, "bias": conv.bias}))
            w = conv.weight
            b = conv.bias if conv.bias is not None else torch.zeros(w.shape[0], device=w.device, dtype=w.dtype)
            if pre_name is not None:
                pre = lookup[pre_name]
                assert w.shape[2:] == (1, 1) and conv.groups == 1 and tuple(conv.padding) == (0, 0), \
                    f"input-side fold needs a padding-free 1x1 conv: {conv_name}"
                a, c = self._affine(pre)
                b = b + w[:, :, 0, 0] @ c
                w = w * a[None, :, None, None]
                self._identity(pre)
            if post_name is not None:
                post = lookup[post_name]
                s_, t_ = self._affine(post)
                w = w * s_[:, None, None, None]
                b = b * s_ + t_
                self._identity(post)
            object.__setattr__(conv, "weight", w)
            object.__setattr__(conv, "bias", b)

    def remove(self):
        for mod, state in reversed(self.saved):
            for k, v in state.items():
                object.__setattr__(mod, k, v)
        self.saved = []


def audit_coverage(model, fold_bn=False):
    """Modules whose executing forward is not an LRP rule (and unfolded BNs
    when fold_bn is set).

    Returns a list of (module name, class, reason); empty means full coverage.
    """
    lrp = {"non_linear_forward", "layer_norm_forward", "ln2d_identity_forward",
           "se_gate_forward", "cp_attention_cl_forward"}
    folded = {n for spec in fold_specs(model) for n in (spec[0], spec[2]) if n}
    gaps = []
    for name, m in model.named_modules():
        cls = type(m)
        fwd = cls.forward.__name__
        if isinstance(m, nn.BatchNorm2d):
            if fold_bn and name not in folded:
                gaps.append((name, cls.__name__, "BatchNorm not folded"))
            continue
        if isinstance(m, (nn.LayerNorm, nn.GroupNorm, LayerNorm2d, SEModule, AttentionCl,
                          nn.GELU, nn.SiLU, GELUTanh, TimmGELU, TimmTanh)) and fwd not in lrp:
            gaps.append((name, cls.__name__, f"forward={fwd}"))
    return gaps


def make_composite(model, gamma=0.25, conv_gamma=None, fold_bn=False):
    conv_gamma = gamma if conv_gamma is None else conv_gamma
    return LayerMapComposite(
        [(nn.Conv2d, Gamma(conv_gamma)), (nn.Linear, Gamma(gamma))],
        canonizers=[MaxViTBatchNormFold(fold_specs(model))] if fold_bn else [],
    )


def attribute_maxvit(model, x, target=None, gamma=0.25, conv_gamma=None, fold_bn=False, attn_mode="cp"):
    global ATTN_MODE
    ensure_patched()
    if attn_mode not in ("cp", "attnlrp"):
        raise ValueError(f"attn_mode must be 'cp' or 'attnlrp', got {attn_mode!r}")
    ATTN_MODE = attn_mode
    model.eval()
    captures, hooks = [], []

    def grab(name):
        def hook(m, a, o):
            t = o[0] if isinstance(o, tuple) else o
            t.retain_grad(); captures.append((name, t))
        return hook

    hooks.append(model.stem.register_forward_hook(grab("stem")))
    for i, stage in enumerate(model.stages):
        hooks.append(stage.register_forward_hook(grab(f"stage{i}")))

    x = x.clone().detach().requires_grad_(True)
    composite = make_composite(model, gamma, conv_gamma, fold_bn)
    try:
        with composite.context(model) as mod:
            logits = mod(x)
            if target is None:
                target = int(logits[0].argmax())
            mod.zero_grad(set_to_none=True)
            logits[0, target].backward()
    finally:
        for h in hooks:
            h.remove()

    logit = logits[0, target].item()
    denom = logit if abs(logit) > 1e-12 else 1.0
    stage_sums = [(n, (t * t.grad)[0].sum().item() / denom) for n, t in captures if t.grad is not None]
    pixel_map = (x * x.grad)[0].sum(0).detach().cpu()
    return dict(target=target, logit=logit, pixel_map=pixel_map, stage_sums=stage_sums)
