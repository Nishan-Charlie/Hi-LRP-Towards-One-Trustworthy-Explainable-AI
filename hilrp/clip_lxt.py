"""HiLRP attribution for a multi-modal model: CLIP image-text similarity.

This is the cross-modal / multi-attention leg of the generalization claim, and
the direct Chefer ICCV'21 differentiator (attribution across modalities). CLIP's
image tower is a standard ViT built from nn.MultiheadAttention, LayerNorm, and
GELU, so HiLRP applies with the same four primitives. The scalar is not a class
logit but the image-text alignment

    s = cos( f_img(x), f_text(caption) )

with the text embedding frozen. HiLRP then answers "what image evidence supports
this text description", a label-free, text-conditioned explanation that no
classifier-head method can produce. The cosine normalization on the image side
is scale-invariant, so we detach its denominator (as in the SSL-scalar branch).

Uses open_clip. Patches are class-level (nn.MultiheadAttention CP, LayerNorm and
GELU identity), so run in a dedicated process.

open_clip >= 3 builds its ViTs from its own classes instead of the torch ones: an
`open_clip.transformer.Attention` (not nn.MultiheadAttention), a `LayerNorm`
subclass that overrides `forward`, and `QuickGELU` for OpenAI-format weights. A
patch on the torch classes alone therefore leaves every attention, norm and
activation of those models on its plain gradient (found in the 2026-11 revision
audit). `ensure_patched` now patches the open_clip classes too, and
`tests_backend/test_clip_port.py` audits the coverage on a real model.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from lxt.efficient.patches import (
    patch_method, layer_norm_forward,
    cp_multi_head_attention_forward,
)
from .lxt_fixes import non_linear_forward  # in-place-safe identity rule (see lxt_fixes)
from lxt.efficient.zennit_patches import monkey_patch_zennit
from zennit.composites import LayerMapComposite
from zennit.rules import Gamma

_PATCHED = False


def ensure_patched(verbose=False):
    """Patch the torch building blocks CLIP's image tower is made of.
    MultiheadAttention -> CP (stop grad through softmax), LayerNorm/GELU ->
    identity. LayerScale is a per-channel affine and conserves under autograd."""
    global _PATCHED
    if not _PATCHED:
        patch_method(non_linear_forward, nn.GELU, keep_original=True)
        patch_method(layer_norm_forward, nn.LayerNorm)
        patch_method(cp_multi_head_attention_forward, nn.MultiheadAttention, keep_original=True)
        _patch_open_clip_classes()
        monkey_patch_zennit(verbose=verbose)
        _PATCHED = True


def cp_open_clip_attention_forward(self, x, k_x=None, v_x=None, attn_mask=None):
    """CP-LRP on open_clip's own `Attention`: the softmax is detached, so relevance
    reaches the tokens only through the value path (Ali et al. 2022). Forward numerics
    equal the original. Supports the configuration of standard CLIP ViTs; the
    variants with no rule here (cross-attention, scaled-cosine logits, QK-norm, head
    scaling) raise instead of running unexplained."""
    # ResidualAttentionBlock passes the query tensor itself as k_x / v_x for self-attention
    if (k_x is not None and k_x is not x) or (v_x is not None and v_x is not x) or (self.logit_scale is not None
            or self.head_scale is not None or not isinstance(self.ln_q, nn.Identity)):
        raise NotImplementedError("HiLRP CLIP port: unsupported open_clip Attention variant")
    N, L, C = x.shape
    if self.in_proj_weight is not None:
        q, k, v = F.linear(x, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1)
    else:
        bq, bk, bv = self.in_proj_bias.chunk(3) if self.in_proj_bias is not None else (None, None, None)
        q, k, v = (F.linear(x, self.q_proj_weight, bq), F.linear(x, self.k_proj_weight, bk),
                   F.linear(x, self.v_proj_weight, bv))
    q, k, v = (t.reshape(N, -1, self.num_heads, self.head_dim).transpose(1, 2) for t in (q, k, v))
    attn = (q * self.scale) @ k.transpose(-1, -2)
    if attn_mask is not None:
        if attn_mask.ndim == 3:
            attn_mask = attn_mask.reshape(N, self.num_heads, L, L)
        if attn_mask.dtype == torch.bool:
            attn = attn.masked_fill(~attn_mask, float("-inf"))
        else:
            attn = attn + attn_mask.to(dtype=attn.dtype)
    attn = self.attn_drop(attn.softmax(dim=-1)).detach()      # CP: no relevance through the softmax
    x = (attn @ v).transpose(1, 2).reshape(N, -1, C)
    return self.out_drop(self.out_proj(self.ln_inner(x)))


def _patch_open_clip_classes():
    """Identity rule on open_clip's LayerNorm subclasses and QuickGELU, CP-LRP on its
    Attention. A no-op on open_clip versions that use the torch classes directly."""
    try:
        from open_clip import transformer as T
    except ImportError:
        return
    for name in ("LayerNorm", "LayerNormFp32"):
        cls = getattr(T, name, None)
        if cls is not None and "forward" in cls.__dict__:
            patch_method(layer_norm_forward, cls)
    if hasattr(T, "QuickGELU"):
        patch_method(non_linear_forward, T.QuickGELU, keep_original=True)
    if hasattr(T, "Attention") and T.Attention is not nn.MultiheadAttention:
        patch_method(cp_open_clip_attention_forward, T.Attention)


def make_composite(gamma=0.25):
    return LayerMapComposite([(nn.Conv2d, Gamma(gamma)), (nn.Linear, Gamma(gamma))])


def attribute_clip_image_text(model, image, text_embed, gamma=0.25):
    """Attribute the CLIP image-text similarity to input pixels.

    Args:
        model: an open_clip model (already on the right device).
        image: [1, 3, H, W], CLIP-normalized.
        text_embed: precomputed, L2-normalized, detached text embedding [D].
        gamma: zennit Gamma for Linear/Conv.

    Returns dict: similarity, pixel_map [H, W].
    """
    ensure_patched()
    model.eval()
    x = image.clone().detach().requires_grad_(True)
    composite = make_composite(gamma)
    with composite.context(model.visual) as vis:
        img = vis(x)                                   # projected image embedding [1, D]
        img = img / img.norm(dim=-1, keepdim=True).detach()   # scale-invariant -> detach denom
        s = (img[0] * text_embed).sum()
        model.zero_grad(set_to_none=True)
        s.backward()
    pixel_map = (x * x.grad)[0].sum(0).detach().cpu()
    return dict(similarity=s.item(), pixel_map=pixel_map)
