"""HiLRP for SegFormer semantic segmentation (Hugging Face transformers).

SegFormer's Mix-Transformer encoder is a hierarchical ViT with the same
spatial-reduction attention as PVT (a strided conv on the key/value grid), and
its all-MLP decoder is linear maps, bilinear upsampling, one conv + BatchNorm +
ReLU fusion and a 1x1 classifier. Every operation is therefore one of the four
HiLRP primitives, and the port is the PVT recipe on the transformers classes:

  * SegformerEfficientSelfAttention -> CP-LRP (softmax matrix detached)
  * nn.LayerNorm                    -> identity rule
  * transformers GELUActivation     -> identity rule (transformers' own class,
                                       NOT nn.GELU: an nn.GELU patch misses it)
  * linear_fuse + batch_norm        -> merged by the BatchNorm canonizer
  * Linear / Conv2d                 -> gamma (incl. the strided patch embeddings
                                       and the spatial-reduction convs)

What is explained is the evidence for one class over a region: the sum of that
class's centred logits over the pixels the model assigns to it (or over a given
region), S_c = sum_{p in region} (z_c(p) - mean_k z_k(p)), the Seg-Grad-CAM
scalar with the class-shared offset removed (see class_region_score). Relevance is seeded at S_c, so the pixel map
sums to S_c up to bias and gamma absorption.
"""
import torch
import torch.nn as nn

from lxt.efficient.patches import patch_method, layer_norm_forward
from .lxt_fixes import non_linear_forward  # in-place-safe identity rule (see lxt_fixes)
from lxt.efficient.zennit_patches import monkey_patch_zennit
from zennit.canonizers import NamedMergeBatchNorm
from zennit.composites import LayerMapComposite
from zennit.rules import Gamma

from transformers.activations import GELUActivation
from transformers.models.segformer import modeling_segformer as _seg


def cp_segformer_attention_forward(self, hidden_states, height, width, output_attentions=False):
    """SegformerEfficientSelfAttention.forward with CP-LRP; forward numerics unchanged."""
    batch_size, seq_length, _ = hidden_states.shape
    query = self.query(hidden_states).view(batch_size, -1, self.num_attention_heads,
                                           self.attention_head_size).transpose(1, 2)
    if self.sr_ratio > 1:
        _, _, num_channels = hidden_states.shape
        hidden_states = hidden_states.permute(0, 2, 1).reshape(batch_size, num_channels, height, width)
        hidden_states = self.sr(hidden_states)
        hidden_states = hidden_states.reshape(batch_size, num_channels, -1).permute(0, 2, 1)
        hidden_states = self.layer_norm(hidden_states)
    key = self.key(hidden_states).view(batch_size, -1, self.num_attention_heads,
                                       self.attention_head_size).transpose(1, 2)
    value = self.value(hidden_states).view(batch_size, -1, self.num_attention_heads,
                                           self.attention_head_size).transpose(1, 2)
    scores = torch.matmul(query, key.transpose(-1, -2)) / (self.attention_head_size ** 0.5)
    probs = self.dropout(scores.softmax(dim=-1))
    context = torch.matmul(probs.detach(), value)                 # CP-LRP
    context = context.permute(0, 2, 1, 3).contiguous()
    context = context.view(context.size()[:-2] + (self.all_head_size,))
    return (context, probs) if output_attentions else (context,)


_PATCHED = False


def ensure_patched():
    global _PATCHED
    if not _PATCHED:
        patch_method(layer_norm_forward, nn.LayerNorm)
        patch_method(non_linear_forward, GELUActivation, keep_original=True)
        patch_method(cp_segformer_attention_forward, _seg.SegformerEfficientSelfAttention)
        monkey_patch_zennit()
        _PATCHED = True


def make_composite(gamma=0.25):
    return LayerMapComposite(
        [(nn.Conv2d, Gamma(gamma)), (nn.Linear, Gamma(gamma))],
        canonizers=[NamedMergeBatchNorm([(["decode_head.linear_fuse"], "decode_head.batch_norm")])],
    )


def class_region_score(logits, cls, region=None, centred=True):
    """S_c: class-c logits summed over `region` (default: pixels predicted as c),
    at the logit resolution. Returns (S_c, boolean region).

    centred (default): explain z_c - mean_k z_k at each pixel, not the raw z_c.
    The per-pixel softmax depends only on logit differences, so the centred
    logit carries everything the prediction uses, and it is positive wherever c
    is the argmax. The raw logit is not: on ADE20K every SegFormer logit is
    negative (the predicted class's region sum was negative in 534 of 535
    regions checked), and the generalized gamma rule amplifies the contributions
    that share the output's sign, so a negative target fills the map with
    negative relevance (86% of the mass on the object) and deletion runs
    backwards (SRG -0.43 on the full validation set).
    """
    if region is None:
        region = logits.argmax(1)[0] == cls
    elif region.shape != logits.shape[-2:]:
        region = nn.functional.interpolate(region[None, None].float(), size=logits.shape[-2:],
                                           mode="nearest")[0, 0] > 0.5
    z = logits[0, cls] - logits[0].mean(0) if centred else logits[0, cls]
    return (z * region).sum(), region


def attribute_segformer(model, x, cls, region=None, gamma=0.25, centred=True):
    """Explain class `cls` of a SegformerForSemanticSegmentation over a region.

    Args:
        x: [1, 3, H, W] normalized as the model expects.
        region: optional bool [h, w] or [H, W]; default, the predicted region.
    Returns dict: target, logit (= S_c), pixel_map [H, W], region, logits.
    """
    ensure_patched()
    model.eval()
    x = x.clone().detach().requires_grad_(True)
    with make_composite(gamma).context(model) as mod:
        logits = mod(pixel_values=x).logits
        score, region = class_region_score(logits, cls, region, centred=centred)
        mod.zero_grad(set_to_none=True)
        score.backward()
    pixel_map = (x * x.grad)[0].sum(0).detach().cpu()
    return dict(target=cls, logit=score.item(), pixel_map=pixel_map,
                region=region.detach().cpu(), logits=logits.detach())
