"""Coverage and forward-equivalence audit of the CLIP port on a real open_clip ViT.

open_clip >= 3 builds CLIP's ViTs from its own Attention, LayerNorm subclass and
QuickGELU, so a patch on the torch classes alone left every rule of those models
unapplied (found in the 2026-11 revision audit). Each check runs in a fresh
interpreter, because the patches are class-level and process-wide.
"""
import json
import os
import subprocess
import sys

import pytest

open_clip = pytest.importorskip("open_clip")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

_AUDIT = """
import json, sys, torch, open_clip
sys.path.insert(0, {root!r})
torch.manual_seed(0)
model = open_clip.create_model({arch!r}, pretrained=None).eval()
x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    ref = model.visual(x)
from hilrp import clip_lxt
clip_lxt.ensure_patched()
clip_lxt.ATTN_MODE = {mode!r}
with torch.no_grad():
    out = model.visual(x)
lrp = {{"non_linear_forward", "layer_norm_forward"}}
attn_rules = {{"lrp_multi_head_attention_forward", "cp_open_clip_attention_forward"}}
gaps = []
for name, m in model.visual.named_modules():
    cls = type(m)
    if cls.__name__ in ("GELU", "QuickGELU", "LayerNorm", "LayerNormFp32") and cls.forward.__name__ not in lrp:
        gaps.append(name + ": " + cls.__module__ + "." + cls.__name__)
    if cls.__name__ in ("Attention", "MultiheadAttention") and cls.forward.__name__ not in attn_rules:
        gaps.append(name + ": " + cls.__module__ + "." + cls.__name__ + ".forward=" + cls.forward.__name__)
text = torch.nn.functional.normalize(torch.randn(model.visual.output_dim), dim=0)
r = clip_lxt.attribute_clip_image_text(model, x, text)
pm = r["pixel_map"]
other = "cp" if {mode!r} == "attnlrp" else "attnlrp"
clip_lxt.ATTN_MODE = other
pm_other = clip_lxt.attribute_clip_image_text(model, x, text)["pixel_map"]
print(json.dumps(dict(gaps=gaps, max_change=float((out - ref).abs().max()),
                      finite=bool(torch.isfinite(pm).all()), nonzero=bool(pm.abs().sum() > 0),
                      mode_effect=float((pm - pm_other).abs().max() / pm.abs().max()))))
"""

# nn.MultiheadAttention honours ATTN_MODE whatever open_clip builds CLIP from
_MHA = """
import json, sys, torch
sys.path.insert(0, {root!r})
from hilrp import clip_lxt
torch.manual_seed(0)
res = {{}}
for batch_first in (True, False):
    mha = torch.nn.MultiheadAttention(64, 4, batch_first=batch_first).eval()
    x = torch.randn(2, 10, 64) if batch_first else torch.randn(10, 2, 64)
    mask = torch.randn(10, 10)
    with torch.no_grad():
        ref = mha(x, x, x, need_weights=False, attn_mask=mask)[0]
    clip_lxt.ensure_patched()
    grads = {{}}
    for mode in ("cp", "attnlrp"):
        clip_lxt.ATTN_MODE = mode
        xi = x.clone().requires_grad_(True)
        out = mha(xi, xi, xi, need_weights=False, attn_mask=mask)[0]
        res[f"change_{{batch_first}}_{{mode}}"] = float((out - ref).abs().max())
        out.sum().backward()
        grads[mode] = xi.grad
    res[f"mode_effect_{{batch_first}}"] = float((grads["cp"] - grads["attnlrp"]).abs().max())
clip_lxt.ATTN_MODE = "AttnLRP"
try:
    mha(x, x, x, need_weights=False)
    res["typo_raises"] = False
except ValueError:
    res["typo_raises"] = True
print(json.dumps(res))
"""


@pytest.mark.parametrize("arch,mode", [("ViT-B-32-quickgelu", "cp"), ("ViT-B-16", "cp"),
                                       ("ViT-B-32-quickgelu", "attnlrp")])
def test_clip_port_covers_open_clip_vit(arch, mode):
    out = subprocess.run([sys.executable, "-c", _AUDIT.format(root=ROOT, arch=arch, mode=mode)],
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    res = json.loads(out.stdout.strip().splitlines()[-1])
    assert not res["gaps"], f"modules without an LRP rule: {res['gaps'][:5]}"
    assert res["max_change"] < 1e-4, f"patches changed the forward pass by {res['max_change']}"
    assert res["finite"] and res["nonzero"]
    assert res["mode_effect"] > 1e-3, "cp and attnlrp gave the same map: the mode has no effect"


def test_multihead_attention_honours_attn_mode():
    out = subprocess.run([sys.executable, "-c", _MHA.format(root=ROOT)],
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    res = json.loads(out.stdout.strip().splitlines()[-1])
    for k, v in res.items():
        if k.startswith("change_"):
            assert v < 1e-5, f"{k}: forward changed by {v}"
        if k.startswith("mode_effect_"):
            assert v > 1e-4, f"{k}: cp and attnlrp gave the same gradient"
    assert res["typo_raises"], "an unknown ATTN_MODE ran instead of raising"
