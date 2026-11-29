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
with torch.no_grad():
    out = model.visual(x)
lrp = {{"non_linear_forward", "layer_norm_forward"}}
attn_rules = {{"cp_multi_head_attention_forward", "cp_open_clip_attention_forward"}}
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
print(json.dumps(dict(gaps=gaps, max_change=float((out - ref).abs().max()),
                      finite=bool(torch.isfinite(pm).all()), nonzero=bool(pm.abs().sum() > 0))))
"""


@pytest.mark.parametrize("arch", ["ViT-B-32-quickgelu", "ViT-B-16"])
def test_clip_port_covers_open_clip_vit(arch):
    out = subprocess.run([sys.executable, "-c", _AUDIT.format(root=ROOT, arch=arch)],
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    res = json.loads(out.stdout.strip().splitlines()[-1])
    assert not res["gaps"], f"modules without an LRP rule: {res['gaps'][:5]}"
    assert res["max_change"] < 1e-4, f"patches changed the forward pass by {res['max_change']}"
    assert res["finite"] and res["nonzero"]
