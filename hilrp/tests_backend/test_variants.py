"""Checks for hilrp/variants.py, one configuration per fresh interpreter.

A variant must leave the forward pass unchanged, produce a finite map, and do
what its switch claims. The guard check reproduces the failure the guard
exists for: on PVT-v2, whose norms are timm LayerNorm subclasses, the naive
guard leaves them on the plain gradient and the deep relevance sums collapse
to ~0 (LayerNorm's invariance makes x . grad vanish), while HiLRP's full guard
keeps them non-degenerate.
"""
import json
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("timm")
pytest.importorskip("zennit")

SNIPPET = textwrap.dedent("""
    import json, sys, torch, timm
    import hilrp
    from hilrp import variants
    arch, cfg = sys.argv[1], json.loads(sys.argv[2])
    torch.manual_seed(0)
    model = timm.create_model(arch, pretrained=False).eval()
    x = torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        ref = model(x)
    attribute = variants.configure(arch, **cfg)
    r = attribute(model, x, target=int(ref[0].argmax()))
    want = ref[0].max().item() - (ref[0].mean().item() if cfg.get("target") == "centred" else 0.0)
    print(json.dumps({
        "logit_err": abs(r["logit"] - want) / max(ref.abs().max().item(), 1.0),
        "finite": bool(torch.isfinite(r["pixel_map"]).all()),
        "nonblank": float(r["pixel_map"].abs().sum()) > 0,
        "sums": [v for _, v in r["stage_sums"]],
    }))
""")


def run(arch, **cfg):
    out = subprocess.run([sys.executable, "-c", SNIPPET, arch, json.dumps(cfg)],
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("arch,cfg", [
    ("swin_tiny_patch4_window7_224", {"attn": "attnlrp"}),
    ("pvt_v2_b0", {"attn": "attnlrp", "rr": "lrp0"}),
    ("maxvit_tiny_tf_224", {"attn": "attnlrp", "guard": "naive"}),
    ("efficientvit_b0", {"attn": "attnlrp", "pixel": "zbox"}),
    ("vit_tiny_patch16_224", {"rr": "lrp0", "pixel": "zbox", "gamma": 0.5}),
    ("swin_tiny_patch4_window7_224", {"target": "centred"}),
    ("efficientvit_b0", {"target": "centred"}),
    ("maxvit_tiny_tf_224", {"target": "centred"}),
    ("mobilevit_xxs", {"target": "centred", "attn": "attnlrp"}),
])
def test_variant_keeps_forward_and_gives_a_map(arch, cfg):
    r = run(arch, **cfg)
    assert r["logit_err"] < 1e-5
    assert r["finite"] and r["nonblank"]


def test_naive_guard_reproduces_the_pvt_conservation_cliff():
    full = run("pvt_v2_b0", guard="full")
    naive = run("pvt_v2_b0", guard="naive")
    # captures: patch embed, stage0..stage3; the earliest three sit below every
    # unpatched subclass norm, so their sums collapse without the guard
    assert all(abs(v - 1) < 1e-3 for v in full["sums"]), full["sums"]
    assert all(abs(v) < 0.01 for v in naive["sums"][:3]), naive["sums"]
