"""Production-backend checks for the HiLRP ports (LXT efficient backend + zennit).

WHAT THESE TESTS DO AND DO NOT ASSERT
-------------------------------------
``tests/`` covers the float64 REFERENCE rules and a toy model, with no backend.
This suite covers what actually produces the published maps: the ``*_lxt.py``
ports, on real timm architectures, through LXT and zennit. For every port it
asserts

  * forward equivalence   the class-level patches and the composite leave every
                          logit unchanged ("forward numerics identical");
  * a usable map          [H, W], finite, not identically zero;
  * a complete trace      one finite sum(R)/logit per capture;
  * coexistence           a port's map is unchanged after the other ports patch,
                          which is what lets one `hilrp` run sweep several
                          backbones.

and, ONLY where the rules guarantee it, conservation:

  * Swin and PVT-v2 with bias-free weights conserve at every capture, pixels
    included, to float32 precision. With no bias to absorb relevance any
    deviation from 1 is a wiring error; an unpatched norm subclass, for one,
    drives the sum to 0.

They do NOT assert conservation on the convolution-hybrid ports (EfficientViT,
MobileViT-v2, MaxViT) or on flat ViTs. There the relevance sum drifts even with
bias-free weights, so it is a MEASURED quantity, reported per backbone in the
README, and not a guarantee. Nor do they assert faithfulness; a passing run says
nothing about whether a map is right (see tests/test_conservation.py).

Weights are random (no download, CPU, float32) with non-trivial biases and
BatchNorm statistics, so the BN-merge canonizer and every bias path is exercised
by the forward check. timm's default init leaves most of them at zero.

RUN IN ITS OWN PROCESS. Importing a port patches classes for the life of the
interpreter, so this directory is deliberately outside ``testpaths``:

    python -m pytest hilrp/tests_backend -v

The coexistence check is in-process, so it sees a port before and after LATER
ports patch, never the effect of earlier ones. Each port was also compared
against a fresh interpreter on pretrained weights; that is not automated here.
"""
import importlib

import pytest
import torch

import hilrp  # installs the transformers shim; must precede LXT

timm = pytest.importorskip("timm")
pytest.importorskip("zennit", reason="HiLRP backend missing: pip install 'lxt==2.1' zennit")
pytest.importorskip("lxt.efficient", reason="HiLRP backend missing: pip install 'lxt==2.1' zennit")

# The smallest timm variant of each family a port covers: (port module, entry point).
PORTS = {
    "swin_tiny_patch4_window7_224": ("swin_lxt", "attribute_swin"),
    "pvt_v2_b0":                    ("pvt_lxt", "attribute_pvt"),
    "maxvit_tiny_tf_224":           ("maxvit_lxt", "attribute_maxvit"),
    "mobilevitv2_050":              ("mobilevit_lxt", "attribute_mobilevit"),
    "mobilevit_xxs":                ("mobilevit_lxt", "attribute_mobilevit"),   # v1: softmax attention
    "efficientvit_b0":              ("efficientvit_lxt", "attribute_efficientvit"),
    "vit_tiny_patch16_224":         ("vit_lxt", "attribute_vit"),
}
CONSERVING = ("swin_tiny_patch4_window7_224", "pvt_v2_b0")   # guaranteed when bias-free

# dtype-tied ceilings (float32); the errors actually achieved are in the comments
TOL_FORWARD  = 1e-5    # max |logit diff| / max |logit|; achieved <= 7e-7 on every port
TOL_CONSERVE = 1e-4    # |sum(R)/logit - 1|, bias-free Swin / PVT; achieved <= 7e-6
TOL_COEXIST  = 1e-6    # max |map diff| / max |map| once all ports patched; achieved 0


def _build(name, bias_free):
    torch.manual_seed(0)
    model = timm.create_model(name, pretrained=False).eval()
    gen = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                if bias_free:
                    module.running_mean.zero_()
                else:
                    module.running_mean.normal_(0, 0.1, generator=gen)
                    module.running_var.uniform_(0.5, 1.5, generator=gen)
        for pname, param in model.named_parameters():
            if pname.endswith("bias"):
                param.zero_() if bias_free else param.normal_(0, 0.1, generator=gen)
    return model


@pytest.fixture(scope="module")
def runs():
    """Attribute every port once, in an order that keeps the references honest."""
    live = hilrp.patched_ports()
    if live:
        pytest.fail(f"needs a fresh interpreter: class-level patches already live from {live}")

    x = torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(2))
    models = {name: _build(name, bias_free=False) for name in PORTS}
    bias_free = {name: _build(name, bias_free=True) for name in CONSERVING}

    with torch.no_grad():                       # ALL references before ANY patch
        refs = {name: model(x) for name, model in models.items()}
    assert hilrp.patched_ports() == []

    out = {}
    for name, (module, entry) in PORTS.items():
        attribute = getattr(importlib.import_module(f"hilrp.{module}"), entry)
        target = int(refs[name][0].argmax())
        first = attribute(models[name], x, target=target)
        with torch.no_grad():
            patched = models[name](x)
        out[name] = dict(attribute=attribute, target=target, ref=refs[name],
                         patched=patched, first=first)
        if name in bias_free:
            out[name]["bias_free"] = attribute(bias_free[name], x)

    for name, run in out.items():               # again, with every port's patches live
        run["again"] = run["attribute"](models[name], x, target=run["target"])
    return out


@pytest.mark.parametrize("name", PORTS)
def test_patches_leave_the_forward_pass_unchanged(runs, name):
    run = runs[name]
    scale = max(run["ref"].abs().max().item(), 1.0)
    assert (run["patched"] - run["ref"]).abs().max().item() / scale < TOL_FORWARD
    # and under the zennit composite (Gamma hooks, merged BatchNorm)
    vanilla_logit = run["ref"][0, run["target"]].item()
    assert abs(run["first"]["logit"] - vanilla_logit) / scale < TOL_FORWARD


@pytest.mark.parametrize("name", PORTS)
def test_map_is_finite_and_not_blank(runs, name):
    pixel_map = runs[name]["first"]["pixel_map"]
    assert tuple(pixel_map.shape) == (224, 224)
    assert torch.isfinite(pixel_map).all()
    assert pixel_map.abs().sum() > 0


@pytest.mark.parametrize("name", PORTS)
def test_conservation_trace_is_complete_and_finite(runs, name):
    stage_sums = runs[name]["first"]["stage_sums"]
    assert stage_sums, "port returned no conservation trace"
    assert all(torch.isfinite(torch.tensor(v)) for _, v in stage_sums)


@pytest.mark.parametrize("name", PORTS)
def test_map_is_unchanged_once_every_port_has_patched(runs, name):
    first, again = runs[name]["first"]["pixel_map"], runs[name]["again"]["pixel_map"]
    assert (again - first).abs().max() / first.abs().max() <= TOL_COEXIST


@pytest.mark.parametrize("name", CONSERVING)
def test_bias_free_swin_and_pvt_conserve_at_every_capture(runs, name):
    res = runs[name]["bias_free"]
    trace = dict(res["stage_sums"], pixels=res["pixel_map"].sum().item() / res["logit"])
    worst = max(trace, key=lambda k: abs(trace[k] - 1.0))
    assert abs(trace[worst] - 1.0) < TOL_CONSERVE, f"{worst}: sum(R)/logit = {trace[worst]:.6f}"


# Executing-forward names of the LRP rules the ports install. A nonlinearity or
# normalization whose class forward is not one of these runs with its plain
# gradient, which breaks the rule silently: maps stay plausible, conservation
# drifts. timm builds activations from strings ('gelu_tanh' -> timm's own
# GELUTanh, not nn.GELU), so a patch on the torch class alone can miss them.
LRP_FORWARDS = {"non_linear_forward", "layer_norm_forward", "ln2d_identity_forward",
                "group_norm1_forward", "se_gate_forward"}
NEEDS_RULE = ("GELU", "GELUTanh", "QuickGELU", "SiLU", "Swish", "Hardswish", "HardSwish",
              "Mish", "Tanh", "LayerNorm", "LayerNorm2d", "GroupNorm", "GroupNorm1", "SEModule")


@pytest.mark.parametrize("name", PORTS)
def test_every_nonlinearity_and_norm_runs_an_lrp_rule(runs, name):
    """Coverage audit on the real architecture (runs after every port patched)."""
    model = _build(name, bias_free=False)
    gaps = []
    for mod_name, module in model.named_modules():
        cls = type(module)
        if cls.__name__ in NEEDS_RULE and cls.forward.__name__ not in LRP_FORWARDS:
            gaps.append(f"{mod_name}: {cls.__module__}.{cls.__name__}.forward={cls.forward.__name__}")
    assert not gaps, f"{len(gaps)} modules run without an LRP rule, e.g. {gaps[:3]}"


# Attention classes and the forward (or method) each port's rule installs.
ATTENTION_RULES = {
    "WindowAttention": ("forward", {"hilrp_window_attention_forward"}),
    "Attention": ("forward", {"cp_pvt_attention_forward", "cp_vit_attention_forward"}),
    "AttentionCl": ("forward", {"cp_attention_cl_forward"}),
    "LinearSelfAttention": ("forward", {"cp_linear_self_attention_forward"}),
    "LiteMLA": ("_attn", {"cp_lite_mla_attn"}),
}

_AUDIT_ALONE = """
import json, sys, importlib, torch, timm
import hilrp
sys.path.insert(0, {here!r})
from test_ports import _build, LRP_FORWARDS, NEEDS_RULE, ATTENTION_RULES
name, module, entry = sys.argv[1:4]
model = _build(name, bias_free=False)
getattr(importlib.import_module("hilrp." + module), entry)(model, torch.randn(1, 3, 224, 224))
gaps = []
for mod_name, m in model.named_modules():
    cls = type(m)
    if cls.__name__ in NEEDS_RULE and cls.forward.__name__ not in LRP_FORWARDS:
        gaps.append(mod_name + ": " + cls.__name__)
    if cls.__name__ in ATTENTION_RULES:
        meth, ok = ATTENTION_RULES[cls.__name__]
        if getattr(cls, meth).__name__ not in ok:
            gaps.append(mod_name + ": " + cls.__name__ + "." + meth + "=" + getattr(cls, meth).__name__)
print(json.dumps(gaps))
"""


@pytest.mark.parametrize("name", PORTS)
def test_each_port_alone_covers_its_architecture(name):
    """The same audit, attention classes included, in a FRESH interpreter where only
    this port has patched. In-process, another port's class-level patch can cover a
    gap (the ViT port's Attention patch hid that MobileViT-v1 had no attention rule)."""
    import json
    import os
    import subprocess
    import sys
    module, entry = PORTS[name]
    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run([sys.executable, "-c", _AUDIT_ALONE.format(here=here), name, module, entry],
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    gaps = json.loads(out.stdout.strip().splitlines()[-1])
    assert not gaps, f"{len(gaps)} modules run without an LRP rule, e.g. {gaps[:3]}"


def test_maxvit_batchnorm_fold_is_exact_and_reverts():
    """The opt-in MaxViT BatchNorm fold: forward-exact (float64), fully undone."""
    from hilrp import maxvit_lxt
    model = _build("maxvit_tiny_tf_224", bias_free=False).double()
    x = torch.randn(1, 3, 224, 224, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    state = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        ref = model(x)
        with maxvit_lxt.make_composite(model, fold_bn=True).context(model) as folded:
            out = folded(x)
        after = model(x)
    assert (out - ref).abs().max() / ref.abs().max() < 1e-10
    assert torch.equal(after, ref)
    assert all(torch.equal(state[k], v) for k, v in model.state_dict().items())
    assert maxvit_lxt.audit_coverage(model, fold_bn=True) == []


@pytest.mark.parametrize("inplace", [False, True])
def test_identity_rule_holds_for_in_place_activations(inplace):
    """R_in == R_out through an activation under the identity rule, in-place
    modules included. LXT's own version saves output/input AFTER an in-place
    activation has overwritten the input, so the ratio is 1 and the rule is
    silently skipped (EfficientViT's 42 Hardswish, MobileViT's SiLUs)."""
    import types
    import torch.nn.functional as F
    from hilrp.lxt_fixes import non_linear_forward
    act = types.SimpleNamespace(inplace=inplace, original_forward=lambda t: F.silu(t, inplace=inplace))
    torch.manual_seed(0)
    lin = torch.nn.Linear(16, 16)
    x = torch.randn(4, 16, requires_grad=True)
    z = lin(x)
    z_true = z.detach().clone()          # the pre-activation the layer below produced
    z.retain_grad()
    y = non_linear_forward(act, z)
    g = torch.randn_like(y)
    y.backward(g)
    r_out = (y * g).sum()
    r_in = (z_true * z.grad).sum()       # z itself may have been overwritten in place
    assert torch.allclose(r_in, r_out, rtol=1e-4, atol=1e-5), (r_in.item(), r_out.item())
