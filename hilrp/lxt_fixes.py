"""Corrected versions of LXT rule patches. Every HiLRP port imports from here.

non_linear_forward
    LXT's identity rule for element-wise activations runs
        output = fn(input); save(output / input)
    and returns gradient = saved * out_grad, so that input * gradient equals
    output * out_grad (R_in = R_out). timm builds many activations IN PLACE
    (nn.SiLU(inplace=True), nn.Hardswish(inplace=True)). For those, fn(input)
    overwrites input with output before the ratio is taken, the saved ratio is
    exactly 1, and the activation silently falls back to passing the gradient
    straight through: the rule is not applied and conservation drifts at every
    such layer. Counted on the timm models we evaluate: MobileViT-v1 25,
    MobileViT-v2 16, EfficientViT-B2 42 (Hardswish), MaxViT-S 11 (SiLU);
    Swin, PVT-v2 and ViT have none.

    The fix runs the activation on a copy when the module is in place. Forward
    values are unchanged; only the input tensor is no longer overwritten.

The function keeps LXT's name, so coverage audits that look for
`non_linear_forward` still recognize it. A class must be patched with ONE of the
two versions only: patching it again with the other (keep_original=True) would
make `original_forward` point at the first patch.
"""
from lxt.efficient.rules import identity_rule_implicit


def non_linear_forward(self, x):
    """Identity rule (AttnLRP Eq. 9) on an element-wise activation, safe for
    in-place modules."""
    fn = self.original_forward
    if getattr(self, "inplace", False):
        return identity_rule_implicit(lambda t: fn(t.clone()), x)
    return identity_rule_implicit(fn, x)
