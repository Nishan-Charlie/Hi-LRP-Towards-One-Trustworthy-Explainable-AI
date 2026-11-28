"""A bias-free generalized gamma rule for convolutions with folded BatchNorm.

Why
---
zennit's generalized Gamma redistributes a neuron's relevance over its inputs
AND its bias, in proportion to the gamma-modified contributions. After a
BatchNorm is folded into the preceding convolution (the standard canonization),
MobileNet-style blocks (MobileViT, EfficientViT's MBConv) carry large biases
that are comparable to the input contributions. A layer then passes on
R_out * (denominator - bias share) / denominator: with a large positive bias
most relevance is absorbed, with a large negative bias it inflates, and over
some 30 such layers the input sum collapses to ~0 or blows up (measured on
MobileViT-v1/v2 and EfficientViT-B2 once the identity rule is actually applied,
see hilrp/lxt_fixes.py).

Setting zero_params='bias' in zennit's Gamma does not fix it: the rule still
chooses which sign to favour from the TRUE output (bias included) while its
denominators exclude the bias, so the two disagree whenever the bias decides
the sign, and the denominator can be ~0 or of the wrong sign (relevance sums
of 1e20 measured).

The rule
--------
GammaBiasFree removes the bias from every modified forward pass AND from the
branch selection. For a neuron with bias-free pre-activation c = P - N
(P, N >= 0 the positive and negative contribution mass), the favoured sign is
s = sign(c) and the denominator is c + gamma * (mass of sign s), which has the
sign of c and magnitude >= gamma * max(P, N) * [s-matched] > 0. So

  * every neuron passes its relevance on exactly (sum over inputs = R_out),
    i.e. the layer is conservative by construction, with no bias absorption;
  * the redistribution is the generalized gamma rule of the bias-free affine
    map, so gamma keeps its usual meaning (favour the contributions that agree
    with the neuron's net input).

The price is the usual one of a bias-free rule: the bias's part of the output
is attributed to the inputs instead of being discarded. Whether that helps or
hurts the map is an empirical question, decided on the development split.
"""
from zennit.core import BasicHook, ParamMod, Stabilizer


def _mod(gamma, lo, hi, bias_scale, with_bias):
    """gamma-modified parameters; the bias, if kept, scaled by bias_scale."""
    def modifier(param, name):
        out = param + gamma * param.clamp(min=lo, max=hi) if gamma else param
        if name == "bias":
            return out * bias_scale if with_bias else out * 0.
        return out
    return ParamMod(modifier)


class GammaPartialBias(BasicHook):
    """Generalized gamma rule with the bias scaled by `bias_scale` in EVERY
    modified pass, the branch-selecting one included (see module doc).

    bias_scale = 1 is zennit's generalized Gamma (the bias absorbs its share);
    bias_scale = 0 is bias-free (each neuron passes its relevance on exactly).
    In between, the layer keeps a fraction of the bias's share. Because the
    branch sign and the denominators see the same scaled bias, the denominator
    always has the branch's sign and is bounded away from zero, for every value.
    """

    def __init__(self, gamma=0.25, bias_scale=0.0, stabilizer=1e-6):
        stabilizer_fn = Stabilizer.ensure(stabilizer)
        lam = float(bias_scale)
        super().__init__(
            input_modifiers=[
                lambda input: input.clamp(min=0),
                lambda input: input.clamp(max=0),
                lambda input: input.clamp(min=0),
                lambda input: input.clamp(max=0),
                lambda input: input,
            ],
            param_modifiers=[
                _mod(gamma, 0., None, lam, True),      # x+ w+ amplified (+ scaled positive-branch bias)
                _mod(gamma, None, 0., lam, False),     # x- w- amplified
                _mod(gamma, None, 0., lam, True),      # x+ w- amplified (+ scaled negative-branch bias)
                _mod(gamma, 0., None, lam, False),     # x- w+ amplified
                _mod(0., None, None, lam, True),       # output with the scaled bias: selects the branch
            ],
            output_modifiers=[lambda output: output] * 5,
            gradient_mapper=(
                lambda out_grad, outputs: [
                    output * out_grad / stabilizer_fn(denom)
                    for output, denom in (
                        [(outputs[4] > 0., sum(outputs[:2]))] * 2
                        + [(outputs[4] < 0., sum(outputs[2:4]))] * 2
                    )
                ] + [out_grad * 0.]
            ),
            reducer=(
                lambda inputs, gradients: sum(input * gradient for input, gradient in zip(inputs[:4], gradients[:4]))
            ),
        )


class GammaBiasFree(GammaPartialBias):
    """The bias-free member of the family (bias_scale = 0): exactly conservative per neuron."""

    def __init__(self, gamma=0.25, stabilizer=1e-6):
        super().__init__(gamma=gamma, bias_scale=0.0, stabilizer=stabilizer)
