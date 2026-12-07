#!/usr/bin/env python
"""Relevance budget audit (Reviewer 2, E1; also R3.2, R4 W1, R5.1): where does the relevance that does not
reach the pixels go?

For one HiLRP configuration, per image, every leaf module of the backbone gets two measurements, taken on the
tensors the attribution actually uses (Gradient x Input, as in the ports):

  R_out(m) = sum(output * grad_output)   relevance arriving at the module's output
  R_in(m)  = sum(input  * grad_input)    relevance it passes to its input (after its rule)

sink(m) = R_out(m) - R_in(m) is the relevance the module absorbs (positive) or creates (negative). Each module
gets a private identity copy of its input (inputs are often shared by residual connections or several
projections, whose gradients would otherwise be summed), and the copy is made before the LRP composite's own
input hook, so its gradient is the one the rule produces. For Linear and Conv layers with a bias, the epsilon /
gamma rules divide by a denominator that includes the (gamma-modified) bias, so the sink is the bias's share up
to epsilon = 1e-6: "linear|bias". With BatchNorm-folding canonizers the bias is the folded one, so the
BatchNorm-folded biases are measured directly. Norms absorb through their affine bias (identity rule).
Everything is summed per category and per stage. What no leaf module accounts for (attention products,
residual additions with constant terms, pooling, class token) is reported as "other", so that

    logit = pixels + sum of all sinks + other

closes per image by construction, with every term named. Values are divided by the logit; images with
|logit| < 1e-6 are excluded.

  python scripts/hilrp/relevance_budget.py --model efficientvit_b2 \
      --config attn=attnlrp,conv_gamma=0.02,gamma=0.1 --n 1000 --out results/budget
"""
import argparse
import os
import re
import sys
import warnings
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

NORM_TYPES = (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d, nn.BatchNorm1d)
ACT_TYPES = (nn.GELU, nn.SiLU, nn.ReLU, nn.Hardswish, nn.Tanh, nn.Sigmoid, nn.ReLU6, nn.Hardsigmoid)


def category(mod):
    if isinstance(mod, (nn.Linear, nn.Conv2d)):
        return "linear"
    if isinstance(mod, NORM_TYPES) or "norm" in type(mod).__name__.lower():
        return "norm"
    if isinstance(mod, ACT_TYPES) or type(mod).__name__.lower() in ("gelutanh", "quickgelu"):
        return "act"
    return None


def stage_of(name):
    m = re.match(r"(stages|layers|blocks|stem|patch_embed|head|norm|fc)(?:\.(\d+))?", name)
    if not m:
        return "other"
    return m.group(1) + (f".{m.group(2)}" if m.group(2) is not None else "")


def parse(text):
    out = {}
    for kv in filter(None, (text or "").split(",")):
        k, v = kv.split("=")
        out[k] = float(v) if k in ("gamma", "conv_gamma") else v
    return out


class Recorder:
    """Forward hooks on every leaf module of interest; tensor hooks collect the gradients during the
    attribution's backward pass."""

    def __init__(self, model):
        # Registered before any attribution, so these hooks run BEFORE the composite's: the pre-hook sees the
        # module's original input. zennit replaces the input by an identity whose backward applies the rule, so
        # only the original tensor carries the rule's gradient; the replaced one carries the plain gradient.
        self.handles, self.rec, self.pending = [], [], {}
        for name, mod in model.named_modules():
            cat = category(mod)
            if cat is None or any(True for _ in mod.children()):
                continue
            self.handles.append(mod.register_forward_pre_hook(self._pre(name)))
            self.handles.append(mod.register_forward_hook(self._hook(name, mod, cat)))

    def _pre(self, name):
        def pre(module, args):
            x = args[0] if args and torch.is_tensor(args[0]) else None
            if x is None or not torch.is_grad_enabled() or not x.requires_grad:
                self.pending[name] = None
                return None
            # A private identity copy: the input tensor is often shared (residual connections, several
            # projections), and its gradient would sum every consumer. The copy's gradient is this module's alone.
            xc = x.clone()
            self.pending[name] = xc
            return (xc,) + tuple(args[1:])
        return pre

    def _hook(self, name, mod, cat):
        def hook(module, args, out):
            x = self.pending.pop(name, None)
            if not torch.is_grad_enabled() or not torch.is_tensor(out) or not out.requires_grad:
                return
            entry = dict(name=name, cat=cat, stage=stage_of(name), out=out.detach(), x=None if x is None else x.detach(),
                         bias=getattr(module, "bias", None), g_out=None, g_in=None)
            self.rec.append(entry)
            out.register_hook(lambda g, e=entry: e.__setitem__("g_out", g.detach()))
            if x is not None:
                x.register_hook(lambda g, e=entry: e.__setitem__("g_in", g.detach()))
        return hook

    def reset(self):
        self.rec = []

    def remove(self):
        for h in self.handles:
            h.remove()

    def sinks(self):
        """{(category, part, stage): value} for the last attribution."""
        out = defaultdict(float)
        for e in self.rec:
            if e["g_out"] is None:
                continue
            r_out = float((e["out"] * e["g_out"]).sum())
            r_in = float((e["x"] * e["g_in"]).sum()) if e["g_in"] is not None and e["x"] is not None else np.nan
            if np.isnan(r_in):
                continue
            sink = r_out - r_in
            part = "all"
            if e["cat"] == "linear":
                part = "bias" if e["bias"] is not None else "nobias"
            out[(e["cat"], part, e["stage"])] += sink
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", default="gamma=0.1")
    ap.add_argument("--data", default="data/ImageNetS/sample1000.pt")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default="results/budget")
    a = ap.parse_args()
    from hilrp import variants
    from scripts.eval.scene_eval import IM_MEAN, IM_STD
    from xai_bench.models.timm_models import InputStatsAdapter
    from xai_bench.registry import MODELS
    import xai_bench.models  # noqa: F401
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mw = MODELS.get(a.model)(); mw.model.eval().to(dev)
    inner, adapter = mw.model, None
    if isinstance(inner, InputStatsAdapter):
        adapter, inner = inner, inner.model
    attribute = variants.configure(a.model, **parse(a.config))
    rec = Recorder(inner)
    data = torch.load(a.data, map_location="cpu", weights_only=True)[:a.n]
    rows, keys = [], set()
    for r in data:
        x = ((r["image"].float()[None] / 255 - IM_MEAN) / IM_STD).to(dev)
        xn = x if adapter is None else adapter._adapt(x)
        with torch.no_grad():
            t = int(inner(xn)[0].argmax())
        rec.reset()
        res = attribute(inner, xn, target=t)
        inner.zero_grad(set_to_none=True)
        logit = float(res["logit"])
        pixels = float(res["pixel_map"].sum())
        s = rec.sinks()
        other = logit - pixels - sum(s.values())
        keys |= set(s)
        rows.append(dict(logit=logit, pixels=pixels, other=other, **{"|".join(k): v for k, v in s.items()}))
    rec.remove()
    cols = ["logit", "pixels", "other"] + sorted("|".join(k) for k in keys)
    M = np.array([[row.get(c, 0.0) for c in cols] for row in rows], dtype=float)
    os.makedirs(a.out, exist_ok=True)
    tag = a.config.replace("=", "-").replace(",", "_")
    np.savez(os.path.join(a.out, f"budget__{a.model}__{tag}.npz"), cols=np.array(cols), values=M)
    ok = np.abs(M[:, 0]) >= 1e-6
    frac = M[ok] / M[ok, :1]
    print(f"BUDGET {a.model} {a.config} n={ok.sum()} (median share of the logit; columns sum to 1 per image)")
    by_cat = defaultdict(lambda: np.zeros(ok.sum()))
    for j, c in enumerate(cols[1:], start=1):
        key = c if j < 3 else "|".join(c.split("|")[:2])
        by_cat[key] += frac[:, j]
    for k, v in sorted(by_cat.items(), key=lambda kv: -abs(np.median(kv[1]))):
        print(f"  {k:22s} median {np.median(v):+.3f}  IQR [{np.percentile(v, 25):+.3f}, {np.percentile(v, 75):+.3f}]")
    print("  closure check: max |1 - sum of shares| = %.2e" % np.abs(1 - frac[:, 1:].sum(1)).max())


if __name__ == "__main__":
    main()
