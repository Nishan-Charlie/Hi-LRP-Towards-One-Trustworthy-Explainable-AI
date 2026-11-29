#!/usr/bin/env python
"""Tables from the per-image result files of scene_eval.py / seg_eval.py.

Reads every `{dataset}__{model}__{method_tag}[_partKofN].npz` in --results,
joins the parts of a split run (all K parts must be present; images are
re-ordered by their dataset index), and writes, per dataset:

  * summary.csv     model, method, n, top-1, and per metric the mean with a
                    95% bootstrap interval (images resampled, --boot draws)
  * paired.csv      reference method (default: hilrp) minus every other method
                    on the same model and the same images: mean difference,
                    95% paired-bootstrap interval, Wilcoxon signed-rank p
  * strata.csv      the means split by object area (fraction of the image
                    covered by the target's mask), the small-object regime
                    being the one where map resolution matters
  * a markdown print of summary and paired tables

    python scripts/eval/aggregate.py --results results/scene --dataset imagenets_full
"""
import argparse
import glob
import os
import re
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

METRICS = ("point", "point_tol", "energy_excess", "rra", "prec_top1", "halo", "ap", "srg",
           "conservation", "distractor")
HIGHER_IS_BETTER = {m: True for m in METRICS} | {"halo": False, "distractor": False}
AREA_BINS = ((0.0, 0.05, "tiny <5%"), (0.05, 0.2, "small 5-20%"), (0.2, 0.5, "medium 20-50%"),
             (0.5, 1.01, "large >50%"))
NAME = re.compile(r"^(?P<ds>[^_]+(?:_[^_]+)*?)__(?P<model>.+?)__(?P<method>.+?)(?:_part(?P<k>\d+)of(?P<K>\d+))?\.npz$")


def load_cells(results, dataset, allow_partial=False):
    """{(model, method): {key: array}} with split parts joined."""
    parts = defaultdict(dict)
    for f in glob.glob(os.path.join(results, f"{dataset}__*.npz")):
        m = NAME.match(os.path.basename(f))
        if not m or m["ds"] != dataset:
            continue
        k, n = (int(m["k"]), int(m["K"])) if m["k"] else (0, 1)
        parts[(m["model"], m["method"], n)][k] = f
    cells = {}
    for (model, method, n), got in sorted(parts.items()):
        if len(got) < n and allow_partial:
            n = len(got)                         # a deliberate subsample (e.g. the dev split's part 0/9)
            got = dict(enumerate(got[k] for k in sorted(got)))
        elif len(got) < n:
            print(f"  incomplete: {model} {method} has parts {sorted(got)} of {n}; skipped")
            continue
        zs = [np.load(got[k]) for k in range(n)]          # numeric and unicode arrays only, no pickle
        keys = set.intersection(*(set(z.files) for z in zs))
        cell = {key: np.concatenate([np.atleast_1d(z[key]) for z in zs]) for key in keys
                if zs[0][key].ndim == 1}
        if "index" in cell:
            order = np.argsort(cell["index"], kind="stable")
            cell = {key: v[order] for key, v in cell.items()}
        if (model, method) in cells:
            print(f"  duplicate cell {model} {method}: keeping the first")
            continue
        cells[(model, method)] = cell
    return cells


def boot_ci(values, rng, draws):
    v = values[np.isfinite(values)]
    if v.size == 0:
        return np.nan, np.nan, np.nan, 0
    means = v[rng.integers(0, v.size, size=(draws, v.size))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return v.mean(), lo, hi, v.size


def numeric(cell, key):
    v = cell.get(key)
    return None if v is None or v.dtype.kind not in "fiub" else v.astype(float)


def summary(cells, rng, draws):
    rows = []
    for (model, method), cell in sorted(cells.items()):
        row = {"model": model, "method": method, "n": len(next(iter(cell.values()))),
               "top1": np.nanmean(cell["correct1"]) if "correct1" in cell else np.nan}
        for key in METRICS:
            v = numeric(cell, key)
            if v is None or not np.isfinite(v).any():
                continue
            mean, lo, hi, _ = boot_ci(v, rng, draws)
            row[key], row[key + "_lo"], row[key + "_hi"] = mean, lo, hi
        rows.append(row)
    return rows


def paired(cells, reference, rng, draws):
    rows = []
    for (model, method), ref in sorted(cells.items()):
        if method != reference:
            continue
        for (model2, other), cell in sorted(cells.items()):
            if model2 != model or other == reference:
                continue
            if "index" in ref and "index" in cell:
                common, ia, ib = np.intersect1d(ref["index"], cell["index"], return_indices=True)
            else:
                n = min(len(ref["point"]), len(cell["point"]))
                ia = ib = np.arange(n)
            for key in METRICS:
                a, b = numeric(ref, key), numeric(cell, key)
                if a is None or b is None:
                    continue
                d = a[ia] - b[ib]
                d = d[np.isfinite(d)]
                if d.size < 10:
                    continue
                mean, lo, hi, n = boot_ci(d, rng, draws)
                try:
                    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                except ValueError:
                    p = np.nan
                better = mean > 0 if HIGHER_IS_BETTER[key] else mean < 0
                sig = (lo > 0 or hi < 0)
                rows.append({"model": model, "reference": reference, "other": other, "metric": key, "n": n,
                             "diff": mean, "lo": lo, "hi": hi, "wilcoxon_p": p,
                             "verdict": ("ref better" if better else "other better") if sig else "tie"})
    return rows


def strata(cells):
    """Means per object-area bin, and per prediction outcome (R1.4: correctly and
    incorrectly classified images are both evaluated; this reports them apart)."""
    rows = []
    for (model, method), cell in sorted(cells.items()):
        area = numeric(cell, "area")
        if area is None:
            continue
        splits = [(label, (area >= lo) & (area < hi)) for lo, hi, label in AREA_BINS]
        correct = numeric(cell, "correct1")
        if correct is not None:
            splits += [("correct", correct == 1), ("misclassified", correct == 0)]
        for label, sel in splits:
            if not sel.any():
                continue
            row = {"model": model, "method": method, "stratum": label, "n": int(sel.sum())}
            for key in METRICS:
                v = numeric(cell, key)
                if v is not None and np.isfinite(v[sel]).any():
                    row[key] = np.nanmean(v[sel])
            rows.append(row)
    return rows


def write_csv(rows, path):
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(f"{r[c]:.4g}" if isinstance(r.get(c), float) else str(r.get(c, "")) for c in cols) + "\n")


def print_markdown(rows, keys, title):
    print(f"\n### {title}\n")
    print("| model | method | n | top-1 | " + " | ".join(keys) + " |")
    print("|---" * (4 + len(keys)) + "|")
    for r in rows:
        vals = [f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]" if k in r else "-" for k in keys]
        print(f"| {r['model']} | {r['method']} | {r['n']} | {r['top1']:.3f} | " + " | ".join(vals) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/scene")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--reference", default="hilrp")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--allow-partial", action="store_true", help="use the parts present (a subsample run)")
    ap.add_argument("--out", default=None, help="default: <results>/tables/<dataset>")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    cells = load_cells(a.results, a.dataset, a.allow_partial)
    if not cells:
        raise SystemExit(f"no result files for {a.dataset} in {a.results}")
    out = a.out or os.path.join(a.results, "tables", a.dataset)
    os.makedirs(out, exist_ok=True)
    summ = summary(cells, rng, a.boot)
    pair = paired(cells, a.reference, rng, a.boot)
    write_csv(summ, os.path.join(out, "summary.csv"))
    write_csv(pair, os.path.join(out, "paired.csv"))
    write_csv(strata(cells), os.path.join(out, "strata.csv"))
    print_markdown(summ, ["energy_excess", "srg", "rra", "prec_top1", "point"], f"{a.dataset}: means, 95% CI")
    if pair:
        print(f"\n### {a.dataset}: {a.reference} minus other (paired), significant cells\n")
        for r in pair:
            if r["metric"] in ("energy_excess", "srg", "rra", "prec_top1", "point"):
                print(f"{r['model']:30s} vs {r['other']:28s} {r['metric']:13s} {r['diff']:+.3f} "
                      f"[{r['lo']:+.3f}, {r['hi']:+.3f}] p={r['wilcoxon_p']:.1e}  {r['verdict']}")
    print(f"\nwrote {out}/summary.csv, paired.csv, strata.csv")


if __name__ == "__main__":
    main()
