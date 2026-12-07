"""Void-excluded scoring of the segmentation evaluation (scripts/eval/seg_eval.py).

A test of the repository scripts, not of the installed library: it imports from
scripts/, so it runs from a clone (CI job `scripts`), never under hilrp.tests_backend.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.eval.seg_eval import score_valid  # noqa: E402


def _case():
    valid = np.ones((8, 8), bool)
    valid[:2] = False                            # the two top rows are unlabelled
    region = np.zeros((8, 8), bool)
    region[4:6, 4:6] = True
    return valid, region


def test_peak_on_void_is_ignored():
    valid, region = _case()
    pm = np.zeros((8, 8))
    pm[0, 0], pm[4, 4] = 5.0, 1.0                # the global peak is on a void pixel
    s = score_valid(pm, region, valid)
    assert s["peak_on_void"] == 1.0 and s["point_valid"] == 1.0
    assert s["energy_valid"] == 1.0              # the void mass does not count
    assert np.isclose(s["area_valid"], 4 / 48)


def test_negative_maps_and_misses():
    valid, region = _case()
    pm = -np.ones((8, 8))
    pm[7, 7] = -0.5                              # the labelled peak is off the region
    s = score_valid(pm, region, valid)
    assert s["point_valid"] == 0.0 and np.isnan(s["energy_valid"]) and s["peak_on_void"] == 0.0


def test_no_void_matches_plain_definition():
    _, region = _case()
    pm = np.random.default_rng(0).standard_normal((8, 8))
    s = score_valid(pm, region, np.ones((8, 8), bool))
    pos = np.clip(pm, 0, None)
    assert np.isclose(s["energy_valid"], pos[region].sum() / pos.sum())
    assert np.isclose(s["energy_excess_valid"], s["energy_valid"] - region.mean())
