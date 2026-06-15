"""Aggregate per-song diagnostics into a GO / NO-GO verdict.

Three views, because the naive comparison is confounded:

1. LITERAL (the task's stated rule): is the long-context model's cross-repeat
   inconsistency clearly higher than its within-section error?

2. FLOOR: the same two numbers computed on GROUND-TRUTH chords. Adjacent frames
   (100 ms apart) are almost always the same chord, but matched cross-repeat
   positions are seconds apart and subject to normalized-time alignment slack
   plus genuine harmonic variation between repeats -- so the metric produces
   cross > within even for perfect labels. This is the floor.

3. FLOOR-CORRECTED: does the MODEL widen the cross-vs-within gap beyond that
   intrinsic floor (per-song paired model_gap - oracle_gap), AND how much
   reducible cross-repeat inconsistency sits above the floor
   (model_cross - oracle_cross)? This is the decision-relevant signal: the
   reducible cross-repeat error a consistency mechanism could target.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

import config
from src.diagnostic.metrics import SongDiag


def _bootstrap_ci(vals: np.ndarray, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    k = len(vals)
    means = np.array([rng.choice(vals, k, replace=True).mean() for _ in range(n)])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _paired(diags: List[SongDiag]):
    rows = [d for d in diags
            if d.within_section_error is not None
            and d.cross_repeat_inconsistency is not None]
    within = np.array([d.within_section_error for d in rows])
    cross = np.array([d.cross_repeat_inconsistency for d in rows])
    ids = [d.rwc_id for d in rows]
    return ids, within, cross


@dataclass
class GateResult:
    model: str
    n_songs: int
    mean_within: float
    mean_cross: float
    mean_diff: float
    ci_low: float
    ci_high: float
    mean_accuracy: float
    literal_verdict: str
    # floor-corrected fields (filled when oracle is supplied)
    excess_cross: float = float("nan")          # model_cross - oracle_cross
    excess_cross_ci: tuple = (float("nan"), float("nan"))
    gap_vs_floor: float = float("nan")          # model_gap - oracle_gap
    gap_vs_floor_ci: tuple = (float("nan"), float("nan"))
    corrected_verdict: str = "n/a"


def compute_gate(model_name: str, diags: List[SongDiag],
                 oracle: List[SongDiag] | None = None) -> GateResult:
    ids, within, cross = _paired(diags)
    diffs = cross - within
    lo, hi = _bootstrap_ci(diffs, seed=config.SPLIT_SEED)
    acc = np.array([d.frame_accuracy for d in diags
                    if d.frame_accuracy is not None])

    res = GateResult(
        model=model_name,
        n_songs=len(ids),
        mean_within=float(within.mean()),
        mean_cross=float(cross.mean()),
        mean_diff=float(diffs.mean()),
        ci_low=lo, ci_high=hi,
        mean_accuracy=float(acc.mean()) if len(acc) else float("nan"),
        literal_verdict="GO" if lo > config.GATE_MARGIN else "NO-GO",
    )

    if oracle is not None:
        omap = {d.rwc_id: d for d in oracle}
        ec, gvf = [], []
        for d in diags:
            o = omap.get(d.rwc_id)
            if (o is None or d.within_section_error is None
                    or d.cross_repeat_inconsistency is None
                    or o.within_section_error is None
                    or o.cross_repeat_inconsistency is None):
                continue
            ec.append(d.cross_repeat_inconsistency - o.cross_repeat_inconsistency)
            model_gap = d.cross_repeat_inconsistency - d.within_section_error
            oracle_gap = o.cross_repeat_inconsistency - o.within_section_error
            gvf.append(model_gap - oracle_gap)
        ec = np.array(ec); gvf = np.array(gvf)
        res.excess_cross = float(ec.mean())
        res.excess_cross_ci = _bootstrap_ci(ec, seed=config.SPLIT_SEED)
        res.gap_vs_floor = float(gvf.mean())
        res.gap_vs_floor_ci = _bootstrap_ci(gvf, seed=config.SPLIT_SEED)
        # Decision-relevant test: is there clearly reducible cross-repeat
        # inconsistency above the floor? (absolute above-floor headroom)
        res.corrected_verdict = ("GO" if res.excess_cross_ci[0] > config.GATE_MARGIN
                                 else "NO-GO")
    return res
