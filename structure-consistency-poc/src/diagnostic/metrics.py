"""The two diagnostic numbers, per song.

within_section_error
    How often *consecutive frames inside a single section* disagree in
    predicted chord -- the ordinary local label-churn baseline. Averaged over
    adjacent frame pairs within every section instance of the song.

cross_repeat_inconsistency
    How often *corresponding moments across repeats of the same section*
    receive different predicted chords. Repeats differ in length/timing, so we
    place each repeat instance on a normalized 0..1 timeline (linear time
    warp), resample its predicted-chord sequence to a common grid by
    nearest-neighbour, and for every grid position compare all pairs of
    instances in the repeat group. Averaged over positions and instance pairs.

Both are disagreement RATES in [0, 1], so they are directly comparable.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import List, Optional

import numpy as np

import config
from src.data.align import AlignedSong


def _resample_labels(seq: np.ndarray, n_points: int) -> np.ndarray:
    """Nearest-neighbour resample a categorical sequence to n_points on a
    normalized timeline."""
    if len(seq) == 0:
        return np.full(n_points, -1)
    pos = np.linspace(0, len(seq) - 1, n_points)
    return seq[np.round(pos).astype(int)]


@dataclass
class SongDiag:
    rwc_id: str
    within_section_error: Optional[float]
    cross_repeat_inconsistency: Optional[float]
    n_section_instances: int
    n_repeat_groups: int
    n_repeat_pairs: int
    frame_accuracy: Optional[float]


def within_section_error(aligned: AlignedSong, pred: np.ndarray) -> Optional[float]:
    """Adjacent-frame predicted-chord disagreement inside section instances."""
    disagree = 0
    total = 0
    for k, sec in enumerate(aligned.instances):
        idx = np.nonzero(aligned.sec_instance == k)[0]
        if len(idx) < config.MIN_SECTION_FRAMES:
            continue
        p = pred[idx]
        disagree += int(np.sum(p[1:] != p[:-1]))
        total += len(p) - 1
    if total == 0:
        return None
    return disagree / total


def cross_repeat_inconsistency(aligned: AlignedSong, pred: np.ndarray):
    """Matched-position disagreement across repeats. Returns (rate, n_pairs)."""
    L = config.REPEAT_RESAMPLE_POINTS
    pair_rates = []
    for label, inst_idxs in aligned.repeat_index.items():
        # predicted-chord sequence per instance, resampled to common grid
        seqs = []
        for k in inst_idxs:
            idx = np.nonzero(aligned.sec_instance == k)[0]
            if len(idx) < config.MIN_SECTION_FRAMES:
                continue
            seqs.append(_resample_labels(pred[idx], L))
        if len(seqs) < 2:
            continue
        for a, b in combinations(seqs, 2):
            pair_rates.append(float(np.mean(a != b)))
    if not pair_rates:
        return None, 0
    return float(np.mean(pair_rates)), len(pair_rates)


def diagnose_song(aligned: AlignedSong, pred: np.ndarray) -> SongDiag:
    wse = within_section_error(aligned, pred)
    cri, npairs = cross_repeat_inconsistency(aligned, pred)
    # frame accuracy vs ground-truth chord, for model-quality context only
    valid = aligned.sec_instance >= 0
    acc = (float(np.mean(pred[valid] == aligned.chord_cls[valid]))
           if valid.any() else None)
    return SongDiag(
        rwc_id=aligned.rwc_id,
        within_section_error=wse,
        cross_repeat_inconsistency=cri,
        n_section_instances=len(aligned.instances),
        n_repeat_groups=len(aligned.repeat_index),
        n_repeat_pairs=npairs,
        frame_accuracy=acc,
    )
