"""Shared helpers for the verification pass. Reuses the existing pipeline
(build_record, AlignedSong, config). Adds only what the robustness checks need:
per-pair access, arbitrary alignment choices, and arbitrary section pairs.
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import config
from src.data.build import build_record
from src.data.chords import chord_class_name

VDIR = Path(__file__).resolve().parent
CACHE = VDIR / "cache"


# --------------------------------------------------------------------------
# alignment / resampling choices
# --------------------------------------------------------------------------
def resample_nn(seq: np.ndarray, n_points: int) -> np.ndarray:
    """Nearest-neighbour resample on normalized timeline (the ORIGINAL choice)."""
    if len(seq) == 0:
        return np.full(n_points, -1)
    pos = np.linspace(0, len(seq) - 1, n_points)
    return seq[np.round(pos).astype(int)]


def resample_modal(seq: np.ndarray, n_points: int) -> np.ndarray:
    """Alternative alignment: split into n_points contiguous bins on the
    normalized timeline and take the MODE (majority chord) of each bin. Robust
    to single-sample picking; a genuinely different matching rule."""
    if len(seq) == 0:
        return np.full(n_points, -1)
    edges = np.linspace(0, len(seq), n_points + 1)
    out = np.empty(n_points, dtype=seq.dtype)
    for i in range(n_points):
        lo = int(np.floor(edges[i]))
        hi = max(lo + 1, int(np.ceil(edges[i + 1])))
        hi = min(hi, len(seq))
        vals, counts = np.unique(seq[lo:hi], return_counts=True)
        out[i] = vals[np.argmax(counts)]
    return out


# --------------------------------------------------------------------------
# per-pair disagreement for arbitrary section instances
# --------------------------------------------------------------------------
def instance_frames(aligned, k):
    return np.nonzero(aligned.sec_instance == k)[0]


def instance_mid(aligned, k):
    sec = aligned.instances[k]
    return 0.5 * (sec.start + sec.end)


def pair_disagree(seq_a_idx, seq_b_idx, labels, L, resampler):
    a = resampler(labels[seq_a_idx], L)
    b = resampler(labels[seq_b_idx], L)
    return float(np.mean(a != b))


def valid_instances(aligned):
    """Indices of section instances long enough to count, with their label."""
    out = []
    for k, sec in enumerate(aligned.instances):
        idx = instance_frames(aligned, k)
        if len(idx) < config.MIN_SECTION_FRAMES:
            continue
        if sec.label in config.NON_SECTION_LABELS or not sec.label:
            continue
        out.append(k)
    return out


def repeat_pairs(aligned):
    """List of (k1,k2) instance pairs that are SAME-label repeats."""
    pairs = []
    for label, idxs in aligned.repeat_index.items():
        kept = [k for k in idxs if len(instance_frames(aligned, k)) >= config.MIN_SECTION_FRAMES]
        for a, b in combinations(kept, 2):
            pairs.append((a, b))
    return pairs


def nonrepeat_pairs(aligned):
    """List of (k1,k2) pairs of DIFFERENT-label real section instances."""
    ks = valid_instances(aligned)
    pairs = []
    for a, b in combinations(ks, 2):
        if aligned.instances[a].label != aligned.instances[b].label:
            pairs.append((a, b))
    return pairs


# --------------------------------------------------------------------------
# stats
# --------------------------------------------------------------------------
def bootstrap_ci(vals, n=10000, seed=config.SPLIT_SEED):
    vals = np.asarray(vals, float)
    rng = np.random.default_rng(seed)
    k = len(vals)
    means = np.array([rng.choice(vals, k, replace=True).mean() for _ in range(n)])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# --------------------------------------------------------------------------
# data loading
# --------------------------------------------------------------------------
def load_records():
    ids = (config.CACHE_DIR / "usable_ids.txt").read_text(encoding="utf-8").split()
    return [build_record(r) for r in ids]


def load_preds(seed):
    d = np.load(CACHE / f"preds_seed{seed}.npz")
    return {k: d[k] for k in d.files}


def name(c):
    return chord_class_name(int(c))
