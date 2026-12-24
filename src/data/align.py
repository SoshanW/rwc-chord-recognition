"""Align chords + structure onto the common feature frame grid.

The grid is defined by the cached features: frame ``i`` has center time
``(i + 0.5) / FRAME_RATE`` seconds. We assign each frame the chord class active
at its center, and the section instance containing its center (if any).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

import config
from src.data.chords import ChordInterval, N_CLASS
from src.data.structure import Section


@dataclass
class AlignedSong:
    rwc_id: str
    n_frames: int
    chord_cls: np.ndarray          # int [T]  -- ground-truth chord class
    sec_instance: np.ndarray       # int [T]  -- index into `instances`, -1 = none
    instances: List[Section]       # flat list of section instances (in order)
    # repeat group -> list of instance indices (only labels w/ >=2 instances)
    repeat_index: dict


def _frame_centers(n_frames: int) -> np.ndarray:
    return (np.arange(n_frames) + 0.5) / config.FRAME_RATE


def align_song(rwc_id: str, n_frames: int,
               chords: List[ChordInterval],
               sections: List[Section]) -> AlignedSong:
    centers = _frame_centers(n_frames)

    # --- chords ---
    chord_cls = np.full(n_frames, N_CLASS, dtype=np.int16)
    if chords:
        starts = np.array([c.start for c in chords])
        ends = np.array([c.end for c in chords])
        clss = np.array([c.cls for c in chords], dtype=np.int16)
        idx = np.searchsorted(starts, centers, side="right") - 1
        valid = (idx >= 0) & (idx < len(chords))
        sel = idx[valid]
        inside = centers[valid] < ends[sel]
        rows = np.nonzero(valid)[0][inside]
        chord_cls[rows] = clss[sel[inside]]

    # --- sections (keep all instances, in time order) ---
    instances = sorted(sections, key=lambda s: s.start)
    sec_instance = np.full(n_frames, -1, dtype=np.int32)
    for k, sec in enumerate(instances):
        m = (centers >= sec.start) & (centers < sec.end)
        sec_instance[m] = k

    # --- repeat groups by identical label (>=2 instances) ---
    by_label: dict = {}
    for k, sec in enumerate(instances):
        if sec.label in config.NON_SECTION_LABELS or not sec.label:
            continue
        by_label.setdefault(sec.label, []).append(k)
    repeat_index = {lab: idxs for lab, idxs in by_label.items() if len(idxs) >= 2}

    return AlignedSong(rwc_id, n_frames, chord_cls, sec_instance,
                       instances, repeat_index)
