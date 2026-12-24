"""Glue: assemble the usable song list and build feature+label records.

A song is *usable* if it has audio, a non-empty chord file, and a structure
file that yields at least one repeat group (>=2 instances of some section
label) -- without a repeat group the cross-repeat metric is undefined.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

import config
from src.data import metadata as M
from src.data.align import AlignedSong, align_song
from src.data.chords import load_chords
from src.data.structure import load_structure, repeat_groups
from src.features.mert import cached_features


@dataclass
class SongRecord:
    rwc_id: str
    feat: np.ndarray            # [T, 768]
    aligned: AlignedSong


def list_candidate_ids() -> List[str]:
    meta = M.load_metadata()
    ids = []
    for rid in sorted(meta):
        if (M.audio_path_for(rid).exists()
                and M.chord_path_for(rid).exists()
                and M.structure_path_for(rid).exists()):
            ids.append(rid)
    return ids


def usability_report():
    """Return (usable_ids, skipped) without needing features (uses durations
    from the annotation timeline). A song is usable iff it has >=1 repeat
    group and a non-empty chord file."""
    usable, skipped = [], []
    for rid in list_candidate_ids():
        chords = load_chords(M.chord_path_for(rid))
        sections = load_structure(M.structure_path_for(rid))
        groups = repeat_groups(sections)
        if not chords:
            skipped.append((rid, "no chords"))
        elif not groups:
            skipped.append((rid, "no repeated sections"))
        else:
            usable.append(rid)
    return usable, skipped


def build_record(rid: str) -> SongRecord:
    feat = cached_features(rid, M.audio_path_for(rid))
    n_frames = len(feat)
    chords = load_chords(M.chord_path_for(rid))
    sections = load_structure(M.structure_path_for(rid))
    aligned = align_song(rid, n_frames, chords, sections)
    return SongRecord(rid, feat, aligned)
