"""Metadata loading. ``metadata.csv`` is ';'-separated; we only need the ID,
title, tempo and duration. The CSV covers more rows than we have audio for, so
callers intersect with what actually exists on disk.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import config


@dataclass
class SongMeta:
    rwc_id: str          # e.g. RWC_P001
    title: str
    artist: str
    tempo: float | None
    duration: float | None


def load_metadata(path: Path = config.METADATA_CSV) -> Dict[str, SongMeta]:
    out: Dict[str, SongMeta] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            rid = row.get("RWCID", "").strip()
            if not rid:
                continue

            def _f(key):
                v = (row.get(key) or "").strip()
                try:
                    return float(v)
                except ValueError:
                    return None

            out[rid] = SongMeta(
                rwc_id=rid,
                title=(row.get("Title") or "").strip(),
                artist=(row.get("Artist") or "").strip(),
                tempo=_f("Tempo"),
                duration=_f("duration"),
            )
    return out


def structure_path_for(rwc_id: str) -> Path:
    """RWC_P001 -> structure/RM-P001.CHORUS.TXT"""
    num = rwc_id.split("_P")[-1]
    return config.STRUCTURE_DIR / f"RM-P{num}.CHORUS.TXT"


def chord_path_for(rwc_id: str) -> Path:
    return config.CHORDS_DIR / f"{rwc_id}.csv"


def audio_path_for(rwc_id: str) -> Path:
    return config.AUDIO_DIR / f"{rwc_id}.wav"
