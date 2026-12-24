"""Chord annotation loading and reduction to the 25-class maj/min vocabulary.

Chord files: ';'-separated, header ``t_start;t_end;chord``, times in SECONDS.
Surface labels are Harte-style: ``Ab:min``, ``Gb:maj6``, ``Eb:maj/3``,
``Ab:min(*b3,*5)``, ``G:7``, ``N`` (no chord), etc.

JUDGMENT CALL (confirmed): reduce every chord to (root pitch-class, {maj,min})
plus a single ``N`` class => 25 classes. Quality is decided from the Harte
shorthand / interval list; inversions and added/omitted tones are ignored.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

# Pitch-class index for note names (Harte uses sharps and flats).
_PITCH = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "Fb": 4,
    "E#": 5, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9,
    "A#": 10, "Bb": 10, "B": 11, "Cb": 11, "B#": 0,
}

# The 25 classes: index 0 = N, then 1..24 = root*2 + (0 maj | 1 min).
N_CLASS = 0
N_CLASSES = 25


def chord_class_name(idx: int) -> str:
    if idx == N_CLASS:
        return "N"
    root = (idx - 1) // 2
    qual = "min" if (idx - 1) % 2 else "maj"
    names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    return f"{names[root]}:{qual}"


# Harte shorthand -> is-minor-third? We only need to know maj vs min third.
# These cover the shorthands that actually appear; unknown -> resolved from
# the explicit interval list if present, else treated as major-ish / N.
_MINOR_SHORTHANDS = {"min", "min7", "min6", "min9", "minmaj7", "dim", "dim7",
                     "hdim7", "min11", "min13", "m"}
_MAJOR_SHORTHANDS = {"maj", "maj7", "maj6", "maj9", "7", "9", "11", "13",
                     "aug", "sus2", "sus4", "5", "maj13", "6", "add9"}


def _root_pc(token: str):
    """Parse a root note token like 'Ab', 'F#', 'C' -> pitch class or None."""
    m = re.match(r"^([A-G])([#b]*)$", token)
    if not m:
        return None
    name = m.group(1) + m.group(2)
    return _PITCH.get(name)


def reduce_chord(label: str) -> int:
    """Map a surface chord label to a class index in [0, 24]."""
    label = label.strip()
    if label in ("N", "X", "", "NC"):
        return N_CLASS

    # Split root from quality: root is before ':' (Harte) or the whole thing.
    if ":" in label:
        root_tok, quality = label.split(":", 1)
    else:
        root_tok, quality = label, "maj"

    root = _root_pc(root_tok)
    if root is None:
        return N_CLASS

    # Strip inversion ('/...') and parenthesised alterations for the shorthand.
    shorthand = quality.split("/")[0]
    paren = ""
    pm = re.match(r"^([^(]*)(\(.*\))?$", shorthand)
    if pm:
        shorthand = pm.group(1)
        paren = pm.group(2) or ""
    shorthand = shorthand.strip()

    is_minor = None
    if shorthand in _MINOR_SHORTHANDS:
        is_minor = True
    elif shorthand in _MAJOR_SHORTHANDS:
        is_minor = False
    elif shorthand == "":  # e.g. "C:(...)" or bare interval list
        is_minor = None

    # Disambiguate from explicit intervals when shorthand is unknown/empty.
    # b3 present and 3 absent => minor; 3 present => major.
    if is_minor is None:
        if "b3" in paren and "*b3" not in paren:
            is_minor = True
        elif "3" in paren:
            is_minor = False
        else:
            # Unknown quality with no usable third info -> default to major
            # triad (rare; surfaced via the unmapped-label audit).
            is_minor = False

    return 1 + root * 2 + (1 if is_minor else 0)


@dataclass
class ChordInterval:
    start: float
    end: float
    cls: int


def load_chords(path: Path) -> List[ChordInterval]:
    out: List[ChordInterval] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter=";")
        header = next(reader, None)
        for row in reader:
            if len(row) < 3:
                continue
            start, end, lab = float(row[0]), float(row[1]), row[2]
            out.append(ChordInterval(start, end, reduce_chord(lab)))
    return out
