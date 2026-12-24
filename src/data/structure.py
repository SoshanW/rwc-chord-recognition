"""Structure annotation loading.

Files (``RM-P001.CHORUS.TXT``) are TAB-separated: ``start<TAB>end<TAB>"label"``
with times in CENTISECONDS (10 ms units) -- confirmed against song durations
(max_value / 100 == duration in seconds).

Repeat identity is carried directly by the label string: ``"chorus A"``
appearing 4x in a song marks 4 instances of the same material. We therefore
group section instances by identical label.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import config


@dataclass
class Section:
    start: float          # seconds
    end: float            # seconds
    label: str            # e.g. "chorus A"


def load_structure(path: Path) -> List[Section]:
    sections: List[Section] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                # tolerate whitespace-separated stray lines
                m = re.match(r"^\s*(\d+)\s+(\d+)\s+\"?(.*?)\"?\s*$", line)
                if not m:
                    continue
                s, e, lab = m.group(1), m.group(2), m.group(3)
            else:
                s, e, lab = parts[0], parts[1], parts[2]
            try:
                start = float(s) * config.STRUCTURE_TIME_UNIT
                end = float(e) * config.STRUCTURE_TIME_UNIT
            except ValueError:
                continue
            lab = lab.strip().strip('"').strip()
            sections.append(Section(start, end, lab))
    return sections


def repeat_groups(sections: List[Section]) -> Dict[str, List[Section]]:
    """Group section instances by identical label. Only labels with >=2
    instances (and that are real musical sections) form repeat groups."""
    groups: Dict[str, List[Section]] = {}
    for sec in sections:
        if sec.label in config.NON_SECTION_LABELS or not sec.label:
            continue
        groups.setdefault(sec.label, []).append(sec)
    return {k: v for k, v in groups.items() if len(v) >= 2}
