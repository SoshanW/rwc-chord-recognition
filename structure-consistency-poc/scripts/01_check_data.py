"""Inspection + usability report. No features required.

Prints, and writes results/data_report.txt: usable song count, skip reasons,
and repeat-group statistics (so the diagnostic's denominator is transparent).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import config
from src.data import metadata as M
from src.data.build import list_candidate_ids, usability_report
from src.data.chords import load_chords
from src.data.structure import load_structure, repeat_groups


def main():
    cand = list_candidate_ids()
    usable, skipped = usability_report()

    lines = []
    def out(s=""):
        print(s)
        lines.append(s)

    out("=" * 70)
    out("DATA / USABILITY REPORT")
    out("=" * 70)
    out(f"Candidates with audio+chords+structure : {len(cand)} / 100")
    out(f"Usable (>=1 repeated section, has chords): {len(usable)}")
    out(f"Skipped                                 : {len(skipped)}")
    for rid, why in skipped:
        out(f"    - {rid}: {why}")

    # repeat-group statistics over usable songs
    n_groups, n_instances, n_pairs = [], [], []
    label_counter = {}
    for rid in usable:
        secs = load_structure(M.structure_path_for(rid))
        groups = repeat_groups(secs)
        n_groups.append(len(groups))
        ninst = sum(len(v) for v in groups.values())
        n_instances.append(ninst)
        npairs = sum(len(v) * (len(v) - 1) // 2 for v in groups.values())
        n_pairs.append(npairs)
        for lab in groups:
            label_counter[lab] = label_counter.get(lab, 0) + 1

    out("")
    out("Repeat-group stats over usable songs:")
    out(f"    repeat groups / song : mean {np.mean(n_groups):.2f}  "
        f"min {min(n_groups)}  max {max(n_groups)}")
    out(f"    repeated instances/song: mean {np.mean(n_instances):.2f}")
    out(f"    repeat PAIRS / song   : mean {np.mean(n_pairs):.2f}  "
        f"total {sum(n_pairs)}")
    out("    most common repeated-section labels:")
    for lab, c in sorted(label_counter.items(), key=lambda x: -x[1])[:10]:
        out(f"        {lab:16s} repeated in {c} songs")

    out("")
    out("Conventions (surfaced, not silently chosen):")
    out(f"    frame rate            : {config.FRAME_RATE} Hz "
        f"({1000/config.FRAME_RATE:.0f} ms hop)")
    out(f"    chord vocabulary      : {config.VOCAB_NAME} (maj/min + N, 25 cls)")
    out(f"    structure time unit   : {config.STRUCTURE_TIME_UNIT}s (centiseconds)")
    out(f"    'same material'       : identical structure label within a song")
    out(f"    cross-repeat alignment: normalized-time (linear), "
        f"{config.REPEAT_RESAMPLE_POINTS} points")
    out(f"    MERT model            : {config.MERT_MODEL} (frozen)")

    (config.RESULTS_DIR / "data_report.txt").write_text(
        "\n".join(lines), encoding="utf-8")
    # persist usable id list for downstream scripts
    (config.CACHE_DIR / "usable_ids.txt").write_text(
        "\n".join(usable), encoding="utf-8")
    print(f"\nWrote {config.RESULTS_DIR / 'data_report.txt'}")


if __name__ == "__main__":
    main()
