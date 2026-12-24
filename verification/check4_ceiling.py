"""Ceiling control for Check 4.

Objection: non-repeat pairs have a high oracle floor (genuinely different
chords), so their model EXCESS (model-oracle) is compressed by the [0,1]
ceiling -- making repeats look spuriously more 'repeat-specific'. This script
removes that confound by comparing repeat vs non-repeat model excess WITHIN
matched oracle-floor strata (and on low-floor non-repeat pairs only).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import config
from verification import common as C

L0 = config.REPEAT_RESAMPLE_POINTS


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else config.SPLIT_SEED
    records = C.load_records()
    preds = C.load_preds(seed)

    rep, non = [], []  # (oracle_dis, excess, model_dis)
    for r in records:
        a = r.aligned
        gt = a.chord_cls.astype(np.int16); pm = preds[r.rwc_id].astype(np.int16)
        for (k1, k2) in C.repeat_pairs(a):
            md = C.pair_disagree(C.instance_frames(a, k1), C.instance_frames(a, k2), pm, L0, C.resample_nn)
            od = C.pair_disagree(C.instance_frames(a, k1), C.instance_frames(a, k2), gt, L0, C.resample_nn)
            rep.append((od, md - od, md))
        for (k1, k2) in C.nonrepeat_pairs(a):
            md = C.pair_disagree(C.instance_frames(a, k1), C.instance_frames(a, k2), pm, L0, C.resample_nn)
            od = C.pair_disagree(C.instance_frames(a, k1), C.instance_frames(a, k2), gt, L0, C.resample_nn)
            non.append((od, md - od, md))
    rep = np.array(rep); non = np.array(non)

    print("=" * 78)
    print(f"CHECK 4 CEILING CONTROL (seed {seed}) - within matched oracle-floor strata")
    print("=" * 78)
    print("Both EXCESS (model-oracle) and RAW model disagreement, per oracle-floor bin.")
    print("Raw model_dis avoids the mechanical excess=model-oracle confound.")
    print(f"{'oracle-floor':14s} {'rep n':>6s} {'rep exc':>8s} {'rep raw':>8s} "
          f"{'non n':>6s} {'non exc':>8s} {'non raw':>8s}")
    edges = [0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 1.01]
    for lo, hi in zip(edges[:-1], edges[1:]):
        rm = rep[(rep[:, 0] >= lo) & (rep[:, 0] < hi)]
        nm = non[(non[:, 0] >= lo) & (non[:, 0] < hi)]
        def f(arr, col):
            return f"{arr[:,col].mean():+.3f}" if len(arr) else "   -  "
        print(f"  {lo:.1f}-{hi if hi<1 else 1.0:.1f}        {len(rm):6d} {f(rm,1):>8s} {f(rm,2):>8s} "
              f"{len(nm):6d} {f(nm,1):>8s} {f(nm,2):>8s}")

    # low-floor-only comparison: non-repeat pairs that happen to share harmony
    lo_non = non[non[:, 0] < 0.3]
    lo_rep = rep[rep[:, 0] < 0.3]
    print(f"\n  Low-floor pairs only (oracle_dis < 0.3, ceiling-free):")
    print(f"    repeat:     n={len(lo_rep):5d}  excess={lo_rep[:,1].mean():+.3f}  raw model_dis={lo_rep[:,2].mean():.3f}")
    print(f"    non-repeat: n={len(lo_non):5d}  excess={lo_non[:,1].mean():+.3f}  raw model_dis={lo_non[:,2].mean():.3f}")
    print(f"    -> if repeat excess STILL >> non-repeat excess here, the effect")
    print(f"       is repeat-specific and NOT a ceiling artifact.")


if __name__ == "__main__":
    main()
