"""Robustness checks 1-4 on the cross-repeat finding, run from cached
strong-model predictions (seed 1337) + the existing pipeline.

Outputs a plain-text report to verification/RESULTS_seed<seed>.txt and stdout.
"""
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import config
from verification import common as C

L0 = config.REPEAT_RESAMPLE_POINTS  # 64


def per_song_table(records, preds, resampler=C.resample_nn, L=L0):
    """Return dict rwc_id -> dict with within/cross for model & oracle."""
    out = {}
    for r in records:
        a = r.aligned
        gt = a.chord_cls.astype(np.int16)
        pm = preds[r.rwc_id].astype(np.int16)

        def within(labels):
            # match the ORIGINAL within_section_error exactly: iterate ALL
            # section instances (incl. non-section labels) with len>=MIN.
            dis = tot = 0
            for k in range(len(a.instances)):
                idx = C.instance_frames(a, k)
                if len(idx) < config.MIN_SECTION_FRAMES:
                    continue
                p = labels[idx]
                dis += int(np.sum(p[1:] != p[:-1])); tot += len(p) - 1
            return dis / tot if tot else np.nan

        def cross(labels):
            rates = []
            for (k1, k2) in C.repeat_pairs(a):
                rates.append(C.pair_disagree(C.instance_frames(a, k1),
                                             C.instance_frames(a, k2),
                                             labels, L, resampler))
            return float(np.mean(rates)) if rates else np.nan

        out[r.rwc_id] = dict(
            m_within=within(pm), m_cross=cross(pm),
            o_within=within(gt), o_cross=cross(gt),
        )
    return out


def gap_vs_floor(tab):
    gvf, exc, mg, og = [], [], [], []
    for v in tab.values():
        if any(np.isnan([v['m_within'], v['m_cross'], v['o_within'], v['o_cross']])):
            continue
        model_gap = v['m_cross'] - v['m_within']
        oracle_gap = v['o_cross'] - v['o_within']
        gvf.append(model_gap - oracle_gap)
        exc.append(v['m_cross'] - v['o_cross'])
        mg.append(model_gap); og.append(oracle_gap)
    gvf = np.array(gvf); exc = np.array(exc)
    return dict(
        n=len(gvf),
        gvf=gvf.mean(), gvf_ci=C.bootstrap_ci(gvf),
        excess=exc.mean(), excess_ci=C.bootstrap_ci(exc),
        mean_m_within=np.mean([v['m_within'] for v in tab.values()]),
        mean_m_cross=np.mean([v['m_cross'] for v in tab.values()]),
        mean_o_within=np.mean([v['o_within'] for v in tab.values()]),
        mean_o_cross=np.mean([v['o_cross'] for v in tab.values()]),
        gvf_arr=gvf, exc_arr=exc, mg=np.array(mg), og=np.array(og),
    )


def compress(seq):
    """Run-length compress a label sequence -> list of (name, frac_start, frac_end)."""
    out = []
    n = len(seq)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and seq[j + 1] == seq[i]:
            j += 1
        out.append((C.name(seq[i]), i / n, (j + 1) / n))
        i = j + 1
    return out


# ============================================================================
def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else config.SPLIT_SEED
    records = C.load_records()
    preds = C.load_preds(seed)
    rec_by_id = {r.rwc_id: r for r in records}

    lines = []
    def out(s=""):
        print(s); lines.append(s)

    out("=" * 78)
    out(f"VERIFICATION PASS  (strong model, seed {seed})")
    out("=" * 78)

    # ---- reproduce headline ----
    tab = per_song_table(records, preds)
    g = gap_vs_floor(tab)
    out("\n[REPRODUCE] strong model, L=64 nearest-neighbour (original setting)")
    out(f"  mean within  model={g['mean_m_within']:.3f}  oracle={g['mean_o_within']:.3f}")
    out(f"  mean cross   model={g['mean_m_cross']:.3f}  oracle={g['mean_o_cross']:.3f}")
    out(f"  excess_cross (model_cross-oracle_cross) = {g['excess']:+.3f}  CI[{g['excess_ci'][0]:+.3f},{g['excess_ci'][1]:+.3f}]")
    out(f"  gap_vs_floor = {g['gvf']:+.3f}  CI[{g['gvf_ci'][0]:+.3f},{g['gvf_ci'][1]:+.3f}]   (n={g['n']})")
    out(f"  [target from README: gap_vs_floor=+0.056 CI[+0.040,+0.072]]")

    # =====================================================================
    # CHECK 1 : EYEBALL AUDIT  (top-5 songs by per-song gap_vs_floor)
    # =====================================================================
    out("\n" + "=" * 78)
    out("CHECK 1 - EYEBALL AUDIT (top 5 contributors to gap_vs_floor)")
    out("=" * 78)
    ids = [rid for rid in tab if not any(np.isnan(list(tab[rid].values())))]
    contrib = []
    for rid in ids:
        v = tab[rid]
        gvf_i = (v['m_cross'] - v['m_within']) - (v['o_cross'] - v['o_within'])
        contrib.append((gvf_i, rid))
    contrib.sort(reverse=True)
    top5 = [rid for _, rid in contrib[:5]]
    out(f"top5 = {top5}")

    for rid in top5:
        r = rec_by_id[rid]; a = r.aligned
        gt = a.chord_cls.astype(np.int16); pm = preds[rid].astype(np.int16)
        v = tab[rid]
        gvf_i = (v['m_cross'] - v['m_within']) - (v['o_cross'] - v['o_within'])
        out("\n" + "-" * 70)
        out(f"{rid}: per-song gap_vs_floor={gvf_i:+.3f}  "
            f"model[within={v['m_within']:.3f} cross={v['m_cross']:.3f}]  "
            f"oracle[within={v['o_within']:.3f} cross={v['o_cross']:.3f}]")
        # find the repeat group contributing the most model cross-disagreement
        best = None
        for label, idxs in a.repeat_index.items():
            kept = [k for k in idxs if len(C.instance_frames(a, k)) >= config.MIN_SECTION_FRAMES]
            if len(kept) < 2:
                continue
            mrates, orates = [], []
            for k1, k2 in combinations(kept, 2):
                mrates.append(C.pair_disagree(C.instance_frames(a, k1), C.instance_frames(a, k2), pm, L0, C.resample_nn))
                orates.append(C.pair_disagree(C.instance_frames(a, k1), C.instance_frames(a, k2), gt, L0, C.resample_nn))
            score = np.mean(mrates) - np.mean(orates)
            if best is None or score > best[0]:
                best = (score, label, kept, np.mean(mrates), np.mean(orates))
        if best is None:
            out("  (no usable repeat group)"); continue
        score, label, kept, mr, orr = best
        out(f"  worst group '{label}': {len(kept)} instances  model_cross={mr:.3f} oracle_cross={orr:.3f} (excess {mr-orr:+.3f})")
        # show GT (first instance) and each instance's predicted, compressed
        for k in kept:
            idx = C.instance_frames(a, k)
            dur = a.instances[k].end - a.instances[k].start
            seg_gt = compress(C.resample_nn(gt[idx], L0))
            seg_pm = compress(C.resample_nn(pm[idx], L0))
            out(f"   inst k={k:3d} t=[{a.instances[k].start:6.1f},{a.instances[k].end:6.1f}]s ({dur:4.1f}s, {len(idx)} fr)")
            out(f"      GT  : " + " ".join(f"{nm}@{s:.2f}-{e:.2f}" for nm, s, e in seg_gt))
            out(f"      PRED: " + " ".join(f"{nm}@{s:.2f}-{e:.2f}" for nm, s, e in seg_pm))
        # diagnostics: how much of the model cross-disagreement coincides with GT disagreement,
        # and shift sensitivity (misalignment test)
        diag_pairs = []
        for k1, k2 in combinations(kept, 2):
            ma = C.resample_nn(pm[C.instance_frames(a, k1)], L0)
            mb = C.resample_nn(pm[C.instance_frames(a, k2)], L0)
            ga = C.resample_nn(gt[C.instance_frames(a, k1)], L0)
            gb = C.resample_nn(gt[C.instance_frames(a, k2)], L0)
            mdis = (ma != mb)
            gdis = (ga != gb)
            coincide = float(np.mean(gdis[mdis])) if mdis.any() else 0.0
            # shift sensitivity: best disagreement over shifts -6..+6 positions
            base = np.mean(mdis)
            best_shift = base; best_s = 0
            for s in range(-6, 7):
                if s == 0:
                    continue
                if s > 0:
                    d = np.mean(ma[s:] != mb[:-s])
                else:
                    d = np.mean(ma[:s] != mb[-s:])
                if d < best_shift:
                    best_shift = d; best_s = s
            diag_pairs.append((base, best_shift, best_s, coincide))
        avg_coincide = np.mean([d[3] for d in diag_pairs])
        avg_base = np.mean([d[0] for d in diag_pairs])
        avg_bestshift = np.mean([d[1] for d in diag_pairs])
        out(f"   DIAG: of model-disagreeing positions, {avg_coincide*100:.0f}% also disagree in GT "
            f"(=> material/harmonic difference, not pure model flip).")
        out(f"   DIAG: shift test: mean disagree {avg_base:.3f} -> best over +/-6pos {avg_bestshift:.3f} "
            f"({'alignment-sensitive' if avg_base-avg_bestshift>0.05 else 'not shift-fixable'}).")

    # =====================================================================
    # CHECK 2 : ALIGNMENT SENSITIVITY
    # =====================================================================
    out("\n" + "=" * 78)
    out("CHECK 2 - ALIGNMENT SENSITIVITY (gap_vs_floor under other choices)")
    out("=" * 78)
    out(f"{'alignment':32s} {'gvf':>8s} {'95% CI':>20s}")
    for tag, rs, L in [
        ("NN  L=16", C.resample_nn, 16),
        ("NN  L=32", C.resample_nn, 32),
        ("NN  L=64 (ORIGINAL)", C.resample_nn, 64),
        ("NN  L=128", C.resample_nn, 128),
        ("NN  L=256", C.resample_nn, 256),
        ("modal-bin L=64", C.resample_modal, 64),
        ("modal-bin L=32", C.resample_modal, 32),
    ]:
        t = per_song_table(records, preds, resampler=rs, L=L)
        gg = gap_vs_floor(t)
        out(f"{tag:32s} {gg['gvf']:+8.3f} [{gg['gvf_ci'][0]:+.3f},{gg['gvf_ci'][1]:+.3f}]")

    # =====================================================================
    # CHECK 3 : FLOOR ESTIMATION (per-song paired vs pooled constant)
    # =====================================================================
    out("\n" + "=" * 78)
    out("CHECK 3 - FLOOR ESTIMATION ROBUSTNESS")
    out("=" * 78)
    mg, og, gvf = g['mg'], g['og'], g['gvf_arr']
    out(f"  per-song paired (ORIGINAL): mean(model_gap - oracle_gap) = {gvf.mean():+.3f} "
        f"CI[{C.bootstrap_ci(gvf)[0]:+.3f},{C.bootstrap_ci(gvf)[1]:+.3f}]")
    pooled_floor = og.mean()
    pooled = mg - pooled_floor
    out(f"  pooled constant floor = mean(oracle_gap) = {pooled_floor:.3f}")
    out(f"  model_gap - pooled_floor: mean = {pooled.mean():+.3f} "
        f"CI[{C.bootstrap_ci(pooled)[0]:+.3f},{C.bootstrap_ci(pooled)[1]:+.3f}]")
    out(f"  median per-song gap_vs_floor = {np.median(gvf):+.3f}")
    frac_pos = float(np.mean(gvf > 0))
    out(f"  sign test: {frac_pos*100:.0f}% of songs have model_gap > oracle_gap "
        f"({int(np.sum(gvf>0))}/{len(gvf)})")
    try:
        from scipy.stats import wilcoxon
        w = wilcoxon(mg, og)
        out(f"  Wilcoxon signed-rank (model_gap vs oracle_gap): stat={w.statistic:.1f} p={w.pvalue:.2e}")
    except Exception as e:
        out(f"  (scipy wilcoxon unavailable: {e})")

    # =====================================================================
    # CHECK 4 : REPEAT-SPECIFIC vs DISTANCE-SPECIFIC  (key control)
    # =====================================================================
    out("\n" + "=" * 78)
    out("CHECK 4 - REPEAT-SPECIFIC vs DISTANCE-SPECIFIC (the key control)")
    out("=" * 78)
    rep_rows, non_rows = [], []   # (song, dist, model_dis, oracle_dis, excess)
    for r in records:
        a = r.aligned
        gt = a.chord_cls.astype(np.int16); pm = preds[r.rwc_id].astype(np.int16)
        for (k1, k2) in C.repeat_pairs(a):
            d = abs(C.instance_mid(a, k1) - C.instance_mid(a, k2))
            md = C.pair_disagree(C.instance_frames(a, k1), C.instance_frames(a, k2), pm, L0, C.resample_nn)
            od = C.pair_disagree(C.instance_frames(a, k1), C.instance_frames(a, k2), gt, L0, C.resample_nn)
            rep_rows.append((r.rwc_id, d, md, od, md - od))
        for (k1, k2) in C.nonrepeat_pairs(a):
            d = abs(C.instance_mid(a, k1) - C.instance_mid(a, k2))
            md = C.pair_disagree(C.instance_frames(a, k1), C.instance_frames(a, k2), pm, L0, C.resample_nn)
            od = C.pair_disagree(C.instance_frames(a, k1), C.instance_frames(a, k2), gt, L0, C.resample_nn)
            non_rows.append((r.rwc_id, d, md, od, md - od))

    rep = np.array([[d, md, od, ex] for _, d, md, od, ex in rep_rows])
    non = np.array([[d, md, od, ex] for _, d, md, od, ex in non_rows])
    out(f"  n repeat pairs = {len(rep)}   n non-repeat pairs = {len(non)}")
    out(f"  distance (s): repeat med={np.median(rep[:,0]):.1f} [{np.percentile(rep[:,0],10):.0f}-{np.percentile(rep[:,0],90):.0f}]  "
        f"non-repeat med={np.median(non[:,0]):.1f} [{np.percentile(non[:,0],10):.0f}-{np.percentile(non[:,0],90):.0f}]")
    out(f"  RAW model disagreement:   repeat={rep[:,1].mean():.3f}   non-repeat={non[:,1].mean():.3f}")
    out(f"    (raw non-repeat is higher only because different sections have genuinely different chords;")
    out(f"     the fair comparison subtracts each pair's own oracle floor below.)")
    out(f"  ORACLE disagreement:      repeat={rep[:,2].mean():.3f}   non-repeat={non[:,2].mean():.3f}")
    out(f"  EXCESS (model-oracle):    repeat={rep[:,3].mean():+.3f}   non-repeat={non[:,3].mean():+.3f}")

    # distance-binned excess
    out("\n  Excess (model-oracle) by temporal-distance bin:")
    edges = [0, 30, 60, 90, 120, 1e9]
    out(f"    {'dist bin (s)':14s} {'rep n':>6s} {'rep excess':>11s} {'non n':>6s} {'non excess':>11s}")
    for lo, hi in zip(edges[:-1], edges[1:]):
        rm = rep[(rep[:,0] >= lo) & (rep[:,0] < hi)]
        nm = non[(non[:,0] >= lo) & (non[:,0] < hi)]
        lbl = f"{lo:.0f}-{'inf' if hi>1e8 else int(hi)}"
        rex = f"{rm[:,3].mean():+.3f}" if len(rm) else "   -  "
        nex = f"{nm[:,3].mean():+.3f}" if len(nm) else "   -  "
        out(f"    {lbl:14s} {len(rm):6d} {rex:>11s} {len(nm):6d} {nex:>11s}")

    # per-song nearest-distance matched comparison (paired bootstrap)
    out("\n  Per-song distance-MATCHED excess (each repeat pair matched to the")
    out("  nearest-distance non-repeat pair in the same song, |dd|<=15s):")
    matched_rep, matched_non, song_diffs = [], [], []
    by_song_non = defaultdict(list)
    for sid, d, md, od, ex in non_rows:
        by_song_non[sid].append((d, ex))
    by_song_rep = defaultdict(list)
    for sid, d, md, od, ex in rep_rows:
        by_song_rep[sid].append((d, ex))
    for sid in by_song_rep:
        cand = by_song_non.get(sid, [])
        if not cand:
            continue
        rex_list, nex_list = [], []
        cand_d = np.array([c[0] for c in cand]); cand_e = np.array([c[1] for c in cand])
        for d, ex in by_song_rep[sid]:
            j = np.argmin(np.abs(cand_d - d))
            if abs(cand_d[j] - d) <= 15:
                rex_list.append(ex); nex_list.append(cand_e[j])
        if rex_list:
            matched_rep += rex_list; matched_non += nex_list
            song_diffs.append(np.mean(rex_list) - np.mean(nex_list))
    matched_rep = np.array(matched_rep); matched_non = np.array(matched_non)
    song_diffs = np.array(song_diffs)
    out(f"    matched pairs: {len(matched_rep)}  across {len(song_diffs)} songs")
    out(f"    excess repeat={matched_rep.mean():+.3f}  excess non-repeat={matched_non.mean():+.3f}")
    if len(song_diffs):
        ci = C.bootstrap_ci(song_diffs)
        out(f"    per-song (repeat_excess - nonrepeat_excess) = {song_diffs.mean():+.3f} "
            f"CI[{ci[0]:+.3f},{ci[1]:+.3f}]")
        out(f"    -> if CI includes/below 0: excess is NOT repeat-specific (distance-driven).")
        out(f"    -> if CI clearly >0: repeats carry extra model inconsistency beyond distance.")
    out("\n  CAVEAT (stated honestly): non-repeat oracle disagreement is high, so")
    out("  non-repeat EXCESS can be compressed by a ceiling (model disagreement")
    out("  cannot exceed 1). Interpret the matched comparison with that in mind;")
    out("  the within-repeat distance trend above is the ceiling-free cross-check.")

    out("\n  Within-REPEAT excess vs distance (ceiling-free trend):")
    for lo, hi in zip(edges[:-1], edges[1:]):
        rm = rep[(rep[:,0] >= lo) & (rep[:,0] < hi)]
        if len(rm):
            lbl = f"{lo:.0f}-{'inf' if hi>1e8 else int(hi)}"
            out(f"    {lbl:10s} n={len(rm):4d}  excess={rm[:,3].mean():+.3f}")
    # correlation excess vs distance among repeat pairs
    if len(rep) > 2:
        cc = np.corrcoef(rep[:,0], rep[:,3])[0, 1]
        out(f"    Pearson r(distance, repeat-excess) = {cc:+.3f}")

    rpt = C.VDIR / f"RESULTS_seed{seed}.txt"
    rpt.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nwrote {rpt}")


if __name__ == "__main__":
    main()
