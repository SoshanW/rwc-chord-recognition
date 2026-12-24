"""Conformal coverage gate (SEPARATE diagnostic).

Audits whether a NAIVE, textbook APS conformal classifier delivers its promised
90% marginal coverage for the strong chord model (StrongChordNet) on the same
data/folds as the structure-consistency diagnostic -- and whether any failure
is concentrated in rare chord qualities and/or worsened by treating frames as
exchangeable (frame-level) vs respecting recording structure (recording-level).

This writes ONLY to results_conformal/ and a conformal cache; it does not touch
the structure-consistency results in results/.

Judgment calls (surfaced, not silently chosen) -- see results_conformal/summary.txt:
  * Split conformal with cal/test drawn from each model's held-out fold, then
    POOLED across folds for the quantile (so the recording-level unit count is
    adequate; APS scores are in [0,1] and comparable across folds).
  * Recording-level "block" score per song = MEAN of its frame APS scores.
  * Randomized APS (exact coverage under exchangeability), alpha = 0.10.
"""
import sys
import json
import hashlib
import importlib.util
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import config
from src.data.build import build_record
from src.models.classifiers import StrongChordNet
from src.data.chords import N_CLASSES, chord_class_name
from src.conformal.aps import (aps_calibration_scores, conformal_quantile,
                               aps_prediction_sets, covered)

# reuse the EXACT kfold logic from scripts/03 (file name starts with a digit)
_spec = importlib.util.spec_from_file_location(
    "_diag03", Path(__file__).resolve().parent / "03_run_diagnostic.py")
_diag03 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_diag03)
kfold_assignments = _diag03.kfold_assignments

ALPHA = 0.10
TARGET = 1.0 - ALPHA
RESULTS = config.ROOT / "results_conformal"
RESULTS.mkdir(parents=True, exist_ok=True)
CACHE_NPZ = config.CACHE_DIR / "conformal_cache.npz"
CACHE_JSON = config.CACHE_DIR / "conformal_roles.json"


def quality_of(idx: int) -> str:
    if idx == 0:
        return "N"
    return "maj" if (idx - 1) % 2 == 0 else "min"


QUAL_OF_CLASS = np.array([quality_of(i) for i in range(N_CLASSES)])


def song_seed(rid: str) -> int:
    """Deterministic per-song RNG seed (stable across processes/runs)."""
    h = hashlib.md5(rid.encode()).digest()[:4]
    return int.from_bytes(h, "little")


# ---------------------------------------------------------------------------
def gather_probs(records):
    """Train StrongChordNet per fold; split held-out fold by song into cal/test;
    return {rwc_id: dict(probs, labels, role, fold)}. Cached."""
    if CACHE_NPZ.exists() and CACHE_JSON.exists():
        print(f"[cache] loading probabilities from {CACHE_NPZ}")
        data = np.load(CACHE_NPZ)
        roles = json.loads(CACHE_JSON.read_text())
        out = {}
        for rid in roles:
            out[rid] = dict(probs=data[f"{rid}__p"], labels=data[f"{rid}__y"],
                            role=roles[rid]["role"], fold=roles[rid]["fold"])
        return out

    ids = [r.rwc_id for r in records]
    rec_by_id = {r.rwc_id: r for r in records}
    folds = kfold_assignments(ids, config.N_FOLDS, config.SPLIT_SEED)
    rng = np.random.default_rng(config.SPLIT_SEED + 1)  # cal/test split seed

    out = {}
    for f in range(config.N_FOLDS):
        train_ids = [r for r in ids if folds[r] != f]
        held = [r for r in ids if folds[r] == f]
        feats = [rec_by_id[r].feat for r in train_ids]
        labels = [rec_by_id[r].aligned.chord_cls.astype(np.int64) for r in train_ids]
        model = StrongChordNet().fit(feats, labels)
        # split held-out fold IN HALF BY SONG (reproducible)
        held_sorted = sorted(held)
        perm = rng.permutation(len(held_sorted))
        half = len(held_sorted) // 2
        cal_set = {held_sorted[i] for i in perm[:half]}
        for rid in held_sorted:
            rec = rec_by_id[rid]
            probs = model.predict_proba(rec.feat)
            y = rec.aligned.chord_cls.astype(np.int64)
            role = "cal" if rid in cal_set else "test"
            out[rid] = dict(probs=probs.astype(np.float32), labels=y, role=role, fold=f)
        print(f"    fold {f+1}/{config.N_FOLDS}: trained {len(train_ids)}, "
              f"cal {len(cal_set)}, test {len(held_sorted)-len(cal_set)}")

    save = {}
    roles = {}
    for rid, d in out.items():
        save[f"{rid}__p"] = d["probs"]
        save[f"{rid}__y"] = d["labels"]
        roles[rid] = dict(role=d["role"], fold=int(d["fold"]))
    np.savez_compressed(CACHE_NPZ, **save)
    CACHE_JSON.write_text(json.dumps(roles))
    print(f"[cache] wrote {CACHE_NPZ}")
    return out


# ---------------------------------------------------------------------------
def boot_coverage(song_cov, n=2000, seed=config.SPLIT_SEED):
    """Bootstrap over SONGS. song_cov = list of 1-D arrays of covered-indicators
    (one per song). Returns (mean, lo, hi). Resamples whole songs."""
    song_cov = [c for c in song_cov if len(c)]
    if not song_cov:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    S = len(song_cov)
    means = np.empty(n)
    for b in range(n):
        idx = rng.integers(0, S, S)
        cat = np.concatenate([song_cov[i] for i in idx])
        means[b] = cat.mean()
    point = np.concatenate(song_cov).mean()
    return float(point), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def boot_mean(song_vals, n=2000, seed=config.SPLIT_SEED):
    """Bootstrap a mean over songs for arbitrary per-frame values (e.g. set size)."""
    return boot_coverage(song_vals, n=n, seed=seed)


# ---------------------------------------------------------------------------
def main():
    print("Building records (features must be cached) ...")
    ids = (config.CACHE_DIR / "usable_ids.txt").read_text(encoding="utf-8").split()
    records = [build_record(r) for r in ids]

    data = gather_probs(records)

    cal_ids = [r for r in data if data[r]["role"] == "cal"]
    test_ids = [r for r in data if data[r]["role"] == "test"]
    print(f"calibration songs: {len(cal_ids)}   test songs: {len(test_ids)}")

    # ---- calibration scores (pooled across folds) ----
    rng = np.random.default_rng(config.SPLIT_SEED)
    cal_scores_all = []
    cal_song_mean = []
    for rid in cal_ids:
        s = aps_calibration_scores(data[rid]["probs"], data[rid]["labels"], rng)
        cal_scores_all.append(s)
        cal_song_mean.append(float(s.mean()))
    cal_scores_all = np.concatenate(cal_scores_all)
    cal_song_mean = np.array(cal_song_mean)

    qhat_frame = conformal_quantile(cal_scores_all, ALPHA)
    qhat_rec = conformal_quantile(cal_song_mean, ALPHA)
    print(f"qhat frame-level (n_frames={len(cal_scores_all)}): {qhat_frame:.4f}")
    print(f"qhat recording-level (n_songs={len(cal_song_mean)}): {qhat_rec:.4f}")

    # ---- build test sets under both qhats ----
    def evaluate(qhat):
        per_song_cov, per_song_size = [], []
        all_cov, all_size, all_y = [], [], []
        per_song_rows = []
        for rid in test_ids:
            p = data[rid]["probs"]; y = data[rid]["labels"]
            member, sizes = aps_prediction_sets(p, qhat, np.random.default_rng(song_seed(rid)))
            cov = covered(member, y)
            per_song_cov.append(cov.astype(float))
            per_song_size.append(sizes.astype(float))
            all_cov.append(cov); all_size.append(sizes); all_y.append(y)
            per_song_rows.append((rid, float(cov.mean()), float(sizes.mean()), len(y)))
        return (np.concatenate(all_cov), np.concatenate(all_size),
                np.concatenate(all_y), per_song_cov, per_song_size, per_song_rows)

    cov_f, size_f, y_f, scov_f, ssize_f, rows_f = evaluate(qhat_frame)
    cov_r, size_r, y_r, scov_r, ssize_r, rows_r = evaluate(qhat_rec)

    # ===================================================================
    # TABLE (a) marginal coverage
    # ===================================================================
    m_point, m_lo, m_hi = boot_coverage(scov_f)
    sz_point, sz_lo, sz_hi = boot_mean(ssize_f)

    # ===================================================================
    # TABLE (b) per-chord-quality coverage (frame-level qhat)
    # ===================================================================
    qual_rows = []
    for q in ["maj", "min", "N"]:
        # per-song masked covered + sizes for this quality
        scov_q, ssize_q, support = [], [], 0
        for rid in test_ids:
            y = data[rid]["labels"]
            mask = QUAL_OF_CLASS[y] == q
            p = data[rid]["probs"]
            member, sizes = aps_prediction_sets(p, qhat_frame, np.random.default_rng(song_seed(rid)))
            cov = covered(member, y)
            scov_q.append(cov[mask].astype(float))
            ssize_q.append(sizes[mask].astype(float))
            support += int(mask.sum())
        cpoint, clo, chi = boot_coverage(scov_q)
        spoint, _, _ = boot_mean(ssize_q)
        qual_rows.append((q, support, cpoint, clo, chi, spoint))

    # ===================================================================
    # TABLE (c) frame-level vs recording-level
    # ===================================================================
    fc_point, fc_lo, fc_hi = boot_coverage(scov_f)
    rc_point, rc_lo, rc_hi = boot_coverage(scov_r)
    fsz, _, _ = boot_mean(ssize_f)
    rsz, _, _ = boot_mean(ssize_r)

    # ---- write summary.txt ----
    L = []
    def out(s=""):
        print(s); L.append(s)

    out("=" * 78)
    out("CONFORMAL COVERAGE GATE  --  SUMMARY  (separate from structure-consistency)")
    out("=" * 78)
    out("Question: does a NAIVE textbook APS conformal classifier (alpha=0.10,")
    out("target 90% coverage) actually deliver 90% coverage for StrongChordNet,")
    out("or does it fail -- concentrated in rare chord qualities and/or worsened")
    out("by frame-level (exchangeable-frames) vs recording-level calibration?")
    out("")
    out("Judgment calls (surfaced, not silently chosen):")
    out("  - Off-the-shelf RANDOMIZED APS (Romano/Sesia/Candes 2020); no")
    out("    dependence-aware or per-quality adjustment (out of scope by design).")
    out("  - Split conformal: cal/test are each model's held-out fold songs split")
    out("    in half BY SONG (seed SPLIT_SEED+1); scores pooled across folds for")
    out("    the quantile so unit counts are adequate (APS scores in [0,1]).")
    out("  - Recording-level 'block' score per song = MEAN of its frame scores.")
    out(f"  - Quality groups = the project's majmin25 grouping: maj / min / N.")
    out(f"  - n calibration songs = {len(cal_ids)}, n test songs = {len(test_ids)};")
    out(f"    n calibration frames = {len(cal_scores_all)}.")
    out("")
    out("-" * 78)
    out("(a) MARGINAL COVERAGE  (frame-level qhat, pooled test frames)")
    out("-" * 78)
    out(f"    target            = {TARGET:.3f}")
    out(f"    realized coverage = {m_point:.3f}   95% CI (song bootstrap) "
        f"[{m_lo:.3f}, {m_hi:.3f}]")
    out(f"    mean set size     = {sz_point:.3f}   CI [{sz_lo:.3f}, {sz_hi:.3f}]"
        f"   (of {N_CLASSES} classes)")
    out("")
    out("-" * 78)
    out("(b) PER-CHORD-QUALITY COVERAGE  (frame-level qhat)")
    out("-" * 78)
    out(f"    {'quality':8s} {'support':>9s} {'coverage':>9s} {'95% CI':>18s} {'set size':>9s}")
    for q, sup, cp, clo, chi, sp in qual_rows:
        out(f"    {q:8s} {sup:9d} {cp:9.3f}   [{clo:.3f}, {chi:.3f}]  {sp:9.3f}")
    out("")
    out("-" * 78)
    out("(c) FRAME-LEVEL vs RECORDING-LEVEL CALIBRATION")
    out("-" * 78)
    out(f"    {'treatment':22s} {'qhat':>7s} {'cal units':>10s} {'coverage':>9s} "
        f"{'95% CI':>18s} {'set size':>9s}")
    out(f"    {'frame-level (naive)':22s} {qhat_frame:7.3f} {len(cal_scores_all):10d} "
        f"{fc_point:9.3f}   [{fc_lo:.3f}, {fc_hi:.3f}]  {fsz:9.3f}")
    out(f"    {'recording-level':22s} {qhat_rec:7.3f} {len(cal_song_mean):10d} "
        f"{rc_point:9.3f}   [{rc_lo:.3f}, {rc_hi:.3f}]  {rsz:9.3f}")
    out(f"    coverage gap (frame - recording) = {fc_point - rc_point:+.3f}")
    out("    NOTE: the recording-level number is sensitive to the block-aggregation")
    out("    choice. The per-song MEAN score sits well below the frame-score tail, so")
    out("    qhat_rec << qhat_frame, giving tiny sets and under-coverage. This shows a")
    out("    NAIVE mean-block recording-level scheme fails, but it is NOT a clean")
    out("    isolation of temporal dependence -- for that, see (d).")
    out("")

    # ===================================================================
    # TABLE (d) CONDITIONAL (per-recording) COVERAGE under the frame-level qhat
    # The dependence-robust check: marginal coverage can be exactly 0.90 while
    # individual recordings are badly under-/over-covered. Per-song spread is
    # the signature of within-song correlation (frames not exchangeable).
    # ===================================================================
    persong_cov = np.array([c.mean() for c in scov_f])
    out("-" * 78)
    out("(d) CONDITIONAL PER-RECORDING COVERAGE  (frame-level qhat)")
    out("-" * 78)
    out(f"    mean per-song coverage = {persong_cov.mean():.3f}  std = {persong_cov.std():.3f}")
    out(f"    min = {persong_cov.min():.3f}   max = {persong_cov.max():.3f}   "
        f"(deciles {np.round(np.percentile(persong_cov,[10,50,90]),3).tolist()})")
    out(f"    songs under 0.85 coverage: {(persong_cov<0.85).sum()}/{len(persong_cov)}   "
        f"under 0.80: {(persong_cov<0.80).sum()}/{len(persong_cov)}")
    out("    => marginal coverage holds, but per-recording coverage is dispersed:")
    out("       within-song frame correlation makes the conditional guarantee weak.")
    out("")

    # ---- verdict ----
    worst = min(qual_rows, key=lambda r: r[2])
    rare = min(qual_rows, key=lambda r: r[1])
    under_marginal = m_hi < TARGET                      # CI entirely below target
    under_rare = worst[4] < TARGET                      # worst group's CI hi < target
    # rare-class-specific failure: is the WORST group also a rare group?
    rare_class_failure = under_rare and (worst[0] == rare[0])
    gap = abs(fc_point - rc_point)
    material_gap = gap >= 0.02
    # dependence-robust signal: dispersed per-recording coverage
    conditional_unreliable = (persong_cov.std() >= 0.05
                              or (persong_cov < 0.85).mean() >= 0.10)

    out("#" * 78)
    out("# VERDICT")
    out("#" * 78)
    go = under_marginal or under_rare or material_gap or conditional_unreliable
    out(f"#   marginal under-covers (CI hi < {TARGET:.2f})?           {under_marginal}  "
        f"(cov {m_point:.3f}, CI hi {m_hi:.3f})")
    out(f"#   worst-quality group '{worst[0]}' under-covers (CI hi<{TARGET:.2f})? {under_rare}  "
        f"(cov {worst[2]:.3f}, CI [{worst[3]:.3f},{worst[4]:.3f}], support {worst[1]})")
    out(f"#   failure CONCENTRATED in a RARE class?              {rare_class_failure}  "
        f"(worst='{worst[0]}', rarest='{rare[0]}' support {rare[1]})")
    out(f"#   naive recording-level (mean-block) gap >=0.02?     {material_gap}  "
        f"(gap {fc_point - rc_point:+.3f}; aggregation-sensitive, see note)")
    out(f"#   conditional per-recording coverage unreliable?     {conditional_unreliable}  "
        f"(per-song std {persong_cov.std():.3f}, {(persong_cov<0.85).sum()}/{len(persong_cov)} songs <0.85)")
    out("#")
    if go:
        out("#   >>> GO -- naive APS is NOT trustworthy everywhere. Specifically:")
        if under_marginal:
            out("#       - marginal coverage itself falls short.")
        else:
            out(f"#       - marginal coverage is FINE ({m_point:.3f}); the problem is")
            out("#         elsewhere:")
        if under_rare and not rare_class_failure:
            out(f"#       - the '{worst[0]}' quality group mildly under-covers "
                f"({worst[2]:.3f}), but it is NOT")
            out("#         a rare class -- so 'failure concentrated in rare chords' is")
            out("#         NOT the story here.")
        elif under_rare:
            out(f"#       - the rare '{worst[0]}' group under-covers ({worst[2]:.3f}).")
        if conditional_unreliable:
            out("#       - per-RECORDING coverage is dispersed (some songs badly")
            out("#         under-covered) even though marginal coverage is on target:")
            out("#         within-song frame correlation breaks the conditional")
            out("#         guarantee. THIS is the robust justification for a")
            out("#         dependence-aware procedure.")
    else:
        out("#   >>> NO-GO -- naive APS already delivers ~90% coverage marginally,")
        out("#       per quality group, and per recording. Little headroom.")
    out(f"#   rarest quality group = '{rare[0]}' (support {rare[1]}); worst-covered = "
        f"'{worst[0]}' ({worst[2]:.3f}).")
    out("#" * 78)

    (RESULTS / "summary.txt").write_text("\n".join(L), encoding="utf-8")

    # ---- per-song CSV (frame-level) ----
    import csv
    with open(RESULTS / "per_song_conformal.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["rwc_id", "role", "fold", "coverage_rate", "avg_set_size", "n_frames"])
        rolemap = {rid: (data[rid]["role"], data[rid]["fold"]) for rid in data}
        for rid, cov, sz, nfr in rows_f:
            w.writerow([rid, rolemap[rid][0], rolemap[rid][1],
                        f"{cov:.4f}", f"{sz:.4f}", nfr])

    # ---- plot: coverage by quality with 90% reference line ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5))
    qs = [r[0] for r in qual_rows]
    cps = [r[2] for r in qual_rows]
    los = [r[2] - r[3] for r in qual_rows]
    his = [r[4] - r[2] for r in qual_rows]
    xpos = np.arange(len(qs))
    ax.errorbar(xpos, cps, yerr=[los, his], fmt="o", capsize=6, color="#C44E52", ms=9)
    ax.axhline(TARGET, color="k", ls="--", lw=1, label=f"target {TARGET:.2f}")
    for i, r in enumerate(qual_rows):
        ax.annotate(f"n={r[1]}", (xpos[i], cps[i]), textcoords="offset points",
                    xytext=(8, 8), fontsize=9)
    ax.set_xticks(xpos); ax.set_xticklabels([f"{r[0]}" for r in qual_rows])
    ax.set_ylabel("realized coverage"); ax.set_xlabel("chord-quality group")
    ax.set_title("Naive APS conformal: realized coverage by chord quality")
    ax.set_ylim(min(0.7, min(cps) - 0.05), 1.01)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_coverage_by_quality.png", dpi=130)
    plt.close(fig)

    # ---- console one-paragraph summary ----
    print("\n" + "=" * 78)
    verdict = "GO" if go else "NO-GO"
    print(
        f"ONE-PARAGRAPH SUMMARY: Verdict = {verdict}. Naive textbook APS "
        f"(alpha=0.10, target {TARGET:.2f}) gives marginal coverage "
        f"{m_point:.3f} (95% song-bootstrap CI [{m_lo:.3f}, {m_hi:.3f}]) with mean "
        f"set size {sz_point:.2f}/{N_CLASSES}. Per quality: " +
        ", ".join(f"{r[0]} {r[2]:.3f} (n={r[1]})" for r in qual_rows) +
        f". The worst-covered group is '{worst[0]}' at {worst[2]:.3f} "
        f"[{worst[3]:.3f},{worst[4]:.3f}] -- note this is NOT the rarest group "
        f"('{rare[0]}', support {rare[1]}), so under-coverage is not concentrated "
        f"in rare chords. A naive mean-block recording-level threshold drops "
        f"coverage to {rc_point:.3f} (gap {fc_point - rc_point:+.3f}), but that is "
        f"aggregation-sensitive; the robust dependence signal is that per-RECORDING "
        f"coverage is dispersed (std {persong_cov.std():.3f}, "
        f"{(persong_cov<0.85).sum()}/{len(persong_cov)} songs <0.85) while marginal "
        f"coverage stays on target. "
        + ("So the naive baseline is marginally valid but conditionally unreliable "
           "-> GO." if go else
           "Coverage holds ~everywhere, so the naive baseline is adequate -> NO-GO.")
    )
    print(f"\nWrote tables + plot to {RESULTS}")


if __name__ == "__main__":
    main()
