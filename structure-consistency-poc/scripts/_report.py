"""Render the deliverable: summary table (CSV + console), 3 plots, verdict."""
from pathlib import Path

import numpy as np

import config

# The strongest chord head is the one the gate is now read from. The previous
# (weaker) long-context model is kept for the side-by-side comparison.
LONG_CONTEXT = "strong_chord_net"
PREV_LONG_CONTEXT = "temporal_transformer"


def _fmt(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def write_outputs(all_diags, gates):
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rdir = config.RESULTS_DIR

    # ---- per-song CSV ----
    with open(rdir / "per_song_diagnostics.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "rwc_id", "within_section_error",
                    "cross_repeat_inconsistency", "diff", "frame_accuracy",
                    "n_repeat_groups", "n_repeat_pairs"])
        for name, diags in all_diags.items():
            for d in diags:
                diff = (None if d.within_section_error is None
                        or d.cross_repeat_inconsistency is None
                        else d.cross_repeat_inconsistency - d.within_section_error)
                w.writerow([name, d.rwc_id, _fmt(d.within_section_error),
                            _fmt(d.cross_repeat_inconsistency), _fmt(diff),
                            _fmt(d.frame_accuracy), d.n_repeat_groups,
                            d.n_repeat_pairs])

    # ---- summary table ----
    lines = []
    def out(s=""):
        print(s)
        lines.append(s)

    out("=" * 78)
    out("STRUCTURE-CONSISTENCY DIAGNOSTIC  --  SUMMARY")
    out("=" * 78)
    out("Question: does a strong chord model label repeated sections of the")
    out("same song inconsistently, beyond its ordinary local label churn?")
    out("")
    out(f"{'model':24s} {'frame_acc':>9s} {'within':>8s} {'cross':>8s} "
        f"{'diff':>7s} {'95% CI(diff)':>18s} {'verdict':>7s}")
    out("-" * 78)
    for name, g in gates.items():
        verdict = "FLOOR" if name == "oracle_groundtruth" else g.literal_verdict
        out(f"{name:24s} {g.mean_accuracy:9.3f} {g.mean_within:8.3f} "
            f"{g.mean_cross:8.3f} {g.mean_diff:7.3f} "
            f"[{g.ci_low:+.3f},{g.ci_high:+.3f}]".rjust(0).ljust(0)
            + f"  {verdict:>7s}")
    out("-" * 78)
    out(f"n usable songs: {gates[LONG_CONTEXT].n_songs}")
    out("oracle_groundtruth = metric floor: TRUE chords assigned to frames.")
    out("  Its cross-repeat value = genuine harmonic differences between")
    out("  repeats + normalized-time alignment slack (no model error).")
    out("'within' = consecutive-frame predicted-chord disagreement inside a "
        "section.")
    out("'cross'  = matched-position predicted-chord disagreement across "
        "repeats of")
    out("           the same section (normalized-time alignment).")
    out("")

    # ---- verdict (read from the long-context model) ----
    g = gates[LONG_CONTEXT]
    o = gates["oracle_groundtruth"]
    out("#" * 78)
    out(f"# GATE (long-context model '{LONG_CONTEXT}', "
        f"frame acc {g.mean_accuracy:.3f})")
    out("#" * 78)
    out("# (1) LITERAL criterion (task's stated rule): cross vs within")
    out(f"#     within = {g.mean_within:.3f}   cross = {g.mean_cross:.3f}   "
        f"diff = {g.mean_diff:+.3f}  CI[{g.ci_low:+.3f},{g.ci_high:+.3f}]")
    out(f"#     -> {g.literal_verdict}: cross-repeat inconsistency is "
        f"{'clearly higher' if g.literal_verdict=='GO' else 'NOT clearly higher'}.")
    out("#")
    out("# (2) METRIC FLOOR (same metric on TRUE chords): the metric yields")
    out(f"#     cross>within even for perfect labels: within={o.mean_within:.3f} "
        f"cross={o.mean_cross:.3f} gap={o.mean_diff:+.3f}.")
    out("#     (adjacent frames are 100 ms apart => trivially stable; matched")
    out("#      cross-repeat positions are seconds apart + alignment slack.)")
    out("#")
    out("# (3) FLOOR-CORRECTED signals (the decision-relevant view):")
    out(f"#     reducible cross-repeat error above floor (cross-oracle_cross)")
    out(f"#       = {g.excess_cross:+.3f}  "
        f"CI[{g.excess_cross_ci[0]:+.3f},{g.excess_cross_ci[1]:+.3f}]")
    out(f"#     does the MODEL widen the cross-vs-within gap beyond the floor?")
    out(f"#       model_gap - oracle_gap = {g.gap_vs_floor:+.3f}  "
        f"CI[{g.gap_vs_floor_ci[0]:+.3f},{g.gap_vs_floor_ci[1]:+.3f}]")
    out("#")

    headroom = g.excess_cross_ci[0] > config.GATE_MARGIN
    disproportionate = g.gap_vs_floor_ci[0] > config.GATE_MARGIN
    out("#   >>> VERDICT:")
    if headroom and disproportionate:
        out("#   GO -- the model is disproportionately inconsistent at repeats")
        out("#         AND carries substantial reducible cross-repeat error.")
    elif headroom and not disproportionate:
        out("#   GO (qualified) -- there is substantial REDUCIBLE cross-repeat")
        out(f"#         error above the floor ({g.excess_cross:+.3f}) that a")
        out("#         consistency mechanism could target, SO the project has")
        out("#         headroom. CAVEAT: the model is not *disproportionately*")
        out("#         worse at repeats than its general local churn once the")
        out(f"#         metric floor is removed (gap vs floor {g.gap_vs_floor:+.3f}).")
        out("#         The literal cross>within result is inflated by the metric")
        out("#         geometry; the real case rests on the above-floor headroom.")
    else:
        out("#   NO-GO -- once the metric's intrinsic floor is removed, the")
        out("#         strong model is about as consistent across repeats as")
        out("#         the labels themselves allow; little reducible headroom.")
    out("#" * 78)

    # ---- cross-model comparison: did the key finding change? ----
    if PREV_LONG_CONTEXT in gates:
        prev = gates[PREV_LONG_CONTEXT]
        out("")
        out("=" * 78)
        out("DID THE KEY FINDING CHANGE?  (weaker vs stronger long-context model)")
        out("=" * 78)
        out(f"{'model':22s} {'acc':>6s} {'within':>7s} {'cross':>7s} "
            f"{'gap':>7s} {'gap_vs_floor':>22s}")
        out("-" * 78)
        for tag, gg in [("prev " + PREV_LONG_CONTEXT, prev),
                        ("new  " + LONG_CONTEXT, g)]:
            out(f"{tag:22s} {gg.mean_accuracy:6.3f} {gg.mean_within:7.3f} "
                f"{gg.mean_cross:7.3f} {gg.mean_diff:+7.3f} "
                f"{gg.gap_vs_floor:+.3f} "
                f"CI[{gg.gap_vs_floor_ci[0]:+.3f},{gg.gap_vs_floor_ci[1]:+.3f}]")
        out("-" * 78)
        out("gap_vs_floor = (model cross-within gap) - (ground-truth cross-within")
        out("  gap). >0 (CI above 0) => the model is repeat-SPECIFICALLY worse,")
        out("  i.e. inconsistent at repeats beyond the metric's intrinsic floor.")
        prev_specific = prev.gap_vs_floor_ci[0] > config.GATE_MARGIN
        new_specific = g.gap_vs_floor_ci[0] > config.GATE_MARGIN
        out("")
        if not prev_specific and new_specific:
            out(">>> FINDING CHANGED: the stronger model IS now repeat-specifically")
            out("    worse (gap_vs_floor moved above 0). Repeats are a model-")
            out("    specific weak spot that the weaker model had hidden.")
        elif not prev_specific and not new_specific:
            out(">>> FINDING HELD: even at much higher accuracy the model is NOT")
            out("    repeat-specifically worse than its own local churn once the")
            out("    floor is removed. Higher accuracy did not expose a repeat-")
            out("    specific weakness.")
        else:
            out(">>> Both models show the same direction; see numbers above.")
        out("=" * 78)

    (rdir / "summary.txt").write_text("\n".join(lines), encoding="utf-8")

    # ---- plots ----
    _plot_bars(gates, rdir, plt)
    _plot_paired(all_diags[LONG_CONTEXT], rdir, plt)
    _plot_diff_hist(all_diags, rdir, plt)
    print(f"\nWrote tables + plots to {rdir}")


def _plot_bars(gates, rdir, plt):
    names = list(gates.keys())
    x = np.arange(len(names))
    within = [gates[n].mean_within for n in names]
    cross = [gates[n].mean_cross for n in names]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x - 0.2, within, 0.4, label="within-section error", color="#4C72B0")
    ax.bar(x + 0.2, cross, 0.4, label="cross-repeat inconsistency",
           color="#C44E52")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=10)
    ax.set_ylabel("disagreement rate")
    ax.set_title("Within-section error vs cross-repeat inconsistency")
    for xi, n in zip(x, names):
        if n == "oracle_groundtruth":
            continue
        ax.text(xi, max(within[list(names).index(n)],
                        cross[list(names).index(n)]) + 0.005,
                gates[n].literal_verdict, ha="center", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(rdir / "fig1_within_vs_cross.png", dpi=130)
    plt.close(fig)


def _plot_paired(diags, rdir, plt):
    pts = [(d.within_section_error, d.cross_repeat_inconsistency)
           for d in diags
           if d.within_section_error is not None
           and d.cross_repeat_inconsistency is not None]
    w = np.array([p[0] for p in pts])
    c = np.array([p[1] for p in pts])
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(w, c, s=22, alpha=0.7, color="#55A868")
    m = max(w.max(), c.max()) * 1.05
    ax.plot([0, m], [0, m], "k--", lw=1, label="equal (y=x)")
    ax.set_xlabel("within-section error (per song)")
    ax.set_ylabel("cross-repeat inconsistency (per song)")
    ax.set_title("Per-song: long-context model\n(points above line = "
                 "repeats labeled inconsistently)")
    ax.set_xlim(0, m); ax.set_ylim(0, m)
    ax.legend()
    fig.tight_layout()
    fig.savefig(rdir / "fig2_per_song_scatter.png", dpi=130)
    plt.close(fig)


def _plot_diff_hist(all_diags, rdir, plt):
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {"linear_probe": "#4C72B0", "temporal_transformer": "#C44E52",
              "oracle_groundtruth": "#888888"}
    for name, diags in all_diags.items():
        diffs = [d.cross_repeat_inconsistency - d.within_section_error
                 for d in diags
                 if d.within_section_error is not None
                 and d.cross_repeat_inconsistency is not None]
        ax.hist(diffs, bins=25, alpha=0.55, label=name,
                color=colors.get(name))
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("cross-repeat inconsistency  -  within-section error  (per song)")
    ax.set_ylabel("# songs")
    ax.set_title("Per-song gap (positive => repeats labeled inconsistently)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(rdir / "fig3_diff_histogram.png", dpi=130)
    plt.close(fig)
