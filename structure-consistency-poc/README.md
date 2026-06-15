# Structure-Consistency Diagnostic (RWC-P)

A **diagnostic, not a system**. It measures one thing: does a strong
chord-recognition model assign *inconsistent* chord labels to repeated sections
of the same song? The only output is a GO / NO-GO number with a summary table
and plots. No reconciliation / self-similarity / "fix" is built — that is out of
scope by design.

## Result (this run)

| model | frame acc | within-section | cross-repeat | literal |
|---|---|---|---|---|
| oracle (ground-truth chords) | 1.000 | 0.050 | 0.178 | *floor* |
| linear probe | 0.527 | 0.400 | 0.500 | GO |
| **temporal transformer (long-context)** | **0.565** | **0.294** | **0.384** | GO |

**Verdict: GO (qualified).** Read from the long-context model:
- *Literal criterion* (task's rule): cross-repeat inconsistency (0.384) is
  clearly higher than within-section error (0.294), CI [+0.067, +0.113].
- *But the metric has a floor*: on **ground-truth** chords the metric already
  gives cross (0.178) > within (0.050), because adjacent frames are 100 ms apart
  (trivially stable) while matched cross-repeat positions are seconds apart and
  carry normalized-time alignment slack + genuine harmonic variation.
- *Floor-corrected (decision-relevant)*: reducible cross-repeat error **above
  the floor = +0.206** (CI [+0.185, +0.226]) — substantial headroom a
  consistency mechanism could target ⇒ GO. **Caveat:** the model is *not
  disproportionately* worse at repeats than at its own local churn once the
  floor is removed (gap-vs-floor = −0.039). So the case rests on the
  above-floor headroom, not on a repeat-specific pathology.

## Layout

```
config.py                 paths, frame rate, vocab, model + gate settings
src/data/      metadata, chords (-> 25-class maj/min), structure, alignment, build
src/features/  frozen MERT-v1-95M extraction, cached to ./features/
src/models/    linear probe + long-context temporal transformer
src/diagnostic/ repeat metrics, GO/NO-GO gate (with ground-truth floor control)
scripts/       01_check_data, 02_extract_features, 03_run_diagnostic, _report
results/       summary.txt, per_song_diagnostics.csv, fig1-3 (the deliverable)
```

## Run

```bash
python -m venv .venv && ./.venv/Scripts/python -m pip install -r requirements.txt
./.venv/Scripts/python scripts/01_check_data.py        # usability report
./.venv/Scripts/python scripts/02_extract_features.py  # MERT features (cached once)
./.venv/Scripts/python scripts/03_run_diagnostic.py    # metrics + gate + plots
```

## Judgment calls (surfaced, not silently chosen)

- **Usable songs:** 100 / 100 — all have audio + chords + a structure file with
  ≥1 repeated section (mean 4.8 repeat groups, 12.8 repeat pairs per song).
- **Frame rate:** 10 Hz (100 ms hop); MERT's native 75 Hz features are
  mean-pooled onto this grid, time-anchored per chunk to avoid drift.
- **Chord vocabulary:** maj/min + N = 25 classes; all 445 surface labels reduce
  cleanly via Harte shorthand (no fall-through defaults).
- **"Same material":** identical structure-label string within a song. The RWC
  structure annotations carry repeat identity directly (e.g. "chorus A" recurs),
  so no similarity computation is needed.
- **Cross-repeat alignment:** normalized-time (linear) resample to 64 points,
  nearest-neighbour on the categorical predictions.
- **Split:** song-level 5-fold (out-of-fold predictions for every song; no song
  in train and test together).
- **Structure time unit:** centiseconds (10 ms), confirmed against durations.

## Out of scope (not built)

Reconciliation layer, learned self-similarity, confidence gating, any training of
a fix, web demo. The task ends at the GO / NO-GO number above.
