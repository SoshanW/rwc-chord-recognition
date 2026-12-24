# Structure-Consistency Diagnostic (RWC-P)

A **diagnostic, not a system**. It measures one thing: does a strong
chord-recognition model assign *inconsistent* chord labels to repeated sections
of the same song? The only output is a GO / NO-GO number with a summary table
and plots. No reconciliation / self-similarity / "fix" is built — that is out of
scope by design.

## Result (current run — stronger chord head)

| model | frame acc | within-section | cross-repeat | gap | gap-vs-floor (CI) |
|---|---|---|---|---|---|
| oracle (ground-truth chords) | 1.000 | 0.050 | 0.178 | +0.128 | *floor* |
| linear probe | 0.527 | 0.400 | 0.500 | +0.099 | — |
| temporal transformer (prev long-context) | 0.567 | 0.297 | 0.389 | +0.092 | **−0.036** [−0.050, −0.023] |
| **strong chord net (BiGRU+Transformer)** | **0.707** | **0.107** | **0.291** | **+0.184** | **+0.056** [+0.040, +0.072] |

**Verdict: GO — and the key finding CHANGED.** With the stronger model the
gate is no longer qualified:
- *Literal criterion*: cross-repeat (0.291) ≫ within-section (0.107),
  CI [+0.156, +0.212].
- *Floor-corrected (decision-relevant)*: **gap-vs-floor = +0.056**, CI
  [+0.040, +0.072] — **entirely above 0**. The model is now
  *repeat-specifically* worse: inconsistent at repeats **beyond** the metric's
  intrinsic floor.
- *Why it flipped*: as accuracy rose 0.567→0.707, within-section churn
  collapsed 0.297→0.107 (near the oracle's 0.050 — the strong model is locally
  stable), but cross-repeat inconsistency fell only 0.389→0.291. The weak
  model's high local noise had **masked** the repeat-specific weakness; the
  strong model exposes it. Reducible cross-repeat error above the floor is
  still substantial (+0.113, CI [+0.093, +0.133]).

The previous (weaker, 56.5%) run found gap-vs-floor ≈ −0.04 (not
repeat-specifically worse). That conclusion does **not** hold for a strong
model. See `results/summary.txt` for the full side-by-side.

## Layout

```
config.py                 paths, frame rate, vocab, model + gate settings
src/data/      metadata, chords (-> 25-class maj/min), structure, alignment, build
src/features/  frozen MERT-v1-95M extraction, cached to ./features/
src/models/    linear probe + temporal transformer + strong BiGRU/Transformer head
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
