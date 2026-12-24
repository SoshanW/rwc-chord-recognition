# Verification pass — attacking the "repeat-specific inconsistency" finding

**Finding under test:** with the strong chord model, repeated sections are
inconsistent beyond the metric's intrinsic floor (gap-vs-floor = +0.056,
CI [+0.040, +0.072]), *i.e. the model has a repeat-specific weakness.*

Reused unchanged: cached MERT features, 25-class vocab, song-level 5-fold
splits (seed 1337), oracle/ground-truth floor control. Strong-model OOF
predictions were regenerated (not previously cached) and verified to reproduce
the headline: **gap_vs_floor = +0.056, CI [+0.041, +0.072]** (seed 1337).

---

## Check 1 — Eyeball audit (top-5 contributors to gap_vs_floor)
Top-5 (seed 1337): P031, P030, P050, P075, P061. (Seed 2024 top-5 shares 4:
P075, P031, P030, P061, P015 — stable offenders.)

Per-case ("coincide" = % of model-disagreeing positions where GT also disagrees):
- **P031 'verse C' (2 inst): REAL.** GT is a clean D:maj↔A:maj loop in both
  instances (same material); model emits different garbage per instance.
  coincide=2%, not shift-fixable → genuine model flip-flop (model is also just
  weak on this section: within=0.21).
- **P030 'chorus A' (6 inst): MOSTLY REAL, partly artifact.** GT material
  actually changes partway (early choruses G:min, later C:maj at the same slot).
  coincide=29% → ~29% is genuine harmonic variation, ~71% genuine model flip.
- **P050 'pre-chorus' (4 inst): MOSTLY ARTIFACT.** Instances are 1.0s/1.1s vs
  3.2s/2.1s with different content (short = bare "G:maj", long = full C–Dm–F–G).
  Not the same material; the model is *correct* on the short ones. Cross-repeat
  inconsistency here is largely non-equivalent-segment grouping.
- **P075 'pre-chorus' (2 inst): REAL but fragile.** 1-second micro-sections
  (11–12 frames). Model nails one (G:min), blows the other. coincide=6% →
  genuine flip, but a single error dominates a normalized 64-pt comparison.
- **P061 'chorus A' (3 inst): REAL.** GT consistent (B:min↔E:min) across all 3;
  model flips maj/min quality (E:maj vs E:min, B:maj vs B:min) differently per
  repeat. coincide=1% → genuine, dominated by maj/min instability.

**Tally:** ~3.5/5 genuine model flip-flops, ~1.5/5 artifact (P050 non-equivalent
grouping; part of P030). Two of five top contributors are 1–3 s "pre-chorus"
micro-sections — the metric over-weights very short / non-length-matched
segments. **Conclusion: the gap is mostly real model behavior, not a pure
artifact** — but it says nothing about repeat-*specificity* (see Check 4).

## Check 2 — Alignment sensitivity: PASS (not fragile)
gap_vs_floor across alignment choices (seed 1337):

| alignment | gvf | 95% CI |
|---|---|---|
| NN L=16 | +0.055 | [+0.038,+0.073] |
| NN L=32 | +0.056 | [+0.041,+0.072] |
| NN L=64 (orig) | +0.056 | [+0.041,+0.072] |
| NN L=128 | +0.057 | [+0.042,+0.073] |
| NN L=256 | +0.057 | [+0.042,+0.073] |
| modal-bin L=64 | +0.055 | [+0.040,+0.071] |
| modal-bin L=32 | +0.054 | [+0.038,+0.070] |

Stays +0.054…+0.057 everywhere. The metric is **not** alignment-fragile.

## Check 3 — Floor estimation: PASS (survives per-song flooring)
- per-song paired (original): +0.056 [+0.041,+0.072]
- pooled constant floor (subtract mean oracle_gap=0.128): +0.056 [+0.029,+0.085]
  (same point estimate by linearity; wider CI, still entirely > 0)
- median per-song gvf = +0.042 (> GATE_MARGIN 0.02; mean is right-skewed by a
  few big contributors but median still clears the gate)
- sign test: **76/100** songs have model_gap > oracle_gap
- Wilcoxon signed-rank p = 5.3e-10

The floor is estimated fairly; the verdict survives per-song flooring.

## Check 4 — Repeat-specific vs distance/similarity-specific: **FAILS (key check)**
Distance-matched (as requested) appears to *support* specificity:
- EXCESS (model−oracle): repeat **+0.127** vs non-repeat **+0.040**
- per-song distance-matched (repeat−nonrepeat) = +0.061 [+0.044,+0.079]
- within-repeat excess does NOT grow with distance (Pearson r=−0.10), so the
  effect is **not** temporal-distance-driven.

**But that distance-matched comparison is a ceiling artifact.** Non-repeat pairs
have a high oracle floor (different sections → different chords), so their
EXCESS is compressed by the [0,1] ceiling — 10,535 of 13,226 non-repeat pairs
sit in the saturated 0.6–1.0 floor bin, dragging their mean excess to ~0.

Controlling for the oracle floor (compare pairs of *equal true harmonic
consistency*) **reverses the result** — confirmed on RAW model disagreement, so
it is not a definitional artifact of `excess = model − oracle`:

| oracle-floor | repeat raw model_dis | non-repeat raw model_dis |
|---|---|---|
| 0.0–0.1 | 0.205 | 0.506 |
| 0.1–0.2 | 0.234 | 0.370 |
| 0.2–0.3 | 0.301 | 0.408 |
| 0.3–0.4 | 0.396 | 0.516 |
| 0.4–0.6 | 0.578 | 0.651 |
| 0.6–1.0 | 0.856 | 0.845 (saturated) |

Low-floor only (oracle_dis<0.3, ceiling-free): repeat raw **0.221** vs
non-repeat raw **0.460**. **At every non-saturated similarity level the model is
MORE consistent on repeats than on non-repeat section pairs of equal true
consistency.** Repetition is the *easy* end of a general cross-segment
inconsistency, not a weak spot. (Reproduced on seed 2024: repeat 0.217 vs
non-repeat 0.437.)

## Check 5 — Seed robustness: PASS
Retrain strong head with a different init seed (splits held fixed):

| | seed 1337 | seed 2024 |
|---|---|---|
| gap_vs_floor | +0.056 [+0.041,+0.072] | +0.059 [+0.043,+0.076] |
| distance-matched rep−non | +0.061 | +0.064 |
| ceiling-control low-floor repeat raw | 0.221 | 0.217 |
| ceiling-control low-floor non-repeat raw | 0.460 | 0.437 |

Sign and size are stable; the headline number AND its overturning are both
seed-robust.

---

## Verdict (honest, unsoftened)
**The measurement survives; the interpretation fails.** The number
"+0.056 gap-vs-floor" is real and robust — it reproduces, is insensitive to
alignment choice (+0.054…+0.057), survives per-song flooring (median +0.042,
76/100 songs positive, p≈5e-10), holds across seeds (+0.056/+0.059), and the
eyeball audit shows the worst contributors are mostly genuine model flip-flops
(notably inconsistent maj/min quality across repeats), not metric artifacts —
though short "pre-chorus" micro-sections and a non-equivalent-segment grouping
do inflate it somewhat. **But the central claim — that this is a
repeat-SPECIFIC weakness — does NOT survive the key control (Check 4).** Once
the metric ceiling is removed by comparing pairs at equal ground-truth
consistency, the model is *more* consistent on repeated sections than on
non-repeated section pairs of equal true similarity, at every similarity level.
The positive gap-vs-floor reflects a *general* cross-segment / acoustic-variation
inconsistency (the model re-encodes separated, acoustically-varying segments
less consistently than adjacent frames), and repeats are the best-handled case
of it — not a model-specific weak spot. The "repeat-specific" label is the part
that breaks; the distance-matched evidence that seemed to defend it is a ceiling
artifact, and the effect does not even track distance (r≈−0.10).
