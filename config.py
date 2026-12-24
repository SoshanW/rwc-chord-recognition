"""Central configuration for the structure-consistency diagnostic.

This is a *diagnostic*, not a system. Every value here that encodes a
judgment call (frame rate, chord vocabulary, alignment) is surfaced in the
final report rather than buried.
"""
from __future__ import annotations

import os
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
AUDIO_DIR = DATASET / "audio"
CHORDS_DIR = DATASET / "chords"
STRUCTURE_DIR = DATASET / "structure"
METADATA_CSV = DATASET / "metadata.csv"

FEATURES_DIR = ROOT / "features"          # cached MERT features (.npz per song)
CACHE_DIR = ROOT / "cache"                # cached aligned frame labels / preds
RESULTS_DIR = ROOT / "results"            # tables + plots (the deliverable)

for _d in (FEATURES_DIR, CACHE_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Audio / feature grid
# ----------------------------------------------------------------------------
MERT_MODEL = "m-a-p/MERT-v1-95M"
MERT_SR = 24_000                # MERT expects 24 kHz mono
MERT_NATIVE_FPS = 75.0          # MERT-v1-95M emits ~75 frames / second

# Common analysis grid. JUDGMENT CALL (confirmed): 10 Hz / 100 ms hop.
FRAME_RATE = 10.0               # Hz
FRAME_HOP = 1.0 / FRAME_RATE    # seconds per frame

# Chunking for MERT inference (keeps GPU memory bounded on 8 GB).
MERT_CHUNK_SECONDS = 5.0

# Which MERT hidden-state layers to average into the cached feature. MERT has
# 13 hidden states (0 = CNN output, 1..12 = transformer layers). None => mean
# of all 13. A mid-layer subset is usually more chord-informative; chosen
# empirically (see scripts/_layer_probe diagnostic).
MERT_LAYERS = None

# ----------------------------------------------------------------------------
# Chord vocabulary. JUDGMENT CALL (confirmed): maj/min + N => 25 classes.
# Every surface chord is reduced to (root pitch-class, {maj|min}). Sevenths,
# sixths, sus, added/omitted tones and inversions are folded into the triad
# quality. Augmented/diminished/sus map by their third where defined, else N.
# ----------------------------------------------------------------------------
VOCAB_NAME = "majmin25"

# ----------------------------------------------------------------------------
# Modeling
# ----------------------------------------------------------------------------
SPLIT_SEED = 1337
N_FOLDS = 5                     # song-level k-fold => out-of-fold preds for all
DEVICE = "cuda" if os.environ.get("FORCE_CPU") != "1" else "cpu"

# Long-context temporal model
CTX_HIDDEN = 256
CTX_LAYERS = 3
CTX_HEADS = 4
CTX_EPOCHS = 12
CTX_LR = 3e-4
CTX_BATCH_SONGS = 8
CTX_MAX_LEN = 4096              # frames; songs are <= ~3000 frames at 10 Hz

# Stronger chord head (follow-up): deeper/wider BiGRU + Transformer over the
# same cached features, with regularisation + LR scheduling. Only the model
# changes; everything else in the diagnostic is held identical.
STRONG_HIDDEN = 384
STRONG_GRU_LAYERS = 2
STRONG_TF_LAYERS = 2
STRONG_HEADS = 6
STRONG_EPOCHS = 45
STRONG_LR = 6e-4
STRONG_WARMUP_EPOCHS = 4
STRONG_DROPOUT = 0.3
STRONG_WEIGHT_DECAY = 1e-2
STRONG_LABEL_SMOOTH = 0.1
STRONG_BATCH_SONGS = 8

# ----------------------------------------------------------------------------
# Diagnostic
# ----------------------------------------------------------------------------
# A repeat group = >=2 section instances sharing an identical structure label
# within one song. JUDGMENT CALL (not ambiguous in this dataset): "same
# material" == identical label string. Letter suffixes (chorus A vs chorus B)
# correctly separate distinct material.
MIN_SECTION_FRAMES = 5          # ignore micro-sections shorter than this
REPEAT_RESAMPLE_POINTS = 64     # normalized-time grid for cross-repeat compare
STRUCTURE_TIME_UNIT = 0.01      # structure files are in centiseconds (10 ms)

# Labels that are not real musical sections.
NON_SECTION_LABELS = {"nothing"}

# Gate: GO if cross-repeat inconsistency is *clearly* above within-section
# error for the long-context model. "Clearly" => the 95% bootstrap CI of the
# paired difference (cross - within) lies entirely above this margin.
GATE_MARGIN = 0.02              # absolute, in disagreement-rate units
