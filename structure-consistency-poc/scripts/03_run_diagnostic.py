"""The diagnostic: out-of-fold predictions for both models, the two
consistency numbers per song, aggregation, GO/NO-GO gate, tables and plots.

Predictions are out-of-fold (song-level k-fold): every song is predicted by a
model that never trained on it, so no song is in train and test together.
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import config
from src.data.build import build_record
from src.models.classifiers import (LinearProbe, TemporalTransformer,
                                     StrongChordNet)
from src.diagnostic.metrics import diagnose_song, SongDiag
from src.diagnostic.gate import compute_gate

MODELS = {"linear_probe": LinearProbe,
          "temporal_transformer": TemporalTransformer,
          "strong_chord_net": StrongChordNet}


def kfold_assignments(ids, k, seed):
    rng = np.random.default_rng(seed)
    order = np.array(ids)
    rng.shuffle(order)
    folds = {rid: i % k for i, rid in enumerate(order)}
    return folds


def oof_predictions(records, model_cls):
    """Return {rwc_id: pred[T]} via song-level k-fold."""
    ids = [r.rwc_id for r in records]
    folds = kfold_assignments(ids, config.N_FOLDS, config.SPLIT_SEED)
    rec_by_id = {r.rwc_id: r for r in records}
    preds = {}
    for f in range(config.N_FOLDS):
        train_ids = [r for r in ids if folds[r] != f]
        test_ids = [r for r in ids if folds[r] == f]
        feats = [rec_by_id[r].feat for r in train_ids]
        labels = [rec_by_id[r].aligned.chord_cls.astype(np.int64) for r in train_ids]
        model = model_cls().fit(feats, labels)
        for r in test_ids:
            preds[r] = model.predict(rec_by_id[r].feat)
        print(f"    fold {f+1}/{config.N_FOLDS}: trained on {len(train_ids)}, "
              f"predicted {len(test_ids)}")
    return preds


def main():
    ids_file = config.CACHE_DIR / "usable_ids.txt"
    ids = ids_file.read_text(encoding="utf-8").split()
    print(f"Building records for {len(ids)} songs (features must be cached) ...")
    records = [build_record(r) for r in ids]

    all_diags = {}

    # Ground-truth oracle: assign each frame its TRUE chord. This is the floor
    # the metric itself imposes -- it captures genuine harmonic differences
    # between repeats plus any normalized-time alignment slack, with zero model
    # error. The GO signal must come from the model exceeding this floor.
    print("\n=== oracle (ground-truth chords): floor for the metric ===")
    all_diags["oracle_groundtruth"] = [
        diagnose_song(r.aligned, r.aligned.chord_cls.astype(np.int16))
        for r in records]

    for name, cls in MODELS.items():
        print(f"\n=== {name}: out-of-fold predictions ===")
        preds = oof_predictions(records, cls)
        diags = [diagnose_song(r.aligned, preds[r.rwc_id]) for r in records]
        all_diags[name] = diags

    # ---- aggregate + gate (models corrected against the ground-truth floor) ----
    oracle = all_diags["oracle_groundtruth"]
    gates = {}
    for name, diags in all_diags.items():
        gates[name] = compute_gate(name, diags,
                                   oracle=None if name == "oracle_groundtruth"
                                   else oracle)

    # ---- write outputs ----
    from scripts._report import write_outputs
    write_outputs(all_diags, gates)


if __name__ == "__main__":
    main()
