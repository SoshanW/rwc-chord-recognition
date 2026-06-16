"""Regenerate strong-model out-of-fold predictions and cache them per song.

Reuses the EXISTING pipeline unchanged: same cached features, same vocab, same
song-level k-fold splits (fold assignment seed = config.SPLIT_SEED), same
StrongChordNet. The only knob added is an explicit torch/numpy weight-init seed
so check #5 (seed robustness) can vary it while holding the splits fixed.

Frame-level predictions are NOT cached by the original pipeline (only per-song
metrics are), so the robustness checks need this.

Usage:
    python verification/gen_preds.py <seed>
Writes verification/cache/preds_seed<seed>.npz  (one array per rwc_id).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

import config
from src.data.build import build_record
from src.models.classifiers import StrongChordNet

VDIR = Path(__file__).resolve().parent
CACHE = VDIR / "cache"
CACHE.mkdir(exist_ok=True)


def kfold_assignments(ids, k, seed):
    rng = np.random.default_rng(seed)
    order = np.array(ids)
    rng.shuffle(order)
    return {rid: i % k for i, rid in enumerate(order)}


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else config.SPLIT_SEED
    print(f"[gen_preds] seed={seed}  (splits held fixed at SPLIT_SEED={config.SPLIT_SEED})")

    ids_file = config.CACHE_DIR / "usable_ids.txt"
    ids = ids_file.read_text(encoding="utf-8").split()
    records = [build_record(r) for r in ids]
    rec_by_id = {r.rwc_id: r for r in records}

    # splits are unchanged: always config.SPLIT_SEED
    folds = kfold_assignments(ids, config.N_FOLDS, config.SPLIT_SEED)

    preds = {}
    for f in range(config.N_FOLDS):
        # weight init / batch-shuffle seed varies with `seed`, per fold
        torch.manual_seed(seed * 100 + f)
        torch.cuda.manual_seed_all(seed * 100 + f)
        train_ids = [r for r in ids if folds[r] != f]
        test_ids = [r for r in ids if folds[r] == f]
        feats = [rec_by_id[r].feat for r in train_ids]
        labels = [rec_by_id[r].aligned.chord_cls.astype(np.int64) for r in train_ids]
        model = StrongChordNet().fit(feats, labels)
        for r in test_ids:
            preds[r] = model.predict(rec_by_id[r].feat).astype(np.int16)
        print(f"    fold {f+1}/{config.N_FOLDS}: trained {len(train_ids)}, predicted {len(test_ids)}")

    out = CACHE / f"preds_seed{seed}.npz"
    np.savez_compressed(out, **preds)
    print(f"[gen_preds] wrote {out} ({len(preds)} songs)")


if __name__ == "__main__":
    main()
