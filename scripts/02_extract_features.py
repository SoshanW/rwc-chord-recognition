"""Extract & cache frozen MERT features for every usable song (once)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import config
from src.data import metadata as M
from src.features.mert import cached_features


def main():
    ids_file = config.CACHE_DIR / "usable_ids.txt"
    ids = ids_file.read_text(encoding="utf-8").split() if ids_file.exists() else []
    if not ids:
        from src.data.build import usability_report
        ids, _ = usability_report()

    print(f"Extracting MERT features for {len(ids)} songs -> {config.FEATURES_DIR}")
    for i, rid in enumerate(ids, 1):
        cache = config.FEATURES_DIR / f"{rid}.npz"
        if cache.exists():
            print(f"[{i:3d}/{len(ids)}] {rid}  (cached)")
            continue
        t0 = time.time()
        feat = cached_features(rid, M.audio_path_for(rid))
        print(f"[{i:3d}/{len(ids)}] {rid}  {feat.shape} "
              f"{feat.shape[0]/config.FRAME_RATE:.0f}s  {time.time()-t0:.1f}s")
    print("done.")


if __name__ == "__main__":
    main()
