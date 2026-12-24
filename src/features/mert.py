"""Frozen MERT-v1-95M frame features, cached to ./features/.

Pipeline per song:
  1. load wav, downmix to mono, resample 44.1k -> 24k (MERT input rate);
  2. run MERT in fixed chunks (bounded GPU memory), collecting hidden states;
  3. average the 13 hidden-state layers -> 768-dim per 75 Hz frame;
  4. aggregate 75 Hz -> the 10 Hz analysis grid by mean-pooling time bins;
  5. cache as float16 .npz.

The model is frozen -- no fine-tuning. We only ever read features back.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import config

_MODEL = None
_PROCESSOR = None


def _lazy_load():
    global _MODEL, _PROCESSOR
    if _MODEL is not None:
        return
    import torch
    from transformers import AutoModel, Wav2Vec2FeatureExtractor

    _PROCESSOR = Wav2Vec2FeatureExtractor.from_pretrained(
        config.MERT_MODEL, trust_remote_code=True)
    model = AutoModel.from_pretrained(config.MERT_MODEL, trust_remote_code=True)
    model = model.to(config.DEVICE).eval()
    _MODEL = model


def _load_audio_24k(path: Path) -> np.ndarray:
    import librosa
    y, _ = librosa.load(str(path), sr=config.MERT_SR, mono=True)
    return y.astype(np.float32)


def _bin_by_time(times: np.ndarray, feats: np.ndarray, duration: float) -> np.ndarray:
    """Mean-pool time-stamped native frames into the 10 Hz analysis grid.

    Anchoring every frame to its true audio timestamp removes the cumulative
    drift that fixed-rate chunk concatenation would otherwise introduce."""
    n_out = int(np.floor(duration * config.FRAME_RATE))
    if n_out <= 0 or len(times) == 0:
        return np.zeros((0, feats.shape[1]), dtype=np.float32)
    bins = np.floor(times * config.FRAME_RATE).astype(int)
    keep = (bins >= 0) & (bins < n_out)
    bins, f = bins[keep], feats[keep]
    out = np.zeros((n_out, f.shape[1]), dtype=np.float32)
    counts = np.zeros(n_out, dtype=np.int64)
    np.add.at(out, bins, f)
    np.add.at(counts, bins, 1)
    # forward-fill any empty bins (rare; keeps the grid contiguous)
    empty = counts == 0
    counts[empty] = 1
    out = out / counts[:, None]
    if empty.any():
        idx = np.where(~empty)[0]
        if len(idx):
            fill = np.searchsorted(idx, np.arange(n_out), side="right") - 1
            fill = np.clip(fill, 0, len(idx) - 1)
            out[empty] = out[idx[fill]][empty]
    return out


def _select_layers(hidden_states):
    """Stack -> mean over the configured layers. hidden_states: tuple of
    [1, frames, 768]."""
    import torch
    if config.MERT_LAYERS is None:
        stack = torch.stack(hidden_states, dim=0)
    else:
        stack = torch.stack([hidden_states[i] for i in config.MERT_LAYERS], 0)
    return stack.mean(dim=0).squeeze(0)        # [frames, 768]


def extract_features(audio_path: Path) -> np.ndarray:
    """Return [T, 768] float32 at FRAME_RATE Hz (uncached).

    Each chunk's native frames are mapped to their true audio timestamps
    (linearly spanning the chunk's real time interval) before binning, so no
    drift accumulates across chunk boundaries."""
    import torch
    _lazy_load()
    y = _load_audio_24k(audio_path)
    duration = len(y) / config.MERT_SR

    chunk = int(config.MERT_CHUNK_SECONDS * config.MERT_SR)
    all_times = []
    all_feats = []
    with torch.no_grad():
        for start in range(0, len(y), chunk):
            seg = y[start:start + chunk]
            if len(seg) < config.MERT_SR // 10:   # skip <100 ms tail
                continue
            t0 = start / config.MERT_SR
            t1 = (start + len(seg)) / config.MERT_SR
            inputs = _PROCESSOR(seg, sampling_rate=config.MERT_SR,
                                return_tensors="pt")
            inputs = {k: v.to(config.DEVICE) for k, v in inputs.items()}
            out = _MODEL(**inputs, output_hidden_states=True)
            feat = _select_layers(out.hidden_states).float().cpu().numpy()
            F = len(feat)
            # frame centers spanning the chunk's true time interval
            ts = t0 + (np.arange(F) + 0.5) * (t1 - t0) / F
            all_times.append(ts)
            all_feats.append(feat)
    if not all_feats:
        return np.zeros((0, 768), dtype=np.float32)
    times = np.concatenate(all_times)
    feats = np.concatenate(all_feats, axis=0)
    return _bin_by_time(times, feats, duration)


def cached_features(rwc_id: str, audio_path: Path) -> np.ndarray:
    cache = config.FEATURES_DIR / f"{rwc_id}.npz"
    if cache.exists():
        with np.load(cache) as d:
            return d["feat"].astype(np.float32)
    feat = extract_features(audio_path)
    np.savez_compressed(cache, feat=feat.astype(np.float16),
                        fps=np.float32(config.FRAME_RATE))
    return feat
