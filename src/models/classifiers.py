"""Two frozen-feature chord classifiers, both trained per-frame on cached MERT
features with a song-level split (no song in both train and test):

  * ``LinearProbe`` -- a multinomial logistic regression on single frames.
    The standard "simple but strong" linear probe over frozen features.

  * ``TemporalTransformer`` -- the mandatory long-context baseline: a small
    Transformer encoder over the whole 10 Hz feature sequence of a song, so
    each frame's prediction sees a wide temporal context. This is the model
    the GO/NO-GO gate is actually read from.

Both expose ``fit(songs_train)`` and ``predict(feat) -> int[T]``.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

import config
from src.data.chords import N_CLASSES


# ---------------------------------------------------------------------------
# Simple linear probe (frame-independent)
# ---------------------------------------------------------------------------
class LinearProbe:
    name = "linear_probe"

    def __init__(self):
        self.clf = None
        self.mean = None
        self.std = None

    def fit(self, feats: List[np.ndarray], labels: List[np.ndarray]):
        from sklearn.linear_model import LogisticRegression
        X = np.concatenate(feats, axis=0)
        y = np.concatenate(labels, axis=0)
        self.mean = X.mean(0)
        self.std = X.std(0) + 1e-6
        Xn = (X - self.mean) / self.std
        self.clf = LogisticRegression(max_iter=200, C=1.0, n_jobs=-1)
        self.clf.fit(Xn, y)
        return self

    def predict(self, feat: np.ndarray) -> np.ndarray:
        Xn = (feat - self.mean) / self.std
        return self.clf.predict(Xn).astype(np.int16)


# ---------------------------------------------------------------------------
# Long-context temporal transformer
# ---------------------------------------------------------------------------
def _build_torch_model(in_dim: int):
    import torch
    import torch.nn as nn

    class TT(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(in_dim, config.CTX_HIDDEN)
            self.pos = nn.Parameter(
                torch.randn(1, config.CTX_MAX_LEN, config.CTX_HIDDEN) * 0.02)
            enc = nn.TransformerEncoderLayer(
                d_model=config.CTX_HIDDEN, nhead=config.CTX_HEADS,
                dim_feedforward=config.CTX_HIDDEN * 4, dropout=0.1,
                batch_first=True, activation="gelu")
            self.enc = nn.TransformerEncoder(enc, config.CTX_LAYERS)
            self.out = nn.Linear(config.CTX_HIDDEN, N_CLASSES)

        def forward(self, x, mask):
            # x: [B, T, D], mask: [B, T] True = padding
            h = self.inp(x) + self.pos[:, : x.shape[1]]
            h = self.enc(h, src_key_padding_mask=mask)
            return self.out(h)

    return TT()


class TemporalTransformer:
    name = "temporal_transformer"

    def __init__(self):
        self.model = None
        self.mean = None
        self.std = None

    def fit(self, feats: List[np.ndarray], labels: List[np.ndarray]):
        import torch
        import torch.nn as nn

        dev = config.DEVICE
        X_all = np.concatenate(feats, axis=0)
        self.mean = X_all.mean(0)
        self.std = X_all.std(0) + 1e-6

        in_dim = feats[0].shape[1]
        self.model = _build_torch_model(in_dim).to(dev)
        opt = torch.optim.AdamW(self.model.parameters(), lr=config.CTX_LR,
                                weight_decay=1e-4)
        # No class weighting: chord distributions are naturally imbalanced and
        # re-weighting trades away frame accuracy and inflates local label
        # churn -- both of which would distort the consistency diagnostic.
        lossf = nn.CrossEntropyLoss(ignore_index=-100)

        norm = [(f - self.mean) / self.std for f in feats]
        order = np.arange(len(norm))
        rng = np.random.default_rng(config.SPLIT_SEED)

        self.model.train()
        for epoch in range(config.CTX_EPOCHS):
            rng.shuffle(order)
            total = 0.0
            for bstart in range(0, len(order), config.CTX_BATCH_SONGS):
                idxs = order[bstart:bstart + config.CTX_BATCH_SONGS]
                batch = [norm[i] for i in idxs]
                ys = [labels[i] for i in idxs]
                maxT = min(max(len(b) for b in batch), config.CTX_MAX_LEN)
                B = len(batch)
                xb = np.zeros((B, maxT, batch[0].shape[1]), np.float32)
                yb = np.full((B, maxT), -100, np.int64)
                mask = np.ones((B, maxT), bool)
                for j, (f, y) in enumerate(zip(batch, ys)):
                    t = min(len(f), maxT)
                    xb[j, :t] = f[:t]
                    yb[j, :t] = y[:t]
                    mask[j, :t] = False
                xb = torch.tensor(xb, device=dev)
                yb = torch.tensor(yb, device=dev)
                mb = torch.tensor(mask, device=dev)
                opt.zero_grad()
                logits = self.model(xb, mb)               # [B,T,C]
                loss = lossf(logits.reshape(-1, N_CLASSES), yb.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                total += loss.item()
        return self

    def predict(self, feat: np.ndarray) -> np.ndarray:
        import torch
        dev = config.DEVICE
        self.model.eval()
        xn = ((feat - self.mean) / self.std).astype(np.float32)
        with torch.no_grad():
            preds = []
            for s in range(0, len(xn), config.CTX_MAX_LEN):
                seg = xn[s:s + config.CTX_MAX_LEN]
                xb = torch.tensor(seg[None], device=dev)
                mb = torch.zeros((1, len(seg)), dtype=torch.bool, device=dev)
                logits = self.model(xb, mb)
                preds.append(logits.argmax(-1).squeeze(0).cpu().numpy())
        return np.concatenate(preds).astype(np.int16)

    def predict_proba(self, feat: np.ndarray) -> np.ndarray:
        """Additive: per-frame softmax probabilities, shape [T, N_CLASSES].
        Does not affect predict()."""
        import torch
        dev = config.DEVICE
        self.model.eval()
        xn = ((feat - self.mean) / self.std).astype(np.float32)
        with torch.no_grad():
            out = []
            for s in range(0, len(xn), config.CTX_MAX_LEN):
                seg = xn[s:s + config.CTX_MAX_LEN]
                xb = torch.tensor(seg[None], device=dev)
                mb = torch.zeros((1, len(seg)), dtype=torch.bool, device=dev)
                logits = self.model(xb, mb)
                p = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
                out.append(p)
        return np.concatenate(out, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Stronger chord head: BiGRU + Transformer, regularised, LR-scheduled.
# Same cached features, same interface -- only the model is bigger/better.
# ---------------------------------------------------------------------------
def _build_strong_model(in_dim: int):
    import torch
    import torch.nn as nn

    H = config.STRONG_HIDDEN

    class StrongNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_norm = nn.LayerNorm(in_dim)
            self.inp = nn.Sequential(
                nn.Linear(in_dim, H), nn.GELU(), nn.Dropout(config.STRONG_DROPOUT))
            self.gru = nn.GRU(H, H // 2, num_layers=config.STRONG_GRU_LAYERS,
                              batch_first=True, bidirectional=True,
                              dropout=config.STRONG_DROPOUT
                              if config.STRONG_GRU_LAYERS > 1 else 0.0)
            enc = nn.TransformerEncoderLayer(
                d_model=H, nhead=config.STRONG_HEADS, dim_feedforward=H * 4,
                dropout=config.STRONG_DROPOUT, batch_first=True,
                activation="gelu", norm_first=True)
            self.enc = nn.TransformerEncoder(enc, config.STRONG_TF_LAYERS)
            self.norm = nn.LayerNorm(H)
            self.drop = nn.Dropout(config.STRONG_DROPOUT)
            self.out = nn.Linear(H, N_CLASSES)

        def forward(self, x, mask):
            h = self.inp(self.in_norm(x))
            g, _ = self.gru(h)                 # [B,T,H]
            h = h + g                          # residual
            h = self.enc(h, src_key_padding_mask=mask)
            return self.out(self.drop(self.norm(h)))

    return StrongNet()


class StrongChordNet:
    name = "strong_chord_net"

    def __init__(self):
        self.model = None
        self.mean = None
        self.std = None

    def fit(self, feats: List[np.ndarray], labels: List[np.ndarray]):
        import math
        import torch
        import torch.nn as nn

        dev = config.DEVICE
        X_all = np.concatenate(feats, axis=0)
        self.mean = X_all.mean(0)
        self.std = X_all.std(0) + 1e-6

        in_dim = feats[0].shape[1]
        self.model = _build_strong_model(in_dim).to(dev)
        opt = torch.optim.AdamW(self.model.parameters(), lr=config.STRONG_LR,
                                weight_decay=config.STRONG_WEIGHT_DECAY)
        lossf = nn.CrossEntropyLoss(ignore_index=-100,
                                    label_smoothing=config.STRONG_LABEL_SMOOTH)

        norm = [(f - self.mean) / self.std for f in feats]
        order = np.arange(len(norm))
        rng = np.random.default_rng(config.SPLIT_SEED)
        steps_per_epoch = max(1, math.ceil(len(norm) / config.STRONG_BATCH_SONGS))
        total_steps = config.STRONG_EPOCHS * steps_per_epoch
        warmup = config.STRONG_WARMUP_EPOCHS * steps_per_epoch

        def lr_at(step):
            if step < warmup:
                return step / max(1, warmup)
            prog = (step - warmup) / max(1, total_steps - warmup)
            return 0.5 * (1 + math.cos(math.pi * prog))   # cosine -> 0

        step = 0
        self.model.train()
        for epoch in range(config.STRONG_EPOCHS):
            rng.shuffle(order)
            for bstart in range(0, len(order), config.STRONG_BATCH_SONGS):
                idxs = order[bstart:bstart + config.STRONG_BATCH_SONGS]
                batch = [norm[i] for i in idxs]
                ys = [labels[i] for i in idxs]
                maxT = min(max(len(b) for b in batch), config.CTX_MAX_LEN)
                B = len(batch)
                xb = np.zeros((B, maxT, batch[0].shape[1]), np.float32)
                yb = np.full((B, maxT), -100, np.int64)
                mask = np.ones((B, maxT), bool)
                for j, (f, y) in enumerate(zip(batch, ys)):
                    t = min(len(f), maxT)
                    xb[j, :t] = f[:t]
                    yb[j, :t] = y[:t]
                    mask[j, :t] = False
                xb = torch.tensor(xb, device=dev)
                yb = torch.tensor(yb, device=dev)
                mb = torch.tensor(mask, device=dev)

                for pg in opt.param_groups:
                    pg["lr"] = config.STRONG_LR * lr_at(step)
                opt.zero_grad()
                logits = self.model(xb, mb)
                loss = lossf(logits.reshape(-1, N_CLASSES), yb.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                step += 1
        return self

    def predict(self, feat: np.ndarray) -> np.ndarray:
        import torch
        dev = config.DEVICE
        self.model.eval()
        xn = ((feat - self.mean) / self.std).astype(np.float32)
        with torch.no_grad():
            preds = []
            for s in range(0, len(xn), config.CTX_MAX_LEN):
                seg = xn[s:s + config.CTX_MAX_LEN]
                xb = torch.tensor(seg[None], device=dev)
                mb = torch.zeros((1, len(seg)), dtype=torch.bool, device=dev)
                logits = self.model(xb, mb)
                preds.append(logits.argmax(-1).squeeze(0).cpu().numpy())
        return np.concatenate(preds).astype(np.int16)

    def predict_proba(self, feat: np.ndarray) -> np.ndarray:
        """Additive: per-frame softmax probabilities over the 25-class
        majmin25 vocab, shape [T, N_CLASSES]. Does not affect predict()."""
        import torch
        dev = config.DEVICE
        self.model.eval()
        xn = ((feat - self.mean) / self.std).astype(np.float32)
        with torch.no_grad():
            out = []
            for s in range(0, len(xn), config.CTX_MAX_LEN):
                seg = xn[s:s + config.CTX_MAX_LEN]
                xb = torch.tensor(seg[None], device=dev)
                mb = torch.zeros((1, len(seg)), dtype=torch.bool, device=dev)
                logits = self.model(xb, mb)
                p = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
                out.append(p)
        return np.concatenate(out, axis=0).astype(np.float32)
