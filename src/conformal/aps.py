"""Off-the-shelf Adaptive Prediction Sets (APS) conformal classifier.

Romano, Sesia & Candes (2020), "Classification with Valid and Adaptive
Coverage". This is the *textbook* randomized APS, implemented faithfully and
WITHOUT any dependence-aware or per-quality modification -- the point of the
conformal coverage gate is to audit whether the naive procedure already holds
its promised coverage on this data, not to repair it.

Conventions (consistent between calibration and prediction):
  For a probability vector p (descending order p_(1) >= p_(2) >= ...), the
  randomized APS *score* of the true label y at sorted rank r (0-indexed) is

      s = sum_{j < r} p_(j)  +  U * p_(r)            (U ~ Uniform(0,1))

  i.e. all mass strictly above the true label, plus a uniform fraction of the
  true label's own mass. The calibration quantile qhat is the standard
  finite-sample-corrected order statistic of these scores. A test point (with
  a single U) includes sorted rank j iff

      sum_{k < j} p_(k)  +  U * p_(j)  <= qhat,

  which is exactly the same rule, so coverage is exact under exchangeability.
"""
from __future__ import annotations

import numpy as np


def aps_calibration_scores(probs: np.ndarray, labels: np.ndarray,
                           rng: np.random.Generator) -> np.ndarray:
    """APS nonconformity scores for calibration points. probs [N,K], labels [N]."""
    N, K = probs.shape
    order = np.argsort(-probs, axis=1)                      # descending
    sorted_p = np.take_along_axis(probs, order, axis=1)
    cum = np.cumsum(sorted_p, axis=1)                       # inclusive cumsum
    # rank (position in sorted order) of the true label
    rank = np.empty_like(order)
    rows = np.arange(N)[:, None]
    rank[rows, order] = np.arange(K)[None, :]
    r = rank[np.arange(N), labels]                          # [N]
    cum_incl = cum[np.arange(N), r]                         # mass up to & incl true
    p_true = sorted_p[np.arange(N), r]
    u = rng.uniform(size=N)
    # mass strictly above true + U * p_true  =  cum_incl - (1-U)*p_true
    return cum_incl - (1.0 - u) * p_true


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample-corrected (1-alpha) quantile = the k-th order statistic,
    k = ceil((n+1)(1-alpha)). If k>n the set is everything (qhat=+inf)."""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    return float(np.sort(scores)[k - 1])


def aps_prediction_sets(probs: np.ndarray, qhat: float,
                        rng: np.random.Generator):
    """Build APS sets for test points. Returns (covered_mask_builder, sizes,
    membership) -- here we return a boolean membership matrix [N,K] and sizes."""
    N, K = probs.shape
    order = np.argsort(-probs, axis=1)
    sorted_p = np.take_along_axis(probs, order, axis=1)
    cum = np.cumsum(sorted_p, axis=1)
    cum_excl = cum - sorted_p                               # mass strictly above each rank
    u = rng.uniform(size=N)[:, None]
    include_sorted = (cum_excl + u * sorted_p) <= qhat      # [N,K] in sorted order
    # always include at least the top-1 class (standard guard)
    include_sorted[:, 0] = True
    # scatter back to class-index space
    member = np.zeros((N, K), dtype=bool)
    rows = np.arange(N)[:, None]
    member[rows, order] = include_sorted
    sizes = member.sum(axis=1)
    return member, sizes


def covered(member: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Boolean per-point: is the true label in the prediction set?"""
    return member[np.arange(len(labels)), labels]
