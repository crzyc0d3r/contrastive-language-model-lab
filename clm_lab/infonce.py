"""Symmetric InfoNCE over a batch of (state, action) pairs.

For a batch of N states and N matching actions the logits form an N x N
matrix ``scale * cos(state_i, action_j)``; the correct pairs sit on the
diagonal and every other entry is a negative. Two refinements from the
reference training recipe are included:

* **Duplicate masking** - in agent trajectories many states share the same
  correct action (e.g. "jump"). Such pairs are not negatives of each other, so
  off-diagonal entries whose action codes match are masked out.
* **Hard negatives** - extra, plausible-but-wrong actions can be appended as
  additional columns for the state->action direction.

``scale = exp(logit_scale)`` is learned and clamped at 100, like CLIP.
"""
from __future__ import annotations

import numpy as np

MAX_SCALE = 100.0


def _softmax(x, axis):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def info_nce(zs, za, codes, logit_scale, zneg=None, neg_codes=None):
    """Return (loss, dzs, dza, dzneg, dlogit_scale, accuracy).

    zs: [N, P] normalised states; za: [N, P] normalised positive actions;
    codes: [N] int ids of the positive action text; zneg/neg_codes: optional
    [K, P] / [K] hard negatives (only used as extra columns for states).
    """
    n = zs.shape[0]
    scale = min(np.exp(logit_scale), MAX_SCALE)
    cols = za if zneg is None else np.vstack([za, zneg])
    col_codes = codes if zneg is None else np.concatenate([codes, neg_codes])
    logits = scale * zs @ cols.T                                   # [N, N+K]

    mask = codes[:, None] == col_codes[None, :]
    mask[np.arange(n), np.arange(n)] = False                       # keep the positive itself
    idx = np.arange(n)

    # state -> action direction (rows), over all columns incl. hard negatives
    lf = np.where(mask, -np.inf, logits)
    pf = _softmax(lf, axis=1)
    loss_f = -np.mean(np.log(pf[idx, idx] + 1e-12))
    gf = pf.copy()
    gf[idx, idx] -= 1.0
    gf /= n

    # action -> state direction (columns 0..N-1 only)
    sq = logits[:, :n]
    lb = np.where(mask[:, :n], -np.inf, sq)
    pb = _softmax(lb, axis=0)
    loss_b = -np.mean(np.log(pb[idx, idx] + 1e-12))
    gb = pb.copy()
    gb[idx, idx] -= 1.0
    gb /= n

    dlogits = 0.5 * gf
    dlogits[:, :n] += 0.5 * gb
    loss = 0.5 * (loss_f + loss_b)

    dzs = scale * dlogits @ cols
    dcols = scale * dlogits.T @ zs
    dscale_log = float(np.sum(dlogits * logits)) if np.exp(logit_scale) < MAX_SCALE else 0.0
    acc = float(np.mean(np.argmax(lf, axis=1) == idx))
    dza, dzneg = dcols[:n], (dcols[n:] if zneg is not None else None)
    return loss, dzs, dza, dzneg, dscale_log, acc
