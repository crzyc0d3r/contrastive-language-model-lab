"""Why disaggregating states and actions is fast.

    python -m clm_lab.benchmark --ckpt clm_head.npz

1. Encoder calls per decision while playing the T-Rex game, with and without
   the action cache (3 candidate moves -> 4 encoder inputs per step uncached,
   1 per step cached).
2. Decision latency as the candidate set grows (3 -> 3000 candidates), cached
   vs. re-embedding every candidate on every call. Cached decisions only pay
   for one state embedding plus a matrix-vector product.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from . import dino
from .backbone import FrozenHashEncoder
from .model import CLM


def game_encoder_calls(model, cached: bool, steps: int = 100):
    model.clear_cache()
    enc = model.encoder
    game = dino.DinoGame(seed=77, max_steps=steps)
    state, going, n, start = game.render(), True, 0, enc.calls
    while going:
        if not cached:
            model.clear_cache()
        state, going = game.step(model.decide(state, dino.ACTIONS).choice)
        n += 1
    return (enc.calls - start) / n, game.score


def latency(model, n_candidates: int, cached: bool, reps: int = 20):
    cands = [f"open the page titled article number {i} about topic {i % 97}" for i in range(n_candidates)]
    model.clear_cache()
    model.decide("warm-up state", cands)            # fills the cache for the cached run
    t0 = time.perf_counter()
    for r in range(reps):
        if not cached:
            model.clear_cache()
        model.decide(f"Goal: reach the page on topic {r}. Which link next?", cands)
    return (time.perf_counter() - t0) / reps * 1000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="clm_head.npz")
    args = ap.parse_args()
    model = CLM(FrozenHashEncoder(1024))
    if os.path.exists(args.ckpt):
        model.load(args.ckpt)
    else:
        print(f"(no checkpoint at {args.ckpt}; using untrained heads - costs are identical)")

    print("T-Rex game, encoder inputs per decision")
    for cached in (False, True):
        calls, score = game_encoder_calls(model, cached)
        print(f"  action cache {'on ' if cached else 'off'}: {calls:.2f} encoder inputs/step  (score {score})")

    print("\nDecision latency vs. number of candidates (ms per decision)")
    print(f"  {'candidates':>10} {'uncached':>10} {'cached':>10} {'speed-up':>9}")
    for n in (3, 30, 300, 3000):
        u = latency(model, n, cached=False, reps=5 if n >= 3000 else 20)
        c = latency(model, n, cached=True)
        print(f"  {n:>10} {u:>10.2f} {c:>10.2f} {u / c:>8.1f}x")
    print("\nThe hash backbone is very cheap, so these ratios understate the effect with an 8B LLM encoder,"
          "\nwhere every avoided encoder input is a full forward pass.")


if __name__ == "__main__":
    main()
