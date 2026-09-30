"""Three-stage contrastive curriculum + evaluation.

    python -m clm_lab.train --out clm_head.npz

Stage 1  Q&A pairs, in-batch negatives only
Stage 2  Q&A pairs + same-type hard negatives
Stage 3  agent steps (tool routing + T-Rex game) with a replay slice of stages 1-2

After each stage the model is evaluated as a zero-shot classifier on held-out
data: unseen question phrasings, unseen cities in tool requests, and game
states from unseen episodes, plus full games played by the model.
"""
from __future__ import annotations

import argparse
import random
import time

import numpy as np

from . import data, dino
from .backbone import FrozenHashEncoder
from .model import CLM


def batches(pairs, batch_size, rng):
    pairs = pairs[:]
    rng.shuffle(pairs)
    for i in range(0, len(pairs) - batch_size + 1, batch_size):
        yield pairs[i:i + batch_size]


def run_stage(model, pairs, epochs, batch_size, rng, hard_negs=None, label=""):
    t0, losses, accs = time.time(), [], []
    for _ in range(epochs):
        for b in batches(pairs, batch_size, rng):
            states = [p[0] for p in b]
            actions = [p[1] for p in b]
            negs = None
            if hard_negs:
                negs = [n for p in b for n in hard_negs(p)]
            loss, acc = model.train_step(states, actions, negs)
            losses.append(loss)
            accs.append(acc)
    print(f"  {label:<28} loss {np.mean(losses[-20:]):.3f}  in-batch acc {np.mean(accs[-20:]):.2f}"
          f"  ({time.time() - t0:.1f}s)")


# ------------------------------------------------------------------ evaluation
def eval_qa(model):
    """Accuracy and mean probability on the correct answer (confidence margin)."""
    rows = data.qa_pairs("test")
    hits, probs = 0, []
    for q, a, rel in rows:
        cands = data.qa_candidates(rel)
        d = model.decide(q, cands)
        hits += d.choice == a
        probs.append(d.probabilities[cands.index(a)])
    return hits / len(rows), float(np.mean(probs))


def eval_tools(model):
    rows = data.tool_steps("test")
    cands = data.tool_candidates()
    return sum(model.decide(s, cands).choice == t for s, t in rows) / len(rows)


def eval_dino_steps(model):
    rows = dino.dino_steps(n_episodes=5, seed=1000)
    return sum(model.decide(s, dino.ACTIONS).choice == a for s, a in rows) / len(rows)


def play_dino(model, games=5, max_steps=200):
    scores = []
    for g in range(games):
        game = dino.DinoGame(seed=5000 + g, max_steps=max_steps)
        state, going = game.render(), True
        while going:
            state, going = game.step(model.decide(state, dino.ACTIONS).choice)
        scores.append(game.score)
    return float(np.mean(scores))


def report(model, title):
    qa_acc, qa_p = eval_qa(model)
    print(f"[eval] {title:<14} QA acc {qa_acc:.2f} (p_correct {qa_p:.2f}) | "
          f"tools {eval_tools(model):.2f} | "
          f"T-Rex steps {eval_dino_steps(model):.2f} | T-Rex game score {play_dino(model):.0f}/200")


def train(seed=0, epochs=(30, 30, 15), batch_size=32, n_hard=3, out=None, verbose_eval=True):
    rng = random.Random(seed)
    model = CLM(FrozenHashEncoder(1024), seed=seed)
    if verbose_eval:
        report(model, "untrained")

    qa = [(q, a) for q, a, _ in data.qa_pairs("train")]
    rel_of = {(q, a): r for q, a, r in data.qa_pairs("train")}
    run_stage(model, qa, epochs[0], batch_size, rng, label="stage 1: Q&A pairs")
    if verbose_eval:
        report(model, "after stage 1")

    hard = lambda p: data.hard_negatives(rel_of[p], p[1], n_hard, rng)  # noqa: E731
    run_stage(model, qa, epochs[1], batch_size, rng, hard_negs=hard, label="stage 2: + hard negatives")
    if verbose_eval:
        report(model, "after stage 2")

    agent = data.tool_steps("train") + dino.dino_steps(n_episodes=12, seed=0)
    replay = qa                      # full replay keeps stage-1/2 skills from being overwritten
    run_stage(model, agent + replay, epochs[2], batch_size, rng, label="stage 3: agent steps")
    if verbose_eval:
        report(model, "after stage 3")
    if out:
        model.save(out)
        print(f"saved heads -> {out}")
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="clm_head.npz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, nargs=3, default=[30, 30, 15], metavar=("S1", "S2", "S3"))
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    train(seed=args.seed, epochs=tuple(args.epochs), batch_size=args.batch, out=args.out)


if __name__ == "__main__":
    main()
