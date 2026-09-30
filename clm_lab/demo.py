"""Interactive-style tour of a trained CLM.

    python -m clm_lab.demo --ckpt clm_head.npz

Shows ranking, typed decisions with probabilities, a confidence threshold
that escalates uncertain cases, and what happens with an out-of-scope state.
"""
from __future__ import annotations

import argparse

from . import data, dino
from .backbone import FrozenHashEncoder
from .model import CLM


def show(model, title, state, cands, threshold=0.6):
    d = model.decide(state, cands, threshold=threshold)
    print(f"\n== {title}\n{state}")
    for c, p in sorted(d.as_dict().items(), key=lambda kv: -kv[1])[:4]:
        print(f"   {p:6.3f}  {c}")
    verdict = "ESCALATE (below threshold)" if d.escalate else f"choose -> {d.choice}"
    print(f"   confidence {d.confidence:.2f} vs threshold {threshold}: {verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="clm_head.npz")
    args = ap.parse_args()
    model = CLM(FrozenHashEncoder(1024)).load(args.ckpt)

    show(model, "Knowledge question (phrasing never seen in training)",
         "A newborn kangaroo is known as a what?", data.qa_candidates("young"))
    show(model, "Tool routing (city never seen in training)",
         "User: Will it rain in Reykjavik tomorrow?\nQuestion: which tool should the agent call next?",
         data.tool_candidates())
    g = dino.DinoGame(seed=3)
    g.obstacle = dino.Obstacle("high bird", 1)
    show(model, "T-Rex game step", g.render(), dino.ACTIONS)
    show(model, "Out-of-scope request: the model can only pick among supplied candidates",
         "User: Write me a poem about autumn leaves.\nQuestion: which tool should the agent call next?",
         data.tool_candidates())
    print("\nTop-3 ranking:")
    for r in model.rank("What is the chemical symbol for gold?", data.qa_candidates("symbol"))[:3]:
        print("  ", r)


if __name__ == "__main__":
    main()
