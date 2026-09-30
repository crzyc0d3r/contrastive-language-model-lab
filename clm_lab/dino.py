"""A tiny text T-Rex runner (the offline dinosaur game).

Obstacles scroll toward the dinosaur. Each step the agent must pick one of
three supplied actions: ``jump``, ``duck`` or ``run``.

* cactus (any size) or low bird at distance 1 -> must ``jump``
* high bird at distance 1                    -> must ``duck``
* anything farther away                      -> ``run`` (jumping or ducking early
  wastes the move and the obstacle hits you on the next step)

The state is rendered as text together with the question being asked, exactly
as a CLM state carries both context and question. The oracle policy produces
the trajectories used for stage-3 training.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

ACTIONS = ["jump", "duck", "run"]
KINDS = ["small cactus", "large cactus", "cactus group", "low bird", "high bird"]


@dataclass
class Obstacle:
    kind: str
    distance: int


class DinoGame:
    def __init__(self, seed: int = 0, max_steps: int = 200):
        self.rng = random.Random(seed)
        self.max_steps = max_steps
        self.reset()

    def reset(self):
        self.t, self.score, self.alive = 0, 0, True
        self.obstacle = self._spawn()
        return self.render()

    def _spawn(self) -> Obstacle:
        return Obstacle(self.rng.choice(KINDS), self.rng.randint(1, 6))

    def render(self) -> str:
        o = self.obstacle
        speed = "fast" if self.t > 100 else "normal"
        return (f"Game: T-Rex runner. Step {self.t}. Speed {speed}.\n"
                f"Next obstacle: {o.kind}, distance {o.distance}.\n"
                "Question: which move should the dinosaur make now?")

    @staticmethod
    def oracle(kind: str, distance: int) -> str:
        if distance > 1:
            return "run"
        return "duck" if kind == "high bird" else "jump"

    def step(self, action: str):
        if action not in ACTIONS:
            raise ValueError(f"unknown action {action!r}")
        correct = self.oracle(self.obstacle.kind, self.obstacle.distance)
        if action != correct:
            self.alive = False
            return self.render(), False
        self.t += 1
        self.score += 1
        if self.obstacle.distance == 1:
            self.obstacle = self._spawn()
        else:
            self.obstacle.distance -= 1
        if self.t >= self.max_steps:
            return self.render(), False
        return self.render(), True


def dino_steps(n_episodes: int = 10, seed: int = 0, max_steps: int = 60):
    """Expert (state, action) pairs from oracle play."""
    out = []
    for ep in range(n_episodes):
        g = DinoGame(seed=seed + ep, max_steps=max_steps)
        state, going = g.render(), True
        while going:
            a = DinoGame.oracle(g.obstacle.kind, g.obstacle.distance)
            out.append((state, a))
            state, going = g.step(a)
    return out
