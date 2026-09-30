"""The CLM: frozen encoder + state head + action head + learned temperature.

Training: ``train_step`` runs one symmetric-InfoNCE step on a batch.
Inference: ``decide`` embeds the state once, looks every candidate action up
in the action cache (embedding it only the first time it is seen), and turns
cosine similarities into a softmax over the supplied candidates. The caller
can take the argmax, require a confidence threshold, or escalate.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .heads import MLPHead
from .infonce import MAX_SCALE, info_nce


class Adam:
    def __init__(self, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8, weight_decay=1e-4):
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, b1, b2, eps, weight_decay
        self.m, self.v, self.t = {}, {}, 0

    def step(self, params: dict, grads: dict):
        self.t += 1
        for k, g in grads.items():
            if k not in self.m:
                self.m[k], self.v[k] = np.zeros_like(g), np.zeros_like(g)
            if self.wd and np.ndim(params[k]) == 2:
                g = g + self.wd * params[k]
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] = params[k] - self.lr * mh / (np.sqrt(vh) + self.eps)


@dataclass
class Decision:
    candidates: list[str]
    probabilities: list[float]
    choice: str
    confidence: float
    escalate: bool
    new_action_embeddings: int = 0            # candidates that missed the cache
    extras: dict = field(default_factory=dict)

    def as_dict(self):
        return {c: round(p, 4) for c, p in zip(self.candidates, self.probabilities)}


class CLM:
    def __init__(self, encoder, hidden: int = 256, proj: int = 128, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.encoder = encoder
        self.state_head = MLPHead(encoder.dim, hidden, proj, rng)
        self.action_head = MLPHead(encoder.dim, hidden, proj, rng)
        self.logit_scale = np.log(1 / 0.07)          # CLIP-style initial temperature
        self.opt = Adam()
        self._action_cache: dict[str, np.ndarray] = {}   # raw encoder vectors keyed by text
        self._proj_cache: dict[str, np.ndarray] = {}     # projected+normalised, invalidated on update

    # ---------- encoder access with caching ----------
    def _embed_actions(self, texts: list[str]) -> tuple[np.ndarray, int]:
        missing = [t for t in dict.fromkeys(texts) if t not in self._action_cache]
        if missing:
            for t, v in zip(missing, self.encoder.encode(missing)):
                self._action_cache[t] = v
        return np.stack([self._action_cache[t] for t in texts]), len(missing)

    def clear_cache(self):
        self._action_cache.clear()
        self._proj_cache.clear()

    @property
    def scale(self) -> float:
        return float(min(np.exp(self.logit_scale), MAX_SCALE))

    # ---------- training ----------
    def train_step(self, states: list[str], actions: list[str], hard_negatives: list[str] | None = None):
        vocab: dict[str, int] = {}
        codes = np.array([vocab.setdefault(a, len(vocab)) for a in actions])
        xs = self.encoder.encode(states)
        xa, _ = self._embed_actions(actions)
        zs = self.state_head.forward(xs, train=True)
        # actions and hard negatives go through the action head in one pass
        negs = list(hard_negatives or [])
        xall = np.vstack([xa, self._embed_actions(negs)[0]]) if negs else xa
        zall = self.action_head.forward(xall, train=True)
        za, zneg = zall[: len(actions)], (zall[len(actions):] if negs else None)
        neg_codes = np.array([vocab.setdefault(a, len(vocab)) for a in negs]) if negs else None
        loss, dzs, dza, dzneg, dls, acc = info_nce(zs, za, codes, self.logit_scale, zneg, neg_codes)

        gs = self.state_head.backward(dzs)
        ga = self.action_head.backward(np.vstack([dza, dzneg]) if negs else dza)
        params = {f"s.{k}": v for k, v in self.state_head.params.items()}
        params.update({f"a.{k}": v for k, v in self.action_head.params.items()})
        params["logit_scale"] = np.array(self.logit_scale)
        grads = {f"s.{k}": v for k, v in gs.items()}
        grads.update({f"a.{k}": v for k, v in ga.items()})
        grads["logit_scale"] = np.array(dls)
        self.opt.step(params, grads)
        for k in self.state_head.params:
            self.state_head.params[k] = params[f"s.{k}"]
        for k in self.action_head.params:
            self.action_head.params[k] = params[f"a.{k}"]
        self.logit_scale = float(params["logit_scale"])
        self._proj_cache.clear()                   # head changed -> projections are stale
        return loss, acc

    # ---------- inference ----------
    def _project_actions(self, texts: list[str]) -> tuple[np.ndarray, int]:
        missing = [t for t in dict.fromkeys(texts) if t not in self._proj_cache]
        new = 0
        if missing:
            raw, new = self._embed_actions(missing)
            for t, z in zip(missing, self.action_head.forward(raw)):
                self._proj_cache[t] = z
        return np.stack([self._proj_cache[t] for t in texts]), new

    def scores(self, state: str, candidates: list[str]) -> tuple[np.ndarray, int]:
        zs = self.state_head.forward(self.encoder.encode([state]))[0]
        za, new = self._project_actions(candidates)
        return self.scale * (za @ zs), new

    def decide(self, state: str, candidates: list[str], threshold: float = 0.0,
               temperature: float = 1.0) -> Decision:
        if not candidates:
            raise ValueError("CLM only ranks the candidates it is given; pass at least one")
        logits, new = self.scores(state, candidates)
        z = logits / temperature
        p = np.exp(z - z.max())
        p /= p.sum()
        best = int(np.argmax(p))
        return Decision(list(candidates), p.tolist(), candidates[best], float(p[best]),
                        escalate=bool(p[best] < threshold), new_action_embeddings=new)

    def rank(self, state: str, candidates: list[str]) -> list[dict]:
        d = self.decide(state, candidates)
        order = np.argsort(d.probabilities)[::-1]
        return [{"rank": r + 1, "candidate": candidates[i], "prob": round(d.probabilities[i], 4)}
                for r, i in enumerate(order)]

    # ---------- persistence ----------
    def save(self, path: str):
        blob = {f"s.{k}": v for k, v in self.state_head.params.items()}
        blob.update({f"a.{k}": v for k, v in self.action_head.params.items()})
        blob["logit_scale"] = np.array(self.logit_scale)
        blob["encoder_dim"] = np.array(self.encoder.dim)
        np.savez(path, **blob)

    def load(self, path: str) -> "CLM":
        blob = np.load(path)
        if int(blob["encoder_dim"]) != self.encoder.dim:
            raise ValueError("checkpoint was trained on a different backbone width")
        for k in self.state_head.params:
            self.state_head.params[k] = blob[f"s.{k}"]
        for k in self.action_head.params:
            self.action_head.params[k] = blob[f"a.{k}"]
        self.logit_scale = float(blob["logit_scale"])
        self._proj_cache.clear()
        return self
