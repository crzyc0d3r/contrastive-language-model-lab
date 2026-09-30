"""Trainable projection heads (NumPy, manual backprop).

Each head is a 2-layer MLP ``in -> hidden -> proj`` followed by L2
normalisation, mirroring the reference ``state_head`` / ``action_head``. The
state head and the action head do not share weights: states and actions are
different kinds of text and get their own mapping into the shared space.
"""
from __future__ import annotations

import numpy as np


def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))


def gelu_grad(x):
    t = np.tanh(0.7978845608 * (x + 0.044715 * x ** 3))
    dt = (1 - t ** 2) * 0.7978845608 * (1 + 3 * 0.044715 * x ** 2)
    return 0.5 * (1 + t) + 0.5 * x * dt


class MLPHead:
    def __init__(self, d_in: int, hidden: int, proj: int, rng: np.random.Generator):
        self.params = {
            "W1": rng.normal(0, 1 / np.sqrt(d_in), (d_in, hidden)),
            "b1": np.zeros(hidden),
            "W2": rng.normal(0, 1 / np.sqrt(hidden), (hidden, proj)),
            "b2": np.zeros(proj),
        }
        self._cache = None

    def forward(self, x: np.ndarray, train: bool = False) -> np.ndarray:
        p = self.params
        pre = x @ p["W1"] + p["b1"]
        h = gelu(pre)
        out = h @ p["W2"] + p["b2"]
        norm = np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        z = out / norm
        if train:
            self._cache = (x, pre, h, z, norm)
        return z

    def backward(self, dz: np.ndarray) -> dict[str, np.ndarray]:
        """Gradients of the loss w.r.t. the head parameters, given dL/dz."""
        x, pre, h, z, norm = self._cache
        dout = (dz - z * np.sum(z * dz, axis=1, keepdims=True)) / norm   # through L2 normalisation
        p = self.params
        grads = {"W2": h.T @ dout, "b2": dout.sum(0)}
        dpre = (dout @ p["W2"].T) * gelu_grad(pre)
        grads["W1"] = x.T @ dpre
        grads["b1"] = dpre.sum(0)
        return grads
