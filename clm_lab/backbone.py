"""Frozen text encoders (the "backbone").

The reference CLM uses a frozen Qwen3-8B (last-token pooling, 4096-d) as the
encoder and only trains the projection heads on top. To keep this project
runnable on any laptop, the default backbone is a deterministic hashed
bag-of-n-grams encoder: it has no weights, never changes, and needs no
download. It is *frozen* in the same sense as the LLM: nothing in training
touches it.

`OpenAIEmbeddingEncoder` lets you swap in a real LLM encoder served behind an
OpenAI-compatible ``/v1/embeddings`` endpoint (for example
``vllm serve Qwen/Qwen3-8B --runner pooling``). Heads trained on one backbone
cannot be reused with another: retrain after switching.

Both encoders count how many texts they embed, which is what the latency
benchmark and the action cache are measured against.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request

import numpy as np

_WORD = re.compile(r"[a-z0-9_]+")


class FrozenHashEncoder:
    """Hashed word unigrams + bigrams + character trigrams -> L2-normalised vector."""

    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.calls = 0          # number of texts embedded so far

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        n = int.from_bytes(h, "little")
        return n % self.dim, (1.0 if (n >> 63) & 1 else -1.0)

    def _features(self, text: str) -> list[str]:
        words = _WORD.findall(text.lower())
        feats = [f"w:{w}" for w in words]
        feats += [f"b:{a}_{b}" for a, b in zip(words, words[1:])]
        for w in words:
            padded = f"#{w}#"
            feats += [f"c:{padded[i:i + 3]}" for i in range(len(padded) - 2)]
        return feats

    def encode(self, texts: list[str]) -> np.ndarray:
        self.calls += len(texts)
        out = np.zeros((len(texts), self.dim), dtype=np.float64)
        for row, text in enumerate(texts):
            for f in self._features(text):
                idx, sign = self._bucket(f)
                out[row, idx] += sign
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


class OpenAIEmbeddingEncoder:
    """Frozen LLM encoder behind an OpenAI-compatible embeddings endpoint.

    Environment: ``CLM_EMB_URL`` (default ``http://127.0.0.1:8090/v1/embeddings``),
    ``CLM_EMB_MODEL`` (default ``qwen3-8b``) and optional ``CLM_EMB_API_KEY``.
    """

    def __init__(self, url: str | None = None, model: str | None = None, dim: int = 4096):
        self.url = url or os.environ.get("CLM_EMB_URL", "http://127.0.0.1:8090/v1/embeddings")
        self.model = model or os.environ.get("CLM_EMB_MODEL", "qwen3-8b")
        self.api_key = os.environ.get("CLM_EMB_API_KEY")
        self.dim = dim
        self.calls = 0

    def encode(self, texts: list[str]) -> np.ndarray:
        self.calls += len(texts)
        body = json.dumps({"model": self.model, "input": texts}).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.url, data=body, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.load(resp)["data"]
        vecs = np.array([d["embedding"] for d in sorted(data, key=lambda d: d["index"])], dtype=np.float64)
        self.dim = vecs.shape[1]
        return vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
