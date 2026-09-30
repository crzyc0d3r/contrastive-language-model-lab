"""A small, CPU-only Contrastive Language Model (CLM): decisions as retrieval.

A frozen text encoder embeds states and candidate actions, two small trainable
projection heads map them into a shared space, and a symmetric InfoNCE loss
pulls each state toward the action that was actually taken. At inference the
model scores every supplied candidate by cosine similarity and returns a
softmax distribution; action embeddings are cached so repeated decisions cost
one encoder call for the state plus a few dot products.
"""
from .backbone import FrozenHashEncoder, OpenAIEmbeddingEncoder
from .model import CLM, Decision

__all__ = ["CLM", "Decision", "FrozenHashEncoder", "OpenAIEmbeddingEncoder"]
