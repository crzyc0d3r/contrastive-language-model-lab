import numpy as np
import pytest

from clm_lab import data, dino
from clm_lab.backbone import FrozenHashEncoder
from clm_lab.heads import MLPHead
from clm_lab.infonce import info_nce
from clm_lab.model import CLM


def _norm(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_infonce_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    zs, za, zn = _norm(rng.normal(size=(5, 8))), _norm(rng.normal(size=(5, 8))), _norm(rng.normal(size=(3, 8)))
    codes = np.array([0, 1, 1, 2, 3])            # a duplicate action (codes 1) exercises masking
    neg_codes = np.array([4, 5, 0])              # last negative equals row 0's positive -> masked
    ls = 1.3
    _, dzs, dza, dzn, dls, _ = info_nce(zs, za, codes, ls, zn, neg_codes)
    f = lambda a, b, c, l: info_nce(a, b, codes, l, c, neg_codes)[0]  # noqa: E731
    eps = 1e-6
    for arr, grad, which in ((zs, dzs, 0), (za, dza, 1), (zn, dzn, 2)):
        for (i, j) in [(0, 0), (2, 3), (arr.shape[0] - 1, 7)]:
            args = [zs.copy(), za.copy(), zn.copy()]
            args[which][i, j] += eps
            up = f(*args, ls)
            args[which][i, j] -= 2 * eps
            down = f(*args, ls)
            assert abs((up - down) / (2 * eps) - grad[i, j]) < 1e-5
    num = (f(zs, za, zn, ls + eps) - f(zs, za, zn, ls - eps)) / (2 * eps)
    assert abs(num - dls) < 1e-5


def test_head_backward_matches_finite_differences():
    rng = np.random.default_rng(1)
    head = MLPHead(6, 5, 4, rng)
    x = rng.normal(size=(3, 6))
    w = rng.normal(size=(3, 4))
    loss = lambda: float(np.sum(head.forward(x) * w))  # noqa: E731
    head.forward(x, train=True)
    grads = head.backward(w)
    eps = 1e-6
    for k in ("W1", "b1", "W2", "b2"):
        p = head.params[k]
        idx = (0,) * p.ndim
        p[idx] += eps
        up = loss()
        p[idx] -= 2 * eps
        down = loss()
        p[idx] += eps
        assert abs((up - down) / (2 * eps) - grads[k][idx]) < 1e-5


def test_hash_encoder_is_deterministic_and_normalised():
    enc = FrozenHashEncoder(256)
    a, b = enc.encode(["jump over the cactus"]), enc.encode(["jump over the cactus"])
    assert np.allclose(a, b) and np.isclose(np.linalg.norm(a), 1.0)
    assert enc.calls == 2


def test_action_cache_means_one_encoder_input_per_repeated_decision():
    model = CLM(FrozenHashEncoder(128), hidden=16, proj=8)
    model.decide("state 0", dino.ACTIONS)
    before = model.encoder.calls
    d = model.decide("state 1", dino.ACTIONS)
    assert model.encoder.calls - before == 1 and d.new_action_embeddings == 0
    assert abs(sum(d.probabilities) - 1) < 1e-9


def test_decide_requires_candidates_and_escalates_below_threshold():
    model = CLM(FrozenHashEncoder(128), hidden=16, proj=8)
    with pytest.raises(ValueError):
        model.decide("x", [])
    d = model.decide("x", ["a", "b", "c"], threshold=0.5)
    assert d.escalate == (d.confidence < 0.5)
    assert model.decide("x", ["a", "b", "c"], threshold=1.01).escalate
    assert not model.decide("x", ["a", "b", "c"], threshold=0.0).escalate


def test_oracle_policy_rules():
    assert dino.DinoGame.oracle("high bird", 1) == "duck"
    assert dino.DinoGame.oracle("low bird", 1) == "jump"
    assert dino.DinoGame.oracle("small cactus", 4) == "run"


def test_short_training_learns_tool_routing_on_unseen_cities(tmp_path):
    model = CLM(FrozenHashEncoder(512), hidden=64, proj=32, seed=0)
    import random
    rng = random.Random(0)
    pairs = data.tool_steps("train")
    for _ in range(15):
        rng.shuffle(pairs)
        for i in range(0, len(pairs) - 23, 24):
            b = pairs[i:i + 24]
            model.train_step([s for s, _ in b], [a for _, a in b])
    test = data.tool_steps("test")
    acc = sum(model.decide(s, data.tool_candidates()).choice == t for s, t in test) / len(test)
    assert acc > 0.9                               # chance is 1/6
    path = tmp_path / "h.npz"
    model.save(str(path))
    clone = CLM(FrozenHashEncoder(512), hidden=64, proj=32, seed=9).load(str(path))
    s = test[0][0]
    assert np.allclose(model.decide(s, data.tool_candidates()).probabilities,
                       clone.decide(s, data.tool_candidates()).probabilities)
