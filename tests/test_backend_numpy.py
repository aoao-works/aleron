"""Gradient checks for the numpy autograd backend against finite differences."""
import numpy as np
import pytest

from aileron import backend_numpy as B


def param(shape, seed):
    return B.Tensor(np.random.default_rng(seed).standard_normal(shape), requires_grad=True)


def numgrad(f, t, eps=1e-6):
    g = np.zeros_like(t.data)
    it = np.nditer(t.data, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = t.data[i]
        t.data[i] = old + eps
        hi = float(f().data)
        t.data[i] = old - eps
        lo = float(f().data)
        t.data[i] = old
        g[i] = (hi - lo) / (2 * eps)
    return g


def check(f, *params):
    for p in params:
        p.grad = None
    B.backward(f())
    for p in params:
        np.testing.assert_allclose(p.grad, numgrad(f, p), rtol=1e-4, atol=1e-6)


def test_broadcast_arith_and_matmul():
    a, b, c = param((2, 3, 4), 0), param((4, 5), 1), param((5,), 2)
    check(lambda: B.b_sum((a @ b + c) * (a @ b) / 3.0 - c), a, b, c)


def test_activations_and_softmax():
    x = param((3, 4), 3)
    w = param((3, 4), 4)
    for fn in (B.b_relu, B.b_sigmoid, B.b_tanh, B.b_gelu, B.b_exp):
        check(lambda: B.b_sum(fn(x) * w), x)
    check(lambda: B.b_sum(B.b_softmax(x, dim=1) * w), x)
    check(lambda: B.b_sum(B.b_log_softmax(x, dim=0) * w), x)
    check(lambda: B.b_mean(B.b_mean(x * w, dim=1)), x)


def test_cross_entropy_and_mse():
    x = param((5, 3), 5)
    y = B.Tensor(np.array([0, 2, 1, 1, 0]))
    check(lambda: B.b_cross_entropy(x, y), x)
    t = param((5, 3), 6)
    check(lambda: B.b_mse(x, t), x, t)


def test_conv_pool_layers():
    B._INIT[0] = np.random.default_rng(0)
    conv = B.Conv2d(2, 3, k=3, pad=1, stride=2)
    conv.W.data = conv.W.data.astype(np.float64)
    conv.b.data = conv.b.data.astype(np.float64)
    x = param((2, 2, 6, 6), 7)
    w = param((2, 3, 3, 3), 8)
    check(lambda: B.b_sum(conv(x) * w), x, conv.W, conv.b)
    pool = B.MaxPool2d(2)
    w2 = param((2, 2, 3, 3), 9)
    check(lambda: B.b_sum(pool(x) * w2), x)


def test_layernorm_embedding_reshape():
    ln = B.LayerNorm(4)
    ln.gamma.data = np.random.default_rng(10).standard_normal(4)
    ln.beta.data = np.random.default_rng(11).standard_normal(4)
    x = param((3, 4), 12)
    w = param((3, 4), 13)
    check(lambda: B.b_sum(ln(x) * w), x, ln.gamma, ln.beta)
    B._INIT[0] = np.random.default_rng(0)
    emb = B.Embedding(5, 3)
    emb.W.data = emb.W.data.astype(np.float64)
    idx = B.Tensor(np.array([[0, 4], [4, 2]]))
    w3 = param((2, 2, 3), 14)
    check(lambda: B.b_sum(emb(idx) * w3), emb.W)
    check(lambda: B.b_sum(B.b_transpose(B.b_reshape(x, (2, 6)), 0, 1) * B.Tensor(np.arange(12.0).reshape(6, 2))), x)


def test_training_is_deterministic():
    from aileron.compiler import build

    with open("examples/mlp.ail", encoding="utf-8") as f:
        code, r = build(f.read())
    assert code is not None
    outs = []
    for _ in range(2):
        ns: dict = {"__name__": "aileron_test"}
        exec(compile(code, "mlp.py", "exec"), ns)
        rt = ns["_rt"]
        m = rt.new_model(ns["MLP"], seed=0)
        x = rt.b_randn([64, 16], seed=1)
        y = ns["make_labels"](x, 2)
        opt = rt.b_adam(m, lr=0.01)
        outs.append([rt.b_step(opt, rt.b_cross_entropy(ns["forward"](m, x), y)) for _ in range(5)])
    assert outs[0] == outs[1]
    assert outs[0][-1] < outs[0][0]
