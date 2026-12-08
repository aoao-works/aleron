"""The numpy backend's conv and max-pool kernels agree with torch, forward and backward."""
import numpy as np
import pytest
import torch

from aileron import backend_numpy as B

rng = np.random.default_rng(0)


@pytest.mark.parametrize("N,C,H,O,k,s,p", [(4, 3, 9, 5, 3, 1, 1), (2, 2, 8, 4, 3, 2, 0), (3, 1, 12, 8, 3, 1, 1),
                                           (2, 3, 7, 2, 2, 2, 1)])
def test_conv2d_matches_torch(N, C, H, O, k, s, p):
    a = rng.standard_normal((N, C, H, H)).astype(np.float32)
    w = rng.standard_normal((O, C, k, k)).astype(np.float32)
    b = rng.standard_normal(O).astype(np.float32)
    out = B._conv2d(*(B.Tensor(v, requires_grad=True) for v in (a, w, b)), k, s, p)
    g = rng.standard_normal(out.shape).astype(np.float32)
    grads = out.back(g)
    ts = [torch.tensor(v, requires_grad=True) for v in (a, w, b)]
    ref = torch.nn.functional.conv2d(*ts, stride=s, padding=p)
    ref.backward(torch.tensor(g))
    assert out.data.dtype == np.float32
    np.testing.assert_allclose(out.data, ref.detach().numpy(), atol=1e-4)
    for mine, t in zip(grads, ts):
        np.testing.assert_allclose(mine, t.grad.numpy(), atol=1e-4)


@pytest.mark.parametrize("shape,k", [((2, 3, 8, 8), 2), ((1, 2, 9, 7), 2), ((2, 1, 6, 6), 3)])
def test_maxpool_matches_torch_including_ties(shape, k):
    a = np.maximum(rng.standard_normal(shape).astype(np.float32), 0)   # many ties at 0, as after relu
    out = B._maxpool(B.Tensor(a, requires_grad=True), k)
    g = rng.standard_normal(out.shape).astype(np.float32)
    (gx,) = out.back(g)
    t = torch.tensor(a, requires_grad=True)
    ref = torch.nn.functional.max_pool2d(t, k)
    ref.backward(torch.tensor(g))
    np.testing.assert_allclose(out.data, ref.detach().numpy())
    np.testing.assert_allclose(gx, t.grad.numpy())


@pytest.mark.parametrize("dim", [None, 0, 1])
def test_std_matches_torch(dim):
    from aileron import backend_torch as T
    a = rng.standard_normal((5, 4)).astype(np.float32)
    out = B.b_std(B.Tensor(a, requires_grad=True), dim)
    g = rng.standard_normal(out.shape).astype(np.float32)
    (gx,) = out.back(g)
    t = torch.tensor(a, requires_grad=True)
    ref = T.b_std(t, dim)
    ref.backward(torch.tensor(g))
    np.testing.assert_allclose(out.data, ref.detach().numpy(), atol=1e-6)
    np.testing.assert_allclose(gx, t.grad.numpy(), atol=1e-5)


@pytest.mark.parametrize("name,dim", [("max", None), ("max", 1), ("min", 0), ("abs", None)])
def test_abs_max_min_match_torch_including_ties(name, dim):
    a = np.round(rng.standard_normal((4, 5)), 0).astype(np.float32)      # rounding makes ties
    x = B.Tensor(a, requires_grad=True)
    out = B.b_abs(x) if name == "abs" else getattr(B, "b_" + name)(x, dim)
    g = rng.standard_normal(out.shape).astype(np.float32)
    (gx,) = out.back(g)
    t = torch.tensor(a, requires_grad=True)
    f = {"abs": torch.abs, "max": torch.amax, "min": torch.amin}[name]
    ref = f(t) if name == "abs" or dim is None else f(t, dim=dim)
    ref.backward(torch.tensor(g))
    np.testing.assert_allclose(out.data, ref.detach().numpy())
    np.testing.assert_allclose(gx, t.grad.numpy(), atol=1e-6)
