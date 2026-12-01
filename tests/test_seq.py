import numpy as np
import torch

from sepsis.seq import GRUNet, predict


def test_gru_is_causal():
    """Changing inputs after hour t must not change the score at hours <= t."""
    torch.manual_seed(0)
    m = GRUNet(10).eval()
    x = torch.randn(1, 40, 10)
    x2 = x.clone()
    x2[:, 25:] += 5.0
    with torch.no_grad():
        a, b = m(x), m(x2)
    assert torch.allclose(a[:, :25], b[:, :25], atol=1e-6)
    assert not torch.allclose(a[:, 25:], b[:, 25:])


def test_predict_padding_does_not_leak_between_patients():
    torch.manual_seed(0)
    m = GRUNet(4).eval()
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 4)).astype(np.float32)
    starts, ends = np.array([0, 10, 12]), np.array([10, 12, 30])
    together = predict(m, X, starts, ends, "cpu")
    alone = np.concatenate([predict(m, X[s:e], np.array([0]), np.array([e - s]), "cpu")
                            for s, e in zip(starts, ends)])
    np.testing.assert_allclose(together, alone, atol=1e-5)
