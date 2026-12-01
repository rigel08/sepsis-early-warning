import numpy as np

from sepsis.utility import _patient_utility, boundaries, normalized_utility, reference_patient_utility


def _random_patient(rng):
    n = rng.integers(5, 80)
    labels = np.zeros(n, dtype=int)
    if rng.random() < 0.5:
        first = rng.integers(0, n)
        labels[first:] = 1
    preds = rng.random(n) < rng.random()
    return labels, preds


def test_vectorised_matches_official_loop():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        y, p = _random_patient(rng)
        assert np.isclose(_patient_utility(y, p), reference_patient_utility(y, p))


def test_normalized_bounds():
    rng = np.random.default_rng(1)
    pats = [_random_patient(rng) for _ in range(200)]
    y = np.concatenate([p[0] for p in pats])
    ids = np.concatenate([[i] * len(p[0]) for i, p in enumerate(pats)])
    idx = boundaries(ids)
    assert np.isclose(normalized_utility(y, np.zeros_like(y, bool), idx), 0.0)
    # "perfect" = predict 1 inside [t_sepsis-12, t_sepsis+3]; must give exactly 1
    best = np.zeros_like(y, bool)
    for s, e in zip(idx[:-1], idx[1:]):
        if y[s:e].any():
            t = int(np.argmax(y[s:e])) + 6
            best[s + max(0, t - 12):s + min(t + 4, e - s)] = True
    assert np.isclose(normalized_utility(y, best, idx), 1.0)
