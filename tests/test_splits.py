import numpy as np
import pandas as pd
import pytest

from sepsis.splits import assert_no_leakage, make_splits


def test_splits_disjoint_and_B_external():
    rng = np.random.default_rng(0)
    pt = pd.DataFrame({"hospital": ["A"] * 1000 + ["B"] * 500,
                       "septic": rng.random(1500) < 0.08},
                      index=[f"p{i}" for i in range(1500)])
    s = make_splits(pt)
    assert_no_leakage(s)
    assert (s[pt["hospital"] == "B"] == "external_B").all()
    assert set(s[pt["hospital"] == "A"]) == {"train", "val", "test_A"}
    assert s.index.is_unique


def test_leak_detector_fires():
    s = pd.Series(["train", "val"], index=["p1", "p1"])
    with pytest.raises(AssertionError):
        assert_no_leakage(s)
