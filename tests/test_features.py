import numpy as np
import pandas as pd

from sepsis.config import DEMOGRAPHICS, LABEL, MEASURED
from sepsis.features import build_features


def _synthetic(n_patients=30, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n_patients):
        n = int(rng.integers(3, 60))
        d = pd.DataFrame(rng.normal(size=(n, len(MEASURED))) * 10 + 80, columns=MEASURED)
        d = d.mask(rng.random(d.shape) < 0.7)
        for c in DEMOGRAPHICS:
            d[c] = rng.normal(size=n)
        d["ICULOS"] = np.arange(1, n + 1)
        d[LABEL] = 0
        d.insert(0, "hour", np.arange(n))
        d.insert(0, "patient_id", f"p{i:04d}")
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def test_features_are_causal():
    """Features at hour t must not change when everything after t is deleted."""
    df = _synthetic()
    full = build_features(df)
    for cut in (1, 2, 5, 13, 30):
        trunc = df[df["hour"] < cut].reset_index(drop=True)
        f_trunc = build_features(trunc)
        f_full = full[df["hour"].to_numpy() < cut].reset_index(drop=True)
        pd.testing.assert_frame_equal(f_full, f_trunc, check_exact=False, rtol=1e-5)


def test_no_cross_patient_bleed():
    """The first hour of a patient must not see the previous patient's values."""
    df = _synthetic()
    f = build_features(df)
    first_rows = df["hour"].to_numpy() == 0
    single = pd.concat([build_features(p.reset_index(drop=True)).iloc[[0]]
                        for _, p in df.groupby("patient_id", sort=False)], ignore_index=True)
    pd.testing.assert_frame_equal(f[first_rows].reset_index(drop=True), single,
                                  check_exact=False, rtol=1e-5)
