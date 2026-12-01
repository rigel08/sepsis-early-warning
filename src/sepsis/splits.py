"""Patient-level splits.

Hospital A patients are split 70/15/15 into train / val / test (stratified by whether the
patient ever becomes septic). Every hospital B patient is held out as an external test set:
nothing from B is used for training, early stopping, calibration or threshold choice.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import SEED


def make_splits(pt: pd.DataFrame, seed: int = SEED) -> pd.Series:
    split = pd.Series("external_B", index=pt.index, name="split")
    a = pt[pt["hospital"] == "A"]
    ids = np.asarray(a.index, dtype=object)
    y = a["septic"].to_numpy()
    tr, rest, _, y_rest = train_test_split(ids, y, test_size=0.30, stratify=y, random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=y_rest, random_state=seed)
    split.loc[tr] = "train"
    split.loc[va] = "val"
    split.loc[te] = "test_A"
    return split


def assert_no_leakage(split: pd.Series) -> None:
    ids = {s: set(split.index[split == s]) for s in split.unique()}
    names = list(ids)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not (ids[a] & ids[b]), f"patients shared between {a} and {b}"
