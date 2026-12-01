"""Causal GRU over the hourly sequence.

Per-hour inputs (built from the same causal feature table, 108 dims):
  z-scored last-observed value of each vital/lab (0 if never measured),
  an "ever measured" flag per variable, log1p(hours since last measurement),
  and z-scored Age, Gender, Unit1, Unit2, HospAdmTime, ICULOS.
The GRU is unidirectional, so the score at hour t depends only on hours <= t.
"""
import warnings

import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import DEMOGRAPHICS, MEASURED


def seq_inputs(X: pd.DataFrame, stats=None):
    vals = X[MEASURED].to_numpy(np.float32, copy=True)
    ever = ~np.isnan(vals)
    since = X[[f"{v}_hrs_since" for v in MEASURED]].to_numpy(np.float32)
    demo = X[DEMOGRAPHICS].to_numpy(np.float32).copy()
    demo[:, DEMOGRAPHICS.index("HospAdmTime")] = np.sign(demo[:, DEMOGRAPHICS.index("HospAdmTime")]) * \
        np.log1p(np.abs(demo[:, DEMOGRAPHICS.index("HospAdmTime")]))
    if stats is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns -> NaN stats
            mu, sd = np.nanmean(vals, 0), np.nanstd(vals, 0) + 1e-6
        stats = {"mu": mu, "sd": sd,
                 "dmu": np.nanmean(demo, 0), "dsd": np.nanstd(demo, 0) + 1e-6}
    # Variables never measured in training (EtCO2 at hospital A) get all-zero channels;
    # otherwise their untrained input weights would inject noise wherever they do appear.
    unseen = np.isnan(stats["mu"])
    vals[:, unseen] = np.nan
    ever = ~np.isnan(vals)
    since = since.copy()
    since[:, unseen] = np.nan
    z = np.clip((vals - np.nan_to_num(stats["mu"])) / np.nan_to_num(stats["sd"], nan=1.0), -5, 5)
    dz = np.clip((demo - stats["dmu"]) / stats["dsd"], -5, 5)
    out = np.concatenate([np.nan_to_num(z), ever.astype(np.float32),
                          np.nan_to_num(np.log1p(since)), np.nan_to_num(dz)], axis=1)
    return out.astype(np.float32), stats


class GRUNet(nn.Module):
    def __init__(self, d_in, d_emb=64, hidden=128, layers=2, dropout=0.2):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(d_in, d_emb), nn.ReLU(), nn.Dropout(dropout))
        self.gru = nn.GRU(d_emb, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.gru(self.emb(x))
        return self.head(h).squeeze(-1)


def make_batches(starts, ends, batch_size, rng=None):
    """Group patients of similar length to minimise padding."""
    order = np.argsort(ends - starts, kind="stable")
    batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    if rng is not None:
        rng.shuffle(batches)
    return batches


def collate(Xin, y, starts, ends, sel):
    lens = ends[sel] - starts[sel]
    T = int(lens.max())
    xb = np.zeros((len(sel), T, Xin.shape[1]), np.float32)
    yb = np.zeros((len(sel), T), np.float32)
    mb = np.zeros((len(sel), T), bool)
    for j, k in enumerate(sel):
        n = lens[j]
        xb[j, :n] = Xin[starts[k]:ends[k]]
        yb[j, :n] = y[starts[k]:ends[k]]
        mb[j, :n] = True
    return torch.from_numpy(xb), torch.from_numpy(yb), torch.from_numpy(mb)


@torch.no_grad()
def predict(model, Xin, starts, ends, device, batch_size=256):
    model.eval()
    out = np.zeros(len(Xin), np.float32)
    dummy = np.zeros(len(Xin), np.float32)
    for sel in make_batches(starts, ends, batch_size):
        xb, _, mb = collate(Xin, dummy, starts, ends, sel)
        p = torch.sigmoid(model(xb.to(device))).cpu().numpy()
        for j, k in enumerate(sel):
            out[starts[k]:ends[k]] = p[j, :ends[k] - starts[k]]
    return out
