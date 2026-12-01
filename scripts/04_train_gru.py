"""Train the GRU sequence model on hospital A train split; early stop on A validation."""
import argparse
import json
import time

import _path  # noqa: F401
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from sepsis.config import CHECKPOINTS, PROCESSED, RESULTS, SEED
from sepsis.gbm import imbalance_weight
from sepsis.seq import GRUNet, collate, make_batches, predict, seq_inputs
from sepsis.utility import boundaries

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--patience", type=int, default=4)
ap.add_argument("--batch-size", type=int, default=64)
ap.add_argument("--device", default="cpu", help="cpu or mps")
ap.add_argument("--lr", type=float, default=3e-4)
args = ap.parse_args()

torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)
torch.set_num_threads(8)
device = torch.device(args.device)

meta = pd.read_parquet(PROCESSED / "meta.parquet")
X = pd.read_parquet(PROCESSED / "features.parquet")
y = meta["SepsisLabel"].to_numpy().astype(np.float32)
split = meta["split"].astype(str).to_numpy()


def block(name, stats=None):
    m = split == name
    Xin, stats = seq_inputs(X[m], stats)
    idx = boundaries(meta["patient_id"].to_numpy()[m])
    return Xin, y[m], idx[:-1], idx[1:], stats, m


Xtr, ytr, s_tr, e_tr, stats, _ = block("train")
Xva, yva, s_va, e_va, _, _ = block("val", stats)
print(f"train patients {len(s_tr):,}, input dim {Xtr.shape[1]}")

model = GRUNet(Xtr.shape[1]).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
pos_w = torch.tensor(imbalance_weight(ytr), device=device)
lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w, reduction="none")

best, best_ep, history = -1.0, -1, []
CHECKPOINTS.mkdir(exist_ok=True)
t0 = time.time()
for ep in range(args.epochs):
    model.train()
    tot, n = 0.0, 0
    for sel in make_batches(s_tr, e_tr, args.batch_size, rng):
        xb, yb, mb = (t.to(device) for t in collate(Xtr, ytr, s_tr, e_tr, sel))
        loss = (lossf(model(xb), yb) * mb).sum() / mb.sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += loss.item() * len(sel); n += len(sel)
    pva = predict(model, Xva, s_va, e_va, device)
    auc = roc_auc_score(yva, pva)
    history.append({"epoch": ep, "train_loss": tot / n, "val_auroc": auc})
    print(f"epoch {ep:2d} loss {tot/n:.4f} val AUROC {auc:.4f} ({time.time()-t0:.0f}s)", flush=True)
    if auc > best:
        best, best_ep = auc, ep
        torch.save(model.state_dict(), CHECKPOINTS / "gru.pt")
    elif ep - best_ep >= args.patience:
        break

model.load_state_dict(torch.load(CHECKPOINTS / "gru.pt"))
np.savez(CHECKPOINTS / "gru_input_stats.npz", **stats)
parts = []
for name in ["val", "test_A", "external_B"]:
    Xin, _, s, e, _, m = block(name, stats)
    d = meta.loc[m, ["patient_id", "hour", "split", "SepsisLabel"]].copy()
    d["p"] = predict(model, Xin, s, e, device)
    parts.append(d)
pd.concat(parts).to_parquet(PROCESSED / "pred_gru.parquet", index=False)
json.dump({"best_epoch": best_ep, "val_auroc": best, "history": history,
           "pos_weight": float(pos_w), "train_seconds": time.time() - t0, "device": args.device, "lr": args.lr},
          open(RESULTS / "train_gru.json", "w"), indent=1)
