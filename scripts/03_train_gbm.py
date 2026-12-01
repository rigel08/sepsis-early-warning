"""Train the LightGBM model on hospital A train split; predict all splits."""
import json
import time

import _path  # noqa: F401
import numpy as np
import pandas as pd

from sepsis.config import CHECKPOINTS, PROCESSED, RESULTS
from sepsis.gbm import imbalance_weight, train_gbm

meta = pd.read_parquet(PROCESSED / "meta.parquet")
X = pd.read_parquet(PROCESSED / "features.parquet")
y = meta["SepsisLabel"].to_numpy()
tr = (meta["split"] == "train").to_numpy()
va = (meta["split"] == "val").to_numpy()

w = imbalance_weight(y[tr])
print(f"train rows {tr.sum():,}, positive-hour rate {y[tr].mean():.4f}, scale_pos_weight {w:.2f}")
t0 = time.time()
model = train_gbm(X[tr], y[tr], X[va], y[va], pos_weight=w)
print(f"best iteration {model.best_iteration}, val AUROC {model.best_score['valid_0']['auc']:.4f} "
      f"({time.time()-t0:.0f}s)")
CHECKPOINTS.mkdir(exist_ok=True)
model.save_model(str(CHECKPOINTS / "gbm.txt"), num_iteration=model.best_iteration)

keep = (meta["split"] != "train").to_numpy()
pred = meta.loc[keep, ["patient_id", "hour", "split", "SepsisLabel"]].copy()
pred["p"] = model.predict(X[keep], num_iteration=model.best_iteration)
pred.to_parquet(PROCESSED / "pred_gbm.parquet", index=False)
json.dump({"best_iteration": model.best_iteration, "scale_pos_weight": w,
           "val_auroc": model.best_score["valid_0"]["auc"], "train_seconds": time.time() - t0},
          open(RESULTS / "train_gbm.json", "w"), indent=1)
