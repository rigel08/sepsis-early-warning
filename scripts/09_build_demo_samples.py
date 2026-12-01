"""Export a small set of held-out ICU stays for the interactive demo (demo/app.py).

Includes hourly vitals/labs, the LightGBM risk score, the frozen alarm threshold, and per-hour
SHAP drivers. ~40 stays, so the demo runs from a fresh clone without the dataset or a model.
(PhysioNet 2019 data is ODC-By 1.0; redistribution with attribution is permitted.)
"""
import json

import _path  # noqa: F401
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap

from sepsis.config import CHECKPOINTS, PROCESSED, RESULTS, ROOT, SEED
from sepsis.data import load_hourly
from sepsis.features import feature_families

rng = np.random.default_rng(SEED)
meta = pd.read_parquet(PROCESSED / "meta.parquet")
pt = pd.read_parquet(PROCESSED / "patients.parquet")
pred = pd.read_parquet(PROCESSED / "pred_gbm.parquet")
thr = json.load(open(RESULTS / "metrics.json"))["gbm"]["threshold"]
model = lgb.Booster(model_file=str(CHECKPOINTS / "gbm.txt"))

held = pred.copy()
held["alert"] = held["p"] >= thr
per = held.groupby("patient_id").agg(split=("split", "first"), any_alert=("alert", "any"),
                                     n=("hour", "size"))
per = per.join(pt[["septic", "onset_hour"]])
per = per[per.split.isin(["test_A", "external_B"]) & per.n.between(24, 150)]
picks = []
for s in ["test_A", "external_B"]:
    q = per[per.split == s]
    groups = {
        "septic, alerted": q[q.septic & q.any_alert & (q.onset_hour > 18)],
        "septic, missed": q[q.septic & ~q.any_alert & (q.onset_hour > 18)],
        "not septic, false alarm": q[~q.septic & q.any_alert],
        "not septic, quiet": q[~q.septic & ~q.any_alert],
    }
    for name, g, k in zip(groups, groups.values(), [7, 3, 6, 4]):
        chosen = rng.choice(g.index.to_numpy(), min(k, len(g)), replace=False)
        picks += [(c, name) for c in chosen]
ids = [c for c, _ in picks]
kind = dict(picks)

X = pd.read_parquet(PROCESSED / "features.parquet")
rows = meta["patient_id"].isin(ids).to_numpy()
Xs = X[rows]
ms = meta[rows].reset_index(drop=True)
sv = shap.TreeExplainer(model).shap_values(Xs)
sv = sv[1] if isinstance(sv, list) else sv
fam = pd.Series(feature_families(X.columns))
proc = (fam == "process").to_numpy()

hourly = load_hourly()
hourly = hourly[hourly.patient_id.isin(ids)].sort_values(["patient_id", "hour"]).reset_index(drop=True)
keep = ["HR", "MAP", "Temp", "Resp", "O2Sat", "Lactate", "WBC", "Creatinine"]
out = ms[["patient_id", "hour", "split", "SepsisLabel"]].copy()
out[keep] = hourly[keep].to_numpy()
out["n_labs_drawn"] = Xs["n_labs_now"].to_numpy()
out["risk"] = model.predict(Xs)
out["shap_total_abs"] = np.abs(sv).sum(1)
out["shap_process_share"] = np.abs(sv[:, proc]).sum(1) / np.abs(sv).sum(1)
out["kind"] = out["patient_id"].map(kind)
out["onset_hour"] = out["patient_id"].map(pt["onset_hour"])
top = []
cols = np.array(X.columns)
for i in range(len(sv)):
    o = np.argsort(-np.abs(sv[i]))[:6]
    top.append(json.dumps([[cols[j], float(sv[i, j]), None if np.isnan(Xs.iat[i, j]) else float(Xs.iat[i, j]),
                            fam[cols[j]]] for j in o]))
out["top_drivers"] = top
dest = ROOT / "demo"
dest.mkdir(exist_ok=True)
out.to_parquet(dest / "samples.parquet", index=False)
json.dump({"threshold": thr}, open(dest / "config.json", "w"))
print(f"wrote {out.patient_id.nunique()} stays, {len(out)} hours to demo/samples.parquet")
