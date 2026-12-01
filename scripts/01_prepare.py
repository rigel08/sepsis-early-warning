"""Raw PSVs -> hourly table -> patient-level splits -> causal feature matrix."""
import json
import time

import _path  # noqa: F401
import numpy as np

from sepsis.config import PROCESSED, RESULTS
from sepsis.data import build_hourly_table, patient_table
from sepsis.features import build_features
from sepsis.splits import assert_no_leakage, make_splits

t0 = time.time()
df = build_hourly_table(force=True)
df = df.sort_values(["patient_id", "hour"], kind="stable").reset_index(drop=True)
print(f"hourly table: {len(df):,} rows, {df.patient_id.nunique():,} patients ({time.time()-t0:.0f}s)")

pt = patient_table(df)
split = make_splits(pt)
assert_no_leakage(split)
pt["split"] = split
pt.to_parquet(PROCESSED / "patients.parquet")
RESULTS.mkdir(exist_ok=True)
summary = (pt.groupby("split").agg(patients=("septic", "size"), septic=("septic", "sum"),
                                   hours=("n_hours", "sum")).astype(int))
summary["septic_rate"] = (summary["septic"] / summary["patients"]).round(4)
print(summary)
summary.to_csv(RESULTS / "split_summary.csv")

t1 = time.time()
X = build_features(df)
print(f"features: {X.shape[1]} columns ({time.time()-t1:.0f}s)")
meta = df[["patient_id", "hospital", "hour", "SepsisLabel"]].copy()
meta["split"] = meta["patient_id"].map(pt["split"]).astype("category")
meta.to_parquet(PROCESSED / "meta.parquet", index=False)
X.attrs = {}
X.to_parquet(PROCESSED / "features.parquet", index=False)
json.dump({"n_features": X.shape[1], "columns": list(X.columns)},
          open(RESULTS / "feature_list.json", "w"), indent=1)
print(f"done in {time.time()-t0:.0f}s")
