"""Causal feature pipeline: every feature at hour t uses only rows with hour <= t.

Input: the hourly table sorted by (patient_id, hour). Output: float32 feature matrix with the
same row order. Feature families (used for ablations and grouped SHAP):

* values      - forward-filled vitals/labs, rolling stats and trends of vitals, lab deltas,
                a few derived ratios. NaN means "never measured so far".
* process     - how the patient is being measured: hours since each variable was last
                measured, measurement counts in the last 24 h, labs drawn this hour. These
                describe clinician behaviour, not physiology (see the failure-modes write-up).
* time_admin  - ICULOS, HospAdmTime, Unit1, Unit2 (care-setting / timing information).
* demographics- Age, Gender.
"""
import numpy as np
import pandas as pd

from .config import DEMOGRAPHICS, LABS, MEASURED, VITALS

ROLL_VITALS = [v for v in VITALS if v != "EtCO2"]  # EtCO2 is >95% missing
PAD = 24  # >= largest rolling window - 1


def _padded_rolling(values: np.ndarray, starts: np.ndarray, window: int, stats):
    """Rolling stats within patients using NaN padding between patients (fast C rolling)."""
    n, k = values.shape
    lengths = np.diff(np.append(starts, n))
    pid_of_row = np.repeat(np.arange(len(starts)), lengths)
    pos = np.arange(n) + pid_of_row * PAD
    padded = np.full((n + len(starts) * PAD, k), np.nan, dtype=np.float64)
    padded[pos] = values
    roll = pd.DataFrame(padded).rolling(window, min_periods=1)
    return {s: getattr(roll, s)().to_numpy()[pos] for s in stats}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    assert df["hour"].iloc[0] == 0
    pid = df["patient_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, pid[1:] != pid[:-1]])
    g = df.groupby("patient_id", sort=False)
    hour = df["hour"].to_numpy().astype(np.float32)
    feats = {}
    families = {}

    def add(name, arr, fam):
        feats[name] = np.asarray(arr, dtype=np.float32)
        families[name] = fam

    raw = df[MEASURED]
    measured = raw.notna()
    ffilled = g[MEASURED].ffill()

    # --- values: last observed value of every vital and lab
    for v in MEASURED:
        add(v, ffilled[v].to_numpy(), "values")

    # --- process: hours since last measurement, measurements in last 24 h
    last_hour = pd.DataFrame(np.where(measured.to_numpy(), hour[:, None], np.nan),
                             columns=MEASURED, index=df.index)
    last_hour["patient_id"] = pid
    last_hour = last_hour.groupby("patient_id", sort=False)[MEASURED].ffill().to_numpy()
    cnt24 = _padded_rolling(measured.to_numpy().astype(float), starts, 24, ["sum"])["sum"]
    for j, v in enumerate(MEASURED):
        add(f"{v}_hrs_since", hour - last_hour[:, j], "process")
        add(f"{v}_cnt24", cnt24[:, j], "process")
    lab_meas = measured[LABS].to_numpy()
    add("n_labs_now", lab_meas.sum(1), "process")
    add("n_labs_24h", cnt24[:, [MEASURED.index(l) for l in LABS]].sum(1), "process")
    add("n_vitals_now", measured[VITALS].to_numpy().sum(1), "process")

    # --- values: rolling statistics of vitals over observed measurements
    vit = raw[ROLL_VITALS].to_numpy().astype(float)
    r6 = _padded_rolling(vit, starts, 6, ["mean", "std", "min", "max"])
    r24 = _padded_rolling(vit, starts, 24, ["mean"])
    ff_vit = ffilled[ROLL_VITALS]
    ff_vit_lag6 = ff_vit.groupby(pid, sort=False).shift(6).to_numpy()
    for j, v in enumerate(ROLL_VITALS):
        add(f"{v}_mean6", r6["mean"][:, j], "values")
        add(f"{v}_std6", r6["std"][:, j], "values")
        add(f"{v}_min6", r6["min"][:, j], "values")
        add(f"{v}_max6", r6["max"][:, j], "values")
        add(f"{v}_mean24", r24["mean"][:, j], "values")
        add(f"{v}_trend6", ff_vit[v].to_numpy() - ff_vit_lag6[:, j], "values")

    # --- values: change between the last two measured values of each lab
    for v in LABS:
        m = measured[v].to_numpy()
        delta = np.full(len(df), np.nan)
        obs = raw.loc[m, v]
        delta[m] = (obs - obs.groupby(pid[m], sort=False).shift(1)).to_numpy()
        delta = pd.Series(delta).groupby(pid, sort=False).ffill().to_numpy()
        add(f"{v}_delta", delta, "values")

    # --- values: derived ratios
    with np.errstate(divide="ignore", invalid="ignore"):
        add("ShockIndex", ffilled["HR"] / ffilled["SBP"], "values")
        add("BUN_Creatinine", ffilled["BUN"] / ffilled["Creatinine"], "values")
        add("SaO2_FiO2", ffilled["SaO2"] / ffilled["FiO2"], "values")

    # --- time / admin and demographics
    for v in DEMOGRAPHICS:
        add(v, df[v].to_numpy(), "time_admin" if v not in ("Age", "Gender") else "demographics")

    X = pd.DataFrame(feats, index=df.index)
    X = X.replace([np.inf, -np.inf], np.nan)
    X.attrs["families"] = families
    return X


def feature_families(columns) -> dict:
    """Recover the family of each feature column from its name."""
    fam = {}
    for c in columns:
        if c.endswith("_hrs_since") or c.endswith("_cnt24") or c.startswith("n_"):
            fam[c] = "process"
        elif c in ("ICULOS", "HospAdmTime", "Unit1", "Unit2"):
            fam[c] = "time_admin"
        elif c in ("Age", "Gender"):
            fam[c] = "demographics"
        else:
            fam[c] = "values"
    return fam
