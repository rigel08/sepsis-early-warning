"""Load the raw PSV files into one tidy table (one row per patient-hour)."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .config import PROCESSED, RAW, LABEL

SETS = {"A": "training_setA", "B": "training_setB"}


def _read_psv(path):
    df = pd.read_csv(path, sep="|", dtype=np.float32)
    df.insert(0, "patient_id", path.stem)
    df.insert(1, "hour", np.arange(len(df), dtype=np.int16))
    return df


def load_raw(hospital: str) -> pd.DataFrame:
    files = sorted((RAW / SETS[hospital]).glob("p*.psv"))
    if not files:
        raise FileNotFoundError(f"No PSV files for hospital {hospital}; run scripts/download_data.sh")
    with ThreadPoolExecutor(8) as ex:
        frames = list(ex.map(_read_psv, files))
    df = pd.concat(frames, ignore_index=True)
    df.insert(1, "hospital", hospital)
    df[LABEL] = df[LABEL].astype(np.int8)
    return df


def build_hourly_table(force: bool = False) -> pd.DataFrame:
    out = PROCESSED / "hourly.parquet"
    if out.exists() and not force:
        return pd.read_parquet(out)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df = pd.concat([load_raw("A"), load_raw("B")], ignore_index=True)
    df["hospital"] = df["hospital"].astype("category")
    df.to_parquet(out, index=False)
    return df


def load_hourly() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "hourly.parquet")


def patient_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per patient: hospital, length of stay, septic flag, onset hour."""
    g = df.groupby("patient_id", sort=False)
    pt = pd.DataFrame({
        "hospital": g["hospital"].first().astype(str),
        "n_hours": g.size(),
        "septic": g[LABEL].max().astype(bool),
    })
    first_pos = df.loc[df[LABEL] == 1].groupby("patient_id", sort=False)["hour"].min()
    # clinical onset t_sepsis = first positive label + 6 h (challenge definition)
    pt["onset_hour"] = (first_pos + 6).reindex(pt.index)
    return pt
