"""Load the raw PSV files into one tidy table (one row per patient-hour)."""
import io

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
    """Concatenate all PSV bodies and parse once (much faster than 20k read_csv calls)."""
    files = sorted((RAW / SETS[hospital]).glob("p*.psv"))
    if not files:
        raise FileNotFoundError(f"No PSV files for hospital {hospital}; run scripts/download_data.sh")
    header, chunks, ids, lens = None, [], [], []
    for f in files:
        txt = f.read_bytes()
        nl = txt.index(b"\n")
        h = txt[:nl].decode().strip()
        assert header is None or h == header, f"unexpected header in {f}"
        header = h
        body = txt[nl + 1:].strip(b"\n") + b"\n"
        chunks.append(body)
        lens.append(body.count(b"\n"))
        ids.append(f.stem)
    df = pd.read_csv(io.BytesIO(b"".join(chunks)), sep="|", names=header.split("|"),
                     dtype=np.float32, na_values=["NaN"])
    assert len(df) == sum(lens)
    df.insert(0, "patient_id", np.repeat(ids, lens))
    df.insert(1, "hour", np.concatenate([np.arange(n, dtype=np.int16) for n in lens]))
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
