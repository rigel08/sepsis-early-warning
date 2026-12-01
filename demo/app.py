"""Interactive demo: replay a held-out ICU stay hour by hour.

    streamlit run demo/app.py

Uses demo/samples.parquet (exported by scripts/09_build_demo_samples.py), so it works from a
fresh clone without downloading the dataset. Research demo only, not for clinical use.
"""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
st.set_page_config(page_title="Worried Doctors: sepsis early-warning demo", layout="wide")


@st.cache_data
def load():
    return pd.read_parquet(HERE / "samples.parquet"), json.load(open(HERE / "config.json"))


df, cfg = load()
thr = cfg["threshold"]
SITE = {"test_A": "Hospital A (internal test)", "external_B": "Hospital B (external)"}

st.title("Worried Doctors")
st.caption("Does a sepsis model detect sepsis, or clinician suspicion? Replay a held-out ICU stay. "
           "LightGBM, 6-hour-ahead sepsis risk, PhysioNet/CinC 2019 data. **Research demo, not for clinical use.**")

with st.sidebar:
    site = st.radio("Hospital", list(SITE), format_func=SITE.get)
    order = ["septic, alerted", "septic, missed", "not septic, false alarm", "not septic, quiet"]
    kinds = [k for k in order if k in set(df.loc[df.split == site, "kind"])]
    kind = st.selectbox("Case type", kinds)
    pids = sorted(df.loc[(df.split == site) & (df.kind == kind), "patient_id"].unique())
    pid = st.selectbox("ICU stay", pids)
    st.markdown(f"Alarm threshold (frozen on hospital A validation): **{thr:.3f}**")

d = df[df.patient_id == pid].sort_values("hour").reset_index(drop=True)
onset = d["onset_hour"].iloc[0]
hour = st.slider("ICU hour", 0, int(d.hour.max()), int(min(d.hour.max(), (onset if pd.notna(onset) else 24))))
now = d[d.hour <= hour]
alerts = d.loc[d.risk >= thr, "hour"]
first_alert = int(alerts.iloc[0]) if len(alerts) else None

c1, c2, c3, c4 = st.columns(4)
c1.metric("Risk now", f"{now.risk.iloc[-1]:.2f}" + ("  🔔 ALERT" if now.risk.iloc[-1] >= thr else ""))
c2.metric("Sepsis onset (t_sepsis)", f"hour {int(onset)}" if pd.notna(onset) else "never septic")
c3.metric("First alert", f"hour {first_alert}" if first_alert is not None else "none")
ep = None
if pd.notna(onset):
    on = (d.risk >= thr).to_numpy()
    k = min(int(onset), len(on) - 1)
    if on[k]:
        while k > 0 and on[k - 1]:
            k -= 1
        ep = int(onset) - k
if ep is not None:
    c4.metric("Alarm running at onset since", f"{ep} h before")
elif pd.notna(onset) and first_alert is not None:
    c4.metric("First alert", f"{int(onset) - first_alert} h before onset")
else:
    c4.metric("Labs drawn this hour", int(now.n_labs_drawn.iloc[-1]))

XS = alt.Scale(domain=[0, int(d.hour.max())], nice=False)
base = alt.Chart(now).encode(x=alt.X("hour:Q", scale=XS, title="ICU hour"))
risk = base.mark_line(color="#2a6fdb").encode(y=alt.Y("risk:Q", scale=alt.Scale(domain=[0, 1]), title="risk score"))
rules = [alt.Chart(pd.DataFrame({"y": [thr]})).mark_rule(color="#c0392b", strokeDash=[4, 3]).encode(y="y:Q")]
if pd.notna(onset):
    rules.append(alt.Chart(pd.DataFrame({"x": [onset]})).mark_rule(color="black").encode(x="x:Q"))
    rules.append(alt.Chart(pd.DataFrame({"x": [onset - 6]})).mark_rule(color="grey", strokeDash=[2, 2]).encode(x="x:Q"))
labs = base.mark_bar(color="#e07b39", size=4).encode(y=alt.Y("n_labs_drawn:Q", title="labs drawn"))
st.subheader("Risk over time")
st.caption("Blue: risk. Red dashed: alarm threshold. Black: sepsis onset; grey dotted: 6 h before onset. "
           "Orange bars (lower chart): labs drawn each hour, i.e. how worried the care team looks.")
st.altair_chart(alt.layer(risk, *rules).properties(height=230), use_container_width=True)
st.altair_chart(labs.properties(height=90), use_container_width=True)

left, right = st.columns([1, 1])
with left:
    st.subheader(f"Top drivers at hour {hour}")
    drv = pd.DataFrame(json.loads(now.top_drivers.iloc[-1]), columns=["feature", "SHAP", "value", "family"])
    drv["family"] = drv["family"].map({"process": "measurement pattern", "values": "physiology",
                                       "time_admin": "time/admin", "demographics": "demographics"})
    st.dataframe(drv.style.format({"SHAP": "{:+.3f}", "value": "{:.2f}"}), hide_index=True, use_container_width=True)
    share = now.shap_process_share.iloc[-1]
    st.markdown(f"**{share:.0%}** of this hour's explanation (total |SHAP|) comes from *measurement-pattern* "
                "features (what was ordered and when), not from the measured values.")
with right:
    st.subheader("Vitals and labs (raw, as recorded)")
    vit = now.melt("hour", ["HR", "MAP", "Resp", "Temp"], "signal", "value").dropna()
    st.altair_chart(alt.Chart(vit).mark_line(point=alt.OverlayMarkDef(size=8)).encode(
        x=alt.X("hour:Q", scale=XS, title="ICU hour"), y=alt.Y("value:Q", title=None), color="signal:N")
        .properties(height=230), use_container_width=True)
