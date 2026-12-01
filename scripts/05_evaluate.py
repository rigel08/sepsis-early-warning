"""Evaluate GBM and GRU: internal (A test) vs external (hospital B).

Frozen protocol: isotonic calibrator and alarm threshold (max utility) are both fit on the
hospital A validation split only, then applied unchanged to A-test and B. A separate,
clearly-labelled analysis asks what local re-tuning on half of B would buy.
"""
import json

import _path  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import precision_recall_curve, roc_curve

from sepsis.config import FIGURES, PROCESSED, RESULTS, SEED
from sepsis.metrics import (alert_and_lead_time, best_threshold, evaluate, per_patient_utility,
                            reliability, utility_from_parts)
from sepsis.utility import boundaries

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9})
MODELS = {"gbm": "LightGBM", "gru": "GRU"}
SITE = {"test_A": "Internal test (hospital A)", "external_B": "External (hospital B)"}
COL = {"test_A": "#2a78d6", "external_B": "#eb6834"}
LS = {"gbm": "-", "gru": "--"}


def arrays(d):
    return d["SepsisLabel"].to_numpy(), d["p"].to_numpy(), d["patient_id"].to_numpy()


results, curves = {}, {}
for key, name in MODELS.items():
    pred = pd.read_parquet(PROCESSED / f"pred_{key}.parquet")
    pred = pred.sort_values(["patient_id", "hour"], kind="stable")
    by = {s: pred[pred.split == s] for s in ["val", "test_A", "external_B"]}
    yv, pv, idv = arrays(by["val"])
    iso = IsotonicRegression(out_of_bounds="clip").fit(pv, yv)
    thr, val_u, (grid, ugrid) = best_threshold(yv, pv, boundaries(idv))
    print(f"{name}: threshold {thr:.4f} (val utility {val_u:.3f})")
    res = {"threshold": thr, "val_utility": val_u}
    curves[key] = {"grid": grid, "ugrid": ugrid, "thr": thr}
    for s in ["test_A", "external_B"]:
        y, p, pid = arrays(by[s])
        r = evaluate(y, p, thr, pid, p_cal=iso.predict(p), n_boot=200)
        curves[key][s] = {"y": y, "p": p, "p_cal": iso.predict(p), "pid": pid,
                          "lead": r.pop("_lead_times"), "episode": r.pop("_episode_lead_times")}
        res[s] = r
        print(f"  {s}: AUROC {r['auroc']:.3f} AUPRC {r['auprc']:.3f} utility {r['utility']:.3f} "
              f"sens {r['patient_sensitivity']:.2f} false alerts/day {r['false_alert_events_per_nonseptic_patient_day']:.2f}")

    # --- local re-tuning: does picking the threshold on hospital B data fix the gap?
    yB, pB, idB = arrays(by["external_B"])
    pats = np.unique(idB)
    rng = np.random.default_rng(SEED)
    tune = set(rng.choice(pats, len(pats) // 2, replace=False))
    mt = np.array([q in tune for q in idB])
    thr_B, _, _ = best_threshold(yB[mt], pB[mt], boundaries(idB[mt]))
    ev_idx = boundaries(idB[~mt])
    u_frozen = utility_from_parts(*per_patient_utility(yB[~mt], pB[~mt] >= thr, ev_idx))
    u_local = utility_from_parts(*per_patient_utility(yB[~mt], pB[~mt] >= thr_B, ev_idx))
    a_f = alert_and_lead_time(yB[~mt], pB[~mt] >= thr, ev_idx)
    a_l = alert_and_lead_time(yB[~mt], pB[~mt] >= thr_B, ev_idx)
    res["B_local_retune"] = {
        "threshold_A": thr, "threshold_B_half": thr_B,
        "utility_frozen_A_threshold": u_frozen, "utility_B_tuned_threshold": u_local,
        "sens_frozen": a_f["patient_sensitivity"], "sens_local": a_l["patient_sensitivity"],
        "false_alerts_day_frozen": a_f["false_alert_events_per_nonseptic_patient_day"],
        "false_alerts_day_local": a_l["false_alert_events_per_nonseptic_patient_day"],
    }
    print(f"  B re-tune: utility {u_frozen:.3f} (A threshold) -> {u_local:.3f} (B-tuned)")
    results[key] = res

json.dump(results, open(RESULTS / "metrics.json", "w"), indent=1)

# ------------------------------------------------------------------ markdown table


def fmt(r, k, d=3):
    v = r[k]
    ci = r.get("ci95", {}).get(k)
    return f"{v:.{d}f} ({ci[0]:.{d}f}–{ci[1]:.{d}f})" if ci else f"{v:.{d}f}"


rows = []
for key, name in MODELS.items():
    for s in ["test_A", "external_B"]:
        r = results[key][s]
        rows.append({
            "model": name, "test set": SITE[s],
            "AUROC": fmt(r, "auroc"), "AUPRC": fmt(r, "auprc"), "Utility": fmt(r, "utility"),
            "ECE": f"{r['ece']:.4f}", "Brier": f"{r['brier']:.4f}",
            "septic pts alerted": f"{100*r['patient_sensitivity']:.0f}%",
            "non-septic pts never alerted": f"{100*r['patient_specificity']:.0f}%",
            "false alerts / non-septic pt-day": f"{r['false_alert_events_per_nonseptic_patient_day']:.2f}",
            "hours in alert": f"{100*r['fraction_hours_in_alert']:.1f}%",
            "first-alert lead, median (IQR) h": f"{r['median_lead_time_h']:.0f} ({r['lead_time_iqr_h'][0]:.0f}–{r['lead_time_iqr_h'][1]:.0f})",
            "alarm-episode-at-onset lead, median h": f"{r['median_episode_lead_h']:.0f}",
            "detected with alarm on since admission": f"{100*r['fraction_detected_with_alarm_on_since_admission']:.0f}%",
            "alerted ≥6 h before onset": f"{100*r['fraction_septic_alerted_ge6h_before_onset']:.0f}%",
        })
tab = pd.DataFrame(rows)
rt = pd.DataFrame([{"model": MODELS[k], **{kk: (round(v, 4) if isinstance(v, float) else v)
                                           for kk, v in results[k]["B_local_retune"].items()}}
                   for k in MODELS])
(RESULTS / "metrics.md").write_text(
    "# Main results (generated by scripts/05_evaluate.py)\n\n"
    "Threshold and isotonic calibration fit on hospital A validation only. 95% patient-level "
    "bootstrap CIs (200 resamples) in brackets.\n\n" + tab.to_markdown(index=False) +
    "\n\n## Hospital B: frozen A threshold vs threshold re-tuned on half of B "
    "(evaluated on the other half)\n\n" + rt.to_markdown(index=False) + "\n")
print(tab.to_string())

# ------------------------------------------------------------------ figures
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
for key, name in MODELS.items():
    for s in ["test_A", "external_B"]:
        c = curves[key][s]
        fpr, tpr, _ = roc_curve(c["y"], c["p"])
        pr, rc, _ = precision_recall_curve(c["y"], c["p"])
        r = results[key][s]
        axes[0].plot(fpr, tpr, LS[key], color=COL[s], lw=1.3, label=f"{name}, {s} ({r['auroc']:.3f})")
        axes[1].plot(rc, pr, LS[key], color=COL[s], lw=1.3, label=f"{name}, {s} ({r['auprc']:.3f})")
axes[0].plot([0, 1], [0, 1], color="grey", lw=0.6)
axes[0].set(xlabel="false positive rate (hours)", ylabel="true positive rate", title="ROC (hourly)")
axes[1].set(xlabel="recall (hours)", ylabel="precision", title="Precision-recall (hourly)")
for ax in axes:
    ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(FIGURES / "roc_pr.png"); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
for ax, key in zip(axes, MODELS):
    for s in ["test_A", "external_B"]:
        c = curves[key][s]
        mp, fo = reliability(c["y"], c["p"], 15)
        ax.plot(mp, fo, "o:", ms=3, color=COL[s], alpha=0.5, label=f"{s}, raw score")
        mp, fo = reliability(c["y"], c["p_cal"], 15)
        ax.plot(mp, fo, "o-", ms=3, color=COL[s], label=f"{s}, A-calibrated")
    lim = 0.35
    ax.plot([0, lim], [0, lim], color="grey", lw=0.6)
    ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="predicted risk", ylabel="observed positive rate",
           title=f"Calibration: {MODELS[key]}")
    ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(FIGURES / "calibration.png"); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
for key, name in MODELS.items():
    c = curves[key]
    axes[0].plot(c["grid"], c["ugrid"], LS[key], color="k", label=name)
    axes[0].axvline(c["thr"], color="grey", lw=0.6, ls=LS[key])
    if key == "gbm":
        xs = np.arange(0, 73)
        for s in ["test_A", "external_B"]:
            first = c[s]["lead"][~np.isnan(c[s]["lead"])]
            epi = c[s]["episode"]
            axes[1].plot(xs, [(first >= x).mean() for x in xs], ":", color=COL[s], lw=1.5,
                         label=f"{SITE[s]}: first alert")
            axes[1].plot(xs, [(epi >= x).mean() for x in xs], "-", color=COL[s], lw=2,
                         label=f"{SITE[s]}: alarm episode running at onset")
axes[0].set(xlabel="alarm threshold (raw score)", ylabel="normalized utility",
            title="Threshold choice on A validation")
axes[0].legend(frameon=False)
axes[1].axvline(6, color="grey", lw=0.8, ls="--")
axes[1].set(xlabel="hours before sepsis onset", ylabel="share of detected septic patients",
            title="LightGBM: how early did the warning start?", ylim=(0, 1), xlim=(0, 72))
axes[1].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(FIGURES / "threshold_and_lead_time.png"); plt.close(fig)

# alert burden vs patient sensitivity across thresholds (GBM)
fig, ax = plt.subplots(figsize=(5.2, 4))
for key, name in MODELS.items():
    for s in ["test_A", "external_B"]:
        c = curves[key][s]
        idx = boundaries(c["pid"])
        ts = np.quantile(c["p"], np.linspace(0.80, 0.995, 14))
        pts = [alert_and_lead_time(c["y"], c["p"] >= t, idx) for t in ts]
        ax.plot([q["false_alert_events_per_nonseptic_patient_day"] for q in pts],
                [q["patient_sensitivity"] for q in pts], LS[key], color=COL[s], lw=1.2,
                label=f"{name}, {s}")
        r = results[key][s]
        ax.plot(r["false_alert_events_per_nonseptic_patient_day"], r["patient_sensitivity"], "o",
                color=COL[s], ms=5)
ax.set(xlabel="false alert events per non-septic patient-day", ylabel="septic patients alerted",
       title="Alarm burden vs detection (dots = frozen threshold)")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(FIGURES / "alert_burden.png"); plt.close(fig)
print("wrote results/metrics.json, results/metrics.md and figures")
