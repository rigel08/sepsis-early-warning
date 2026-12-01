"""Evaluation metrics. All inputs are flat hourly arrays sorted by (patient, hour)."""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .utility import DT_EARLY, DT_LATE, DT_OPTIMAL, _patient_utility, boundaries


def per_patient_utility(y, pred, idx):
    """Observed / best / do-nothing utility per patient (so bootstrap is just re-summing)."""
    n_p = len(idx) - 1
    obs, best, worst = np.zeros(n_p), np.zeros(n_p), np.zeros(n_p)
    for i in range(n_p):
        s, e = idx[i], idx[i + 1]
        yy = y[s:e]
        n = e - s
        bp = np.zeros(n, dtype=bool)
        if yy.any():
            t_s = int(np.argmax(yy)) - DT_OPTIMAL
            bp[max(0, t_s + DT_EARLY):min(t_s + DT_LATE + 1, n)] = True
            worst[i] = _patient_utility(yy, np.zeros(n, dtype=bool))
            best[i] = _patient_utility(yy, bp)
        obs[i] = _patient_utility(yy, pred[s:e])
    return obs, best, worst


def utility_from_parts(obs, best, worst):
    return (obs.sum() - worst.sum()) / (best.sum() - worst.sum())


def best_threshold(y, p, idx, n_grid=60):
    """Threshold maximising normalized utility (chosen on validation only)."""
    qs = np.unique(np.quantile(p, np.linspace(0.70, 0.995, n_grid)))
    scores = [utility_from_parts(*per_patient_utility(y, p >= t, idx)) for t in qs]
    k = int(np.argmax(scores))
    return float(qs[k]), float(scores[k]), (qs, np.array(scores))


def ece(y, p, n_bins=10):
    """Expected calibration error with equal-frequency bins (robust under imbalance)."""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    err = 0.0
    for k in range(len(edges) - 1):
        m = b == k
        if m.any():
            err += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(err)


def reliability(y, p, n_bins=10):
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    return (np.array([p[b == k].mean() for k in range(len(edges) - 1)]),
            np.array([y[b == k].mean() for k in range(len(edges) - 1)]))


def alert_and_lead_time(y, alert, idx):
    """Patient-level view of a thresholded alarm.

    Clinical onset t_sepsis = first positive label + 6 h (challenge definition).
    A septic patient counts as detected if the first alert fires no later than t_sepsis + 3 h
    (the challenge's dt_late). Lead time = t_sepsis - first alert hour.
    Alert events are rising edges (alarm switching on); burden is per 24 patient-hours.
    """
    n_p = len(idx) - 1
    septic = np.zeros(n_p, bool)
    detected = np.zeros(n_p, bool)
    any_alert = np.zeros(n_p, bool)
    lead = np.full(n_p, np.nan)
    episode_lead = np.full(n_p, np.nan)
    onset_at_admission = np.zeros(n_p, bool)
    alarm_since_admission = np.zeros(n_p, bool)
    events = np.zeros(n_p)
    hours = np.diff(idx).astype(float)
    alert_hours = np.zeros(n_p)
    for i in range(n_p):
        s, e = idx[i], idx[i + 1]
        a = alert[s:e].astype(bool)
        yy = y[s:e]
        any_alert[i] = a.any()
        alert_hours[i] = a.sum()
        events[i] = a[0] + np.sum(a[1:] & ~a[:-1])
        if yy.any():
            septic[i] = True
            first_pos = int(np.argmax(yy))
            onset_at_admission[i] = first_pos == 0
            t_s = first_pos + 6
            if a.any():
                fa = int(np.argmax(a))
                if fa <= t_s + DT_LATE:
                    detected[i] = True
                    lead[i] = t_s - fa
                # alarm episode in progress at onset (or the last one starting <= onset+3 h):
                # how long had *that* warning been running? Unlike first-alert lead time, this
                # is not inflated by an alarm that has simply been on since admission.
                k = min(t_s + DT_LATE, len(a) - 1)
                while k >= 0 and not a[k]:
                    k -= 1
                if k >= 0:
                    while k > 0 and a[k - 1]:
                        k -= 1
                    episode_lead[i] = t_s - k
                    alarm_since_admission[i] = k == 0
    ns = ~septic
    late_onset = septic & ~onset_at_admission
    days_ns = hours[ns].sum() / 24
    return {
        "patient_sensitivity": float(detected[septic].mean()),
        "patient_sensitivity_onset_after_admission": float(detected[late_onset].mean()),
        "patient_specificity": float(1 - any_alert[ns].mean()),
        "alert_events_per_patient_day": float(events.sum() / (hours.sum() / 24)),
        "false_alert_events_per_nonseptic_patient_day": float(events[ns].sum() / days_ns),
        "fraction_hours_in_alert": float(alert_hours.sum() / hours.sum()),
        "median_lead_time_h": float(np.nanmedian(lead[late_onset])) if detected[late_onset].any() else float("nan"),
        "lead_time_iqr_h": [float(np.nanpercentile(lead[late_onset], 25)),
                            float(np.nanpercentile(lead[late_onset], 75))] if detected[late_onset].any() else None,
        "fraction_septic_alerted_ge6h_before_onset": float((lead[late_onset] >= 6).mean()),
        "median_episode_lead_h": float(np.nanmedian(episode_lead[late_onset & detected])) if detected[late_onset].any() else float("nan"),
        "fraction_detected_with_alarm_on_since_admission": float(alarm_since_admission[late_onset & detected].mean()) if detected[late_onset].any() else float("nan"),
        "n_septic": int(septic.sum()),
        "n_septic_onset_after_admission": int(late_onset.sum()),
        "_lead_times": lead[late_onset],
        "_episode_lead_times": episode_lead[late_onset & detected],
    }


def bootstrap_ci(y, p, alert, idx, n_boot=200, seed=0):
    """Patient-level bootstrap 95% CIs for AUROC, AUPRC, utility."""
    rng = np.random.default_rng(seed)
    obs, best, worst = per_patient_utility(y, alert, idx)
    n_p = len(idx) - 1
    starts, lens = idx[:-1], np.diff(idx)
    out = {"auroc": [], "auprc": [], "utility": []}
    for _ in range(n_boot):
        pick = rng.integers(0, n_p, n_p)
        L = lens[pick]
        offs = np.repeat(np.cumsum(L) - L, L)
        rows = np.repeat(starts[pick], L) + (np.arange(L.sum()) - offs)
        out["auroc"].append(roc_auc_score(y[rows], p[rows]))
        out["auprc"].append(average_precision_score(y[rows], p[rows]))
        out["utility"].append(utility_from_parts(obs[pick], best[pick], worst[pick]))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


def evaluate(y, p, threshold, patient_ids, p_cal=None, n_boot=200):
    """p: raw model score (ranking metrics, alarm threshold); p_cal: calibrated probability
    (Brier, ECE). Isotonic calibration is monotone, so the alarm is identical either way."""
    idx = boundaries(patient_ids)
    p_cal = p if p_cal is None else p_cal
    alert = p >= threshold
    obs, best, worst = per_patient_utility(y, alert, idx)
    res = {
        "n_patients": int(len(idx) - 1),
        "n_hours": int(len(y)),
        "positive_hour_rate": float(y.mean()),
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "utility": float(utility_from_parts(obs, best, worst)),
        "brier": float(brier_score_loss(y, p_cal)),
        "ece": ece(y, p_cal),
        "mean_predicted_risk": float(p_cal.mean()),
        "threshold": float(threshold),
    }
    res.update(alert_and_lead_time(y, alert, idx))
    if n_boot:
        res["ci95"] = bootstrap_ci(y, p, alert, idx, n_boot=n_boot)
    return res
