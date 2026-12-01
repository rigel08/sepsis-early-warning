"""PhysioNet/CinC Challenge 2019 normalized utility score.

Re-implementation of `compute_prediction_utility` from the official `evaluate_sepsis_score.py`
(https://github.com/physionetchallenges/evaluation-2019), vectorised per patient.
`reference_patient_utility` is a line-by-line port of the official loop, kept for tests.
"""
import numpy as np

DT_EARLY, DT_OPTIMAL, DT_LATE = -12, -6, 3
MAX_U_TP, MIN_U_FN, U_FP, U_TN = 1.0, -2.0, -0.05, 0.0


def reference_patient_utility(labels, predictions, dt_early=DT_EARLY, dt_optimal=DT_OPTIMAL,
                              dt_late=DT_LATE, max_u_tp=MAX_U_TP, min_u_fn=MIN_U_FN,
                              u_fp=U_FP, u_tn=U_TN):
    if np.any(labels):
        is_septic = True
        t_sepsis = np.argmax(labels) - dt_optimal
    else:
        is_septic = False
        t_sepsis = float("inf")
    n = len(labels)
    m_1 = float(max_u_tp) / float(dt_optimal - dt_early)
    b_1 = -m_1 * dt_early
    m_2 = float(-max_u_tp) / float(dt_late - dt_optimal)
    b_2 = -m_2 * dt_late
    m_3 = float(min_u_fn) / float(dt_late - dt_optimal)
    b_3 = -m_3 * dt_optimal
    u = np.zeros(n)
    for t in range(n):
        if t <= t_sepsis + dt_late:
            if is_septic and predictions[t]:
                if t <= t_sepsis + dt_optimal:
                    u[t] = max(m_1 * (t - t_sepsis) + b_1, u_fp)
                elif t <= t_sepsis + dt_late:
                    u[t] = m_2 * (t - t_sepsis) + b_2
            elif is_septic and not predictions[t]:
                if t <= t_sepsis + dt_optimal:
                    u[t] = 0
                elif t <= t_sepsis + dt_late:
                    u[t] = m_3 * (t - t_sepsis) + b_3
            elif not is_septic and predictions[t]:
                u[t] = u_fp
            elif not is_septic and not predictions[t]:
                u[t] = u_tn
    return np.sum(u)


def _patient_utility(labels, preds):
    n = len(labels)
    t = np.arange(n, dtype=float)
    preds = preds.astype(bool)
    if not labels.any():
        return U_FP * preds.sum()
    t_s = float(np.argmax(labels) - DT_OPTIMAL)
    m_1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY); b_1 = -m_1 * DT_EARLY
    m_2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL); b_2 = -m_2 * DT_LATE
    m_3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL); b_3 = -m_3 * DT_OPTIMAL
    d = t - t_s
    early = d <= DT_OPTIMAL
    late = (d > DT_OPTIMAL) & (d <= DT_LATE)
    u = np.zeros(n)
    u[preds & early] = np.maximum(m_1 * d[preds & early] + b_1, U_FP)
    u[preds & late] = m_2 * d[preds & late] + b_2
    u[~preds & late] = m_3 * d[~preds & late] + b_3
    return u.sum()


def normalized_utility(labels, preds, patient_index):
    """labels/preds: flat hourly arrays; patient_index: array of patient boundaries
    (start offsets, length n_patients + 1) for rows sorted by patient then hour."""
    obs = best = worst = 0.0
    for i in range(len(patient_index) - 1):
        s, e = patient_index[i], patient_index[i + 1]
        y = labels[s:e]
        n = e - s
        best_p = np.zeros(n, dtype=bool)
        if y.any():
            t_s = int(np.argmax(y)) - DT_OPTIMAL
            best_p[max(0, t_s + DT_EARLY):min(t_s + DT_LATE + 1, n)] = True
        obs += _patient_utility(y, preds[s:e])
        best += _patient_utility(y, best_p)
        worst += _patient_utility(y, np.zeros(n, dtype=bool))
    return (obs - worst) / (best - worst)


def boundaries(patient_ids) -> np.ndarray:
    """Start offsets of each contiguous patient block (+ final end)."""
    pid = np.asarray(patient_ids)
    change = np.flatnonzero(pid[1:] != pid[:-1]) + 1
    return np.concatenate([[0], change, [len(pid)]])
