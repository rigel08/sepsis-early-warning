# Model card: Worried Doctors sepsis early-warning model (LightGBM)

> **Not for clinical use.** This is a research and portfolio project, not a medical device. It
> has not been prospectively validated, reviewed by a regulator, or tested in any clinical workflow.

## Model details
- **Task:** at every ICU hour, score the risk that the patient will meet the Sepsis-3 onset
  definition within the next 6 hours. The target is the PhysioNet/CinC 2019 `SepsisLabel`, which is 1 from
  `t_sepsis − 6 h` onward.
- **Main model:** LightGBM, 182 causal features (forward-filled vitals/labs, rolling vitals
  statistics, lab deltas, missingness/measurement-count features, demographics, ICU time),
  15 leaves, early-stopped at 522 rounds. Positive class weighted √(neg/pos) ≈ 6.7. Isotonic
  calibration on hospital A validation.
- **Comparison model:** 2-layer unidirectional GRU (128 hidden) over 108 per-hour inputs.
- **Alarm rule:** alert when score ≥ 0.117, the threshold that maximises the challenge utility on
  hospital A validation. Frozen for all test sets.

## Intended use (research only)
Studying how ICU early-warning models behave under hospital shift, and whether they read
physiology or clinician behaviour. Not intended to inform any patient's care.

## Data
PhysioNet/Computing in Cardiology Challenge 2019, training sets A and B (open access, ODC-By 1.0):
40,336 ICU stays, 1.55M patient-hours, two US hospital systems.
- **Development:** hospital A (20,336 stays), split by patient 70/15/15 into train/validation/test.
- **External test:** all of hospital B (20,000 stays). Never used for any fitting or selection.
- Sepsis prevalence: 8.8% of stays at A, 5.7% at B. Positive hours: 2.2% at A, 1.4% at B.

## Metrics (LightGBM; 95% patient-bootstrap CIs)
| | Internal test (A) | External (B) |
|---|---|---|
| Hourly AUROC | 0.838 (0.817–0.859) | 0.772 (0.760–0.786) |
| Hourly AUPRC | 0.116 (0.098–0.146) | 0.065 (0.059–0.074) |
| PhysioNet utility | 0.454 (0.399–0.501) | 0.258 (0.236–0.285) |
| Septic patients alerted (≤ onset + 3 h) | 93% | 72% |
| Non-septic patients never alerted | 50% | 66% |
| False alert events per non-septic patient-day | 0.67 | 0.38 |
| ECE (A-calibrated) | 0.003 | 0.004 |

Full tables: [`results/metrics.md`](results/metrics.md). Shortcut analysis:
[`results/shortcuts.md`](results/shortcuts.md), [`results/paired_differences.md`](results/paired_differences.md).

## Known limitations and risks
1. **Reads clinician behaviour, not only physiology.** About a quarter of the model's SHAP
   attribution goes to *when* things were measured. Its single most important feature is the
   hours since FiO2 was last charted. A model given only the measurement pattern, and no values at all,
   matches a physiology-only model at the development hospital (AUROC 0.783 vs 0.785).
2. **Does not transfer cleanly.** AUROC falls by 0.066 and utility by 0.196 at hospital B.
   Re-tuning the alarm threshold on B data does not recover it. The loss is in ranking.
3. **Sensitive to workflow changes.** Simulated routine daily labs carry no new information, yet
   they increase the full model's false alerts by 12–16%. See the README.
4. **Alarm burden at the utility-optimal threshold is high.** At A, the alarm is on for 24% of all patient-hours,
   and half of non-septic patients are alerted at least once. The challenge utility rewards
   aggressive alerting. A real deployment would need a stricter operating point.
5. **The label is itself partly clinician behaviour.** Sepsis-3 onset needs a *suspicion of
   infection* (cultures/antibiotics ordered) plus a SOFA rise computed from labs that someone
   chose to order. Unrecognised sepsis without these orders is invisible to the label.
6. **Septic records end about 4 h after onset** in this dataset, so behaviour after onset cannot be
   evaluated. The data covers two US hospital systems only (the challenge's third hospital
   was never released). It does not represent other countries, paediatrics, or wards outside the ICU.
7. **Subgroups:** at B, AUROC varies from 0.75 (age < 45, MICU) to 0.80. At A the range is 0.82–0.90. See
   [`results/shortcuts.md`](results/shortcuts.md).

## Ethical considerations
False alarms cost nurse time and cause alarm fatigue. Missed alarms can delay antibiotics. A model
that keys on clinician concern may add little to what the team already knows. It may also fail
silently where clinicians under-recognise sepsis, which could widen existing care gaps.
