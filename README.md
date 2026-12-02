# Worried Doctors

[![tests](https://github.com/rigel08/sepsis-early-warning/actions/workflows/tests.yml/badge.svg)](https://github.com/rigel08/sepsis-early-warning/actions/workflows/tests.yml)

**[▶ Try it live](https://rigel08.github.io/portfolio-site/demos/sepsis/)**: replay held-out ICU stays hour by hour in your browser, with the risk score, the alarm and the SHAP drivers (saved model outputs, not live inference).

**Does a sepsis early-warning model detect sepsis, or detect that the doctors are already worried?**

A 6-hour-ahead sepsis predictor on 40,336 ICU stays (PhysioNet/CinC Challenge 2019). It is
developed at one hospital and tested, frozen, at a second. It then asks what the model is
actually reading.

> **Not for clinical use.** Research and portfolio project. See the [model card](MODEL_CARD.md).

**Paper:** [*Sepsis or Worried Doctors?*](paper/worried_doctors.pdf), a short write-up of the main finding ([source](paper/worried_doctors.md), [number sources](paper/NUMBERS.md)).

![Is the model predicting sepsis, or predicting worried doctors?](results/figures/headline_variants.png)

![Demo: replaying a held-out ICU stay hour by hour, with risk score and labs drawn](assets/demo.gif)

## Headline finding

**A model that never sees a single lab or vital-sign value, only *when* things were measured,
predicts sepsis 6 hours ahead as well as a model that sees only the physiology (AUROC 0.783 vs
0.785 at the development hospital; paired difference −0.002, 95% CI −0.025 to +0.020).** That
measurement-pattern signal is also what breaks first at a new hospital. At hospital B it loses
twice as much AUROC as physiology does (−0.071 vs −0.034). Removing it from the full model costs
0.018 AUROC at home, but makes the model slightly *better* away: utility +0.014 (paired 95% CI
+0.003 to +0.025, excludes zero) and AUROC +0.005 (+0.000 to +0.012; the lower bound touches zero,
so treat the AUROC gain as borderline).

In this dataset a lab value exists only because a clinician ordered it. The ordering pattern is a
recording of clinician suspicion. The model learns it, it helps at home, and it does not travel.

| LightGBM variant (same protocol, same splits) | AUROC A | AUROC B | drop | Utility A | Utility B |
|---|---|---|---|---|---|
| (a) Full: values + missingness + measurement counts (182 features) | **0.838** | 0.772 | −0.066 | **0.454** | 0.258 |
| (b) Full minus measurement-pattern features (values imputed) | 0.820 | **0.777** | −0.042 | 0.419 | **0.272** |
| (b') Physiology only: imputed values, nothing else | 0.785 | 0.751 | −0.034 | 0.363 | 0.205 |
| (c) **Measurement pattern only**: no values, no demographics, no time | 0.783 | 0.711 | **−0.071** | 0.349 | 0.198 |

Patient-bootstrap CIs for every cell: [`results/shortcuts.md`](results/shortcuts.md). Paired
bootstrap differences (500 resamples): [`results/paired_differences.md`](results/paired_differences.md).

Three more pieces of evidence point the same way:

1. **SHAP.** About 23% of the full model's attribution goes to measurement-pattern features at both
   hospitals. The single most important feature is `FiO2_hrs_since`: hours since FiO2 was last
   charted, which in practice means "is this patient on supplemental oxygen or a ventilator".
2. **Alarms follow lab draws.** In the hour the alarm switches on, a lab was drawn 64% of the time,
   against 31% of hours overall at A (2.1×). At B the figures are 48% vs 25% (1.9×). Part of this is
   legitimate, since new labs bring new values. The next test separates the two.
3. **Workflow-change stress test.** I simulated a routine daily lab panel: each lab the patient
   already has is re-drawn once a day and *repeats its last value*. That adds 43% more lab values
   but zero new physiology. The full model's false alerts rise **12% at A and 16% at B**. The model
   without pattern features moves by 1–2%.

What the data does **not** show: that the pattern-only model fires *later*. Its alarms that are
running at onset started a median of 16 h before onset at A, the same as the full model. Physiology-only alarms
start later still (10 h). At B the pattern-only model does start later than the full model
(10 h vs 18 h), but physiology-only is later again (7 h). The worry signal is not just a late echo
of the diagnosis. Clinicians often start ordering early.

### Why this matters for deployment

- **The model is partly a mirror of the care team.** Where clinicians are already worried, it
  confirms them. Where they have not noticed, as in the cases early warning exists for, the
  measurement signal is absent and the model has less to go on.
- **Workflow changes break it silently.** A new lab protocol, a standing order set, a different
  EHR charting interface or a staffing change all alter *when* things are measured. None of these
  look like data drift in the vitals. Our stress test is mild (one daily panel) and still moves the
  false-alarm rate by 12–16%.
- **The label is entangled too.** Sepsis-3 onset in this dataset requires a *suspicion of
  infection* (cultures or antibiotics ordered) plus a SOFA rise computed from labs someone chose to
  order. EDA shows lab draws spike exactly at onset. A model can score well partly by predicting the
  actions that define its own label.
- **Fix suggested by this study:** either drop measurement-pattern features (cheap: −0.018 AUROC at
  home, better at a new site), or keep them but monitor ordering rates as a deployment-drift
  signal and re-validate after any workflow change.

This is the second shortcut finding in this series. In Level 3 (X-ray safety audit), a pneumonia
classifier was found attending to ECG electrode stickers. This series is about whether medical AI
can be trusted, and whether it is looking at the patient or at the care around the patient.

## Main results (frozen protocol)

Everything (isotonic calibration, alarm threshold that maximises utility) is fit on hospital A
validation and then frozen. 95% patient-level bootstrap CIs. Full table:
[`results/metrics.md`](results/metrics.md).

| | LightGBM, A test | LightGBM, B external | GRU, A test | GRU, B external |
|---|---|---|---|---|
| Hourly AUROC | **0.838** (0.817–0.859) | 0.772 (0.760–0.786) | 0.789 (0.768–0.812) | 0.697 (0.682–0.712) |
| Hourly AUPRC (prevalence 2.2% / 1.4%) | **0.116** (0.098–0.146) | 0.065 (0.059–0.074) | 0.094 | 0.046 |
| PhysioNet 2019 utility | **0.454** (0.399–0.501) | 0.258 (0.236–0.285) | 0.375 | 0.145 |
| ECE (A-calibrated) | 0.003 | 0.004 | 0.002 | 0.005 |
| Septic patients alerted by onset + 3 h | 93% | 72% | 80% | 42% |
| Non-septic patients never alerted | 50% | 66% | 63% | 85% |
| False alert events / non-septic patient-day | 0.67 | 0.38 | 0.41 | 0.15 |
| Share of hours with alarm on | 24% | 12% | 23% | 7% |
| Alarm episode running at onset started (median) | 16 h before | 18 h before | 20 h before | 9 h before |

- **External validation costs 0.066 AUROC and 43% of the utility.** Re-tuning the threshold on
  half of hospital B and testing on the other half barely helps (utility 0.275 → 0.280). The loss is
  in *ranking*, not in the threshold.
- **LightGBM beats the GRU** everywhere, and the gap widens externally. This is consistent with the
  challenge, where gradient boosting dominated. Both models had the same small tuning budget
  ([DECISIONS.md](DECISIONS.md) #17, #19).
- **The utility-optimal operating point is noisy.** The challenge utility penalises a false alarm
  at only 0.05 per hour, so its optimum alarms on a quarter of all ICU hours. The
  [burden curve](results/figures/alert_burden.png) shows the trade-off for a stricter threshold.
- **Two lead-time numbers, on purpose.** "First alert" lead time (median 33 h at A) is inflated by
  alarms that switch on early and off again. The lead time of the alarm *episode running at onset*
  (16 h) is the honest number.

| | |
|---|---|
| ![ROC and PR](results/figures/roc_pr.png) | ![Alarm burden](results/figures/alert_burden.png) |
| ![Calibration](results/figures/calibration.png) | ![Threshold and lead time](results/figures/threshold_and_lead_time.png) |

## Data and EDA

PhysioNet/Computing in Cardiology Challenge 2019, training sets A and B (open access; ODC-By 1.0).
Hourly vitals, labs and demographics for every ICU stay. Summary:
[`results/eda_summary.md`](results/eda_summary.md).

| | Hospital A | Hospital B |
|---|---|---|
| ICU stays / patient-hours | 20,336 / 790,215 | 20,000 / 761,995 |
| Septic stays | 1,790 (8.8%) | 1,142 (5.7%) |
| Positive hours (class imbalance) | 2.17% | 1.41% |
| Septic with positive label at admission | 11% | 20% |

- **80% of vital/lab cells are empty.** Labs are recorded in 5% of hours. The hospitals also chart
  differently: Chloride is ever measured in 97% of A stays but 8% of B stays, BaseExcess in 62% vs 3%,
  and EtCO2 never at A. Measurement-pattern features are hospital-specific by construction.
- **Lab ordering vs ICU-hour-matched non-septic patients:** at A, septic patients are *not*
  over-measured until onset itself (1.5×). At B they are over-measured for two days before (1.3–2.0×).
- **Septic records stop about 4 h after onset** (dataset construction), so post-onset behaviour cannot be
  studied.

![Missingness](results/figures/eda_missingness.png)
![Care-process signal](results/figures/eda_process_and_onset.png)

## Method

- **Splits:** hospital A split 70/15/15 by **patient** (stratified on ever-septic). All of
  hospital B is external and never touched for fitting, early stopping, calibration or threshold
  choice. A test asserts no patient crosses splits.
- **Target:** challenge `SepsisLabel` (1 from 6 h before Sepsis-3 onset), i.e. 6-hour-ahead prediction.
- **Features (182, all causal):** forward-filled vitals/labs; 6 h and 24 h rolling
  mean/std/min/max and 6 h trend of vitals; change between the last two values of each lab; shock
  index, BUN/creatinine, SaO2/FiO2; **measurement-pattern features**: hours since each variable was
  measured, measurements in the last 24 h, labs drawn this hour; age, sex, unit, hospital admission
  time, ICU hour. A test deletes the future and checks that no feature changes.
- **Models:** LightGBM (15 leaves, strong regularisation, early stopping on A-val) and a 2-layer
  causal GRU over hourly inputs (values, measured-flags, log hours-since-measured). Imbalance:
  positive weight √(neg/pos) ≈ 6.7, then isotonic recalibration.
- **Metrics:** hourly AUROC/AUPRC; the **official PhysioNet 2019 normalized utility**,
  re-implemented and unit-tested against a line-by-line port of the official scorer; calibration
  (ECE, reliability); alarm burden (alarm switch-ons per non-septic patient-day, share of hours
  alarming); lead time (first alert, and alarm episode at onset); patient-level bootstrap CIs.

Every judgement call, and why it was made, is in [DECISIONS.md](DECISIONS.md).

## Explainability

![SHAP](results/figures/shap_beeswarm.png)

SHAP share by feature family: physiology values 61%, measurement pattern 23%, time/admin
(ICU hour, hospital admission time, unit) 13–15%, demographics 2%. The same split holds at
both hospitals. ICU hour (`ICULOS`) is the second most important feature, and in many single stays it
dominates (see the demo), a timing shortcut related to the measurement one. Subgroup AUROC is in
[`results/shortcuts.md`](results/shortcuts.md). At B the weakest groups are age < 45 (0.75) and MICU (0.75).

## Failure modes and shortcut risks

1. **Clinician-suspicion shortcut.** Measurement timing carries as much signal as physiology at the
   development hospital and transfers worst. Mitigation: drop pattern features, or monitor
   ordering rates as a drift signal.
2. **Workflow sensitivity.** Simulated routine labs with no new information raise false alerts by
   12–16%. Any order-set, charting or staffing change needs re-validation.
3. **Label circularity.** Sepsis-3 onset is defined partly by clinician orders and lab-derived SOFA.
   Unrecognised sepsis is under-labelled, and the model inherits that blind spot.
4. **Time-in-ICU shortcut.** `ICULOS`/`HospAdmTime` carry 13–15% of attribution. Risk drifts with
   length of stay, partly because of how records were built and truncated.
5. **Site shift is a ranking problem.** Re-tuning the threshold locally does not recover external
   utility. A new site needs local retraining or at least local validation.
6. **Alarm fatigue at the "optimal" threshold.** Half of non-septic patients at A get at least one
   alert. The challenge utility undervalues false alarms relative to real ward costs.
7. **Hospital-specific charting.** EtCO2 never appears at A, and Chloride/BaseExcess are almost absent at
   B. Features that are informative at one site are structurally missing at another.
8. **Scope.** Two US hospital systems, ICU only, adults, retrospective. No prospective or silent-mode
   evaluation.

## Interactive demo

Replay a held-out ICU stay hour by hour. You see the risk score, the frozen alarm threshold, the
labs drawn each hour, sepsis onset, and the top SHAP drivers. It also shows how much of each
hour's explanation comes from measurement-pattern features.

```bash
streamlit run demo/app.py
```

It ships with 40 pre-scored held-out stays (`demo/samples.parquet`), so it runs from a fresh clone
without the dataset or a trained model.

| | |
|---|---|
| ![Demo: risk over time](results/figures/demo_risk.jpg) | ![Demo: SHAP drivers](results/figures/demo_drivers.jpg) |

## Reproduce

Tested on macOS (Apple Silicon, 8 GB RAM), Python 3.11, CPU only.

```bash
git clone <this repo> sepsis-early-warning && cd sepsis-early-warning
```

```bash
brew install libomp   # macOS only: LightGBM needs OpenMP
```

```bash
python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

```bash
./run_all.sh          # download (~300 MB) -> features -> models -> evaluation -> figures -> tests
```

`run_all.sh` runs these steps (each can also be run alone with `python scripts/<step>.py`):

| Step | Script | Writes |
|---|---|---|
| Download A and B (~300 MB, 40k files) | `scripts/download_data.sh` | `data/raw/` |
| Features and splits | `01_prepare.py` | `data/processed/` |
| EDA | `02_eda.py` | `results/eda_summary.md`, `figures/eda_*` |
| LightGBM | `03_train_gbm.py` | `checkpoints/gbm.txt` |
| GRU | `04_train_gru.py` | `checkpoints/gru.pt` |
| Main evaluation | `05_evaluate.py` | `results/metrics.*` |
| SHAP + feature-set variants | `06_explain_and_shortcuts.py` | `results/shortcuts.*` |
| Paired bootstrap | `07_paired_differences.py` | `results/paired_differences.*` |
| Workflow stress test | `08_workflow_stress_test.py` | `results/workflow_stress.*` |
| Demo samples | `09_build_demo_samples.py` | `demo/samples.parquet` |
| Headline figure | `10_headline_figure.py` | `figures/headline_variants.png` |
| Tests | `pytest -q tests` | |

**Verified from a fresh clone:** the whole pipeline after download took **21 minutes** on an
8 GB Apple Silicon Mac (CPU only). It reproduced every results table in this repo byte for byte,
and all 10 tests passed. Download time depends on the mirror: the script uses the AWS
open-data mirror when the `aws` CLI is installed (about 15–30 min here), otherwise physionet.org.

All randomness is seeded (`SEED = 2019`). The numbers in this README come from these scripts and
are stored in `results/`.

## Repository layout

```
src/sepsis/         data loading, causal features, splits, official utility, metrics, models
scripts/            numbered pipeline steps (see table above)
tests/              utility score vs official loop, feature causality, no patient leakage,
                    GRU causality, lead-time definitions
demo/               Streamlit app + 40 pre-scored held-out stays
results/            metrics tables (.md/.json) and figures
MODEL_CARD.md       intended use, data, metrics, limitations
DECISIONS.md        every design choice and why
```

## Data licence and citation

Data: PhysioNet/CinC Challenge 2019, Open Data Commons Attribution License v1.0.
Reyna MA, Josef CS, Jeter R, Shashikumar SP, Westover MB, Nemati S, Clifford GD, Sharma A.
*Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge
2019.* Critical Care Medicine 48(2):210–217, 2020. Goldberger AL et al., *PhysioBank,
PhysioToolkit, and PhysioNet*, Circulation 101(23):e215–e220, 2000.
