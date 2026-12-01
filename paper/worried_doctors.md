<div class="title-block" markdown="1">

# Sepsis or Worried Doctors? Measurement-Process Signals Help a Sepsis Early-Warning Model at Home but Do Not Transfer Across Hospitals

<p class="author">Srihith Rao Eravelli<br><span class="affil">Woxsen University</span></p>

<p class="note">Preprint draft, December 2026. Code and all result tables: <code>github.com/rigel08/sepsis-early-warning</code>. Not for clinical use.</p>

</div>

<div class="abstract" markdown="1">

**Abstract.** In an ICU record, a lab value exists only because a clinician ordered it, so *when* things are measured partly records what the care team already suspects. We ask how much a 6-hour-ahead sepsis early-warning model relies on this measurement process, and whether that reliance survives a move to a new hospital. On the PhysioNet/CinC 2019 data (40,336 ICU stays, two US hospital systems), we develop LightGBM models at hospital A and test them on all of hospital B with calibration and alarm threshold frozen, comparing four feature sets under one protocol with paired patient-level bootstrap. A model that never sees a lab or vital-sign value, only measurement timing and counts, **matches a physiology-only model at the development hospital** (AUROC 0.783 vs 0.785; paired Δ −0.002, 95% CI −0.025 to +0.020). It is also **the signal that transfers worst**: at hospital B it loses 0.071 AUROC, against 0.034 for physiology only. Removing measurement-pattern features from the full model costs 0.018 AUROC at home but improves external utility (+0.014, 95% CI +0.003 to +0.025). In a simulated workflow change that adds routine daily labs carrying no new physiology, **the full model's false alerts rise 12% at A and 16% at B**; without pattern features they move 1–2%. Building on prior work on healthcare-process bias, these results show measurement-process signals to be a large, site-specific and fragile source of sepsis-model performance.

<p class="kw"><b>Keywords:</b> sepsis prediction, external validation, shortcut learning, informative missingness, healthcare-process bias, dataset shift</p>

</div>

<figure class="wide teaser">
<img src="figures/headline_variants_notitle.png" alt="Feature-set variants at hospital A and B, and workflow stress test">
<figcaption><b>Figure 1.</b> Is the model predicting sepsis, or predicting worried doctors? Left and centre: hourly AUROC and PhysioNet utility for four LightGBM feature-set variants trained under one protocol, at the development hospital (A) and the external hospital (B). Right: change in false alerts per non-septic patient-day after adding simulated routine daily labs that repeat the last value.</figcaption>
</figure>

## 1 Introduction

Sepsis early-warning systems are among the most widely deployed clinical prediction models, and among the most criticised. A proprietary model used in hundreds of US hospitals showed a hospitalization-level AUROC of 0.63 in an independent external validation, well below its developer's reported performance [1]. A recurring explanation for such gaps is that models trained on electronic health records (EHRs) learn the care process as well as the patient: which tests were ordered, how often, and when [2, 3]. In an intensive care unit, a lactate value appears in the record because a clinician was worried enough to order it.

This creates a specific question for sepsis prediction. Is the model detecting sepsis, or detecting that the doctors are already worried? The distinction matters for deployment. A model that mostly reads clinician concern adds little where clinicians have already noticed. It may also be quiet in exactly the cases early warning exists for, and it can break when ordering habits change, for example under a new order set or charting interface.

We study this question on the PhysioNet/Computing in Cardiology Challenge 2019 data [4], which provides hourly ICU records from two hospital systems and a 6-hour-ahead sepsis label based on Sepsis-3 [5]. Our contribution is not the idea that measurement patterns are informative, which is well established [2, 3, 6–9]. It is a careful, externally validated test of how much of a sepsis model's performance comes from that channel and how that part behaves at a new hospital:

1. **Feature-set variants under one protocol.** We train full, pattern-removed, physiology-only and pattern-only LightGBM models with identical hyper-parameters, calibration and threshold rules, and compare them with paired patient-level bootstrap differences at both hospitals.
2. **External validation with everything frozen.** Hospital B is never used for fitting, early stopping, calibration or threshold choice.
3. **A workflow stress test.** We add simulated routine lab draws that repeat the last known value. This changes only the measurement pattern, not the physiology, and isolates how sensitive each model is to a change in workflow.
4. **Honest lead-time reporting.** We separate first-alert lead time from the lead time of the alarm episode actually running at onset.

## 2 Related work

**Healthcare-process bias.** Agniel, Kohane and Weber showed, across 272 common laboratory tests at two Boston hospitals, that the timing and presence of test orders predicted three-year survival, often better than the test results themselves [2]. They argued that EHR data record clinical workflow as well as patient physiology. Beaulieu-Jones et al. found that deep models trained only on clinician-initiated billing data from the first day of admission approached full-EHR benchmarks for mortality and length of stay. They asked whether such models stand on, or merely look over, the shoulders of clinicians [3]. Our study asks the same question for a time-resolved sepsis model and adds an external hospital and a controlled perturbation.

**Informative missingness.** Lipton, Kale and Wetzel showed that missingness indicators alone can predict diagnoses in paediatric ICU time series, sometimes better than the measured values [6]. Che et al. built masking and time-since-observation directly into a recurrent model (GRU-D) and showed that missingness patterns carry label information [7]. Sharafoddini et al. found that the absence of ICU lab measurements has predictive power beyond the measured values [8]. This literature mostly treats informative missingness as a resource to exploit. We treat it as a potential shortcut and test whether it transfers.

**Shortcut learning and dataset shift.** Geirhos et al. describe shortcut learning as decision rules that perform well on standard benchmarks but fail to transfer to more challenging test conditions [9]. In medical imaging, Zech et al. showed that pneumonia classifiers could identify the source hospital of a radiograph and generalised unevenly across sites [10]. Finlayson et al. list changes in clinical behaviour and technology, such as new order sets or software, as common causes of dataset shift in deployed clinical AI [11]. Our stress test is a small, concrete instance of that category.

**Sepsis prediction and its label.** The PhysioNet 2019 challenge attracted 104 teams. It concluded that algorithms can predict sepsis hours before clinical recognition, but that generalisation across hospital systems remains a challenge [4]. Its label follows Sepsis-3 [5]: onset requires a suspicion of infection, operationalised in EHR data as cultures and antibiotics ordered together [12], plus an acute rise in SOFA score computed from laboratory values. The label is therefore itself partly defined by clinician actions. We return to this in the discussion.

## 3 Data

We use training sets A and B of the PhysioNet/CinC 2019 challenge [4, 13] (open access, ODC-By 1.0). Each ICU stay has hourly vital signs, laboratory values and demographics, with a binary `SepsisLabel` that becomes 1 six hours before Sepsis-3 onset. The challenge's third hospital was never released. Table 1 summarises the cohort.

<div class="tbl" markdown="1">

**Table 1.** Cohort. Hospital A is split by patient 70/15/15 (stratified on ever-septic). All of hospital B is an external test set.

| | Hospital A | Hospital B |
|---|---|---|
| ICU stays / patient-hours | 20,336 / 790,215 | 20,000 / 761,995 |
| Septic stays | 1,790 (8.8%) | 1,142 (5.7%) |
| Positive hours | 2.17% | 1.41% |
| Septic with positive label at admission | 11% | 20% |
| Split (stays) | train 14,235 · val 3,050 · test 3,051 | external 20,000 |

</div>

Overall, 80.1% of vital-sign and laboratory cells are empty. Labs are measured in 5.2% of hours on average, vitals in 67.6%. The two hospitals chart very differently. Chloride is ever measured in 97.3% of stays at A but 8.1% at B, BaseExcess in 62.2% vs 2.8%, and EtCO2 never appears at A. Measurement-pattern features are therefore hospital-specific by construction. Septic records end a median of 4 hours after onset, so behaviour after onset cannot be studied.

Figure 2 compares lab ordering in septic patients with non-septic patients at the same hospital and ICU hour. At A, septic patients are not measured more than their matched peers until onset itself, when the ratio rises to 1.52. At B they are measured more throughout the two days before onset (ratio 1.31–1.44 from 48 to 7 hours before), and most in the final six hours (1.95).

<figure>
<img src="../results/figures/eda_process_and_onset.png" alt="Lab ordering ratio around sepsis onset">
<figcaption><b>Figure 2.</b> Left: labs drawn per hour by septic patients, divided by the mean for non-septic patients at the same hospital and ICU hour (1.0 = no difference). Dashed line: label turns on (6 h before onset). Right: distribution of the ICU hour of onset.</figcaption>
</figure>

## 4 Methods

**Features.** All 182 features are strictly causal and use only hours up to the current hour. A unit test deletes the future and checks that no feature changes. They comprise forward-filled vitals and labs; 6 h and 24 h rolling mean, standard deviation, minimum and maximum of vitals, and their 6 h trend; the change between the last two values of each lab; shock index, BUN/creatinine and SaO2/FiO2 ratios; age, sex, ICU unit, hospital admission time and ICU hour; and **measurement-pattern features**: hours since each variable was last measured, number of measurements in the last 24 h, and number of labs drawn in the current hour.

**Models.** The main model is LightGBM [14] with 15 leaves, at least 2,000 samples per leaf, feature fraction 0.4 and L2 penalty 10. It was chosen among three configurations on hospital A validation AUROC (0.845) and early-stopped at 522 rounds. Because hours from the same patient are near-duplicates, stronger regularisation helped. The comparison model is a two-layer unidirectional GRU [15] with 128 hidden units over 108 hourly inputs (last values, measured flags, log hours since measurement, demographics), with learning rate 3×10⁻⁴ chosen from two values. Both use a positive-class weight of √(neg/pos) ≈ 6.7. The tuning budget was deliberately small and identical across variants.

**Frozen calibration and threshold.** Scores are recalibrated with isotonic regression on A validation. The alarm threshold (0.117 for LightGBM) maximises the official challenge utility on A validation [4]. Both are then frozen for the A test set and hospital B. Our vectorised utility implementation is unit-tested against a line-by-line port of the official scorer.

**Feature-set variants.** All four variants use the same hyper-parameters, early stopping, calibration and threshold rule. (a) **Full**: all 182 features. (b) **Pattern removed**: values imputed with training medians, plus demographics and time; all missingness and count features removed (111 features). (b′) **Physiology only**: imputed values and nothing else (105). (c) **Pattern only**: hours-since-measured, 24 h counts and labs drawn this hour. It has no values, demographics or time (71). Variant (b) is not perfectly pattern-free: a forward-filled value still changes in the hour a new measurement arrives, and lab deltas exist only after a re-draw. This residual leak means (b) understates what a fully pattern-free model would lose.

**Metrics and uncertainty.** We report hourly AUROC and AUPRC, the normalised PhysioNet utility, expected calibration error (ECE), the share of septic patients alerted by onset + 3 h, alarm burden as alarm switch-ons per non-septic patient-day, and two lead times (Section 5.5). Confidence intervals resample patients, not hours: 200 resamples for the main table and 100 for the variants. Differences between variants are computed with a **paired** bootstrap of 500 resamples, scoring both variants on the same resampled patients.

**SHAP.** We compute TreeSHAP values [16, 17] for the full model and sum mean |SHAP| by feature family: physiology values, measurement pattern, time/administrative, demographics.

**Workflow stress test.** We simulate a standing order: every lab the patient already has is re-drawn once a day (ICU hours 6, 30, 54, …) and the new draw *repeats the last known value*. Across the held-out patients this adds 43% more lab values (34% at A, 45% at B) but no new physiological information. Features are recomputed and models are scored with frozen thresholds. A model that reads physiology should not move. A model that reads the measurement pattern should.

## 5 Results

### 5.1 Main results and external drop

<div class="tbl" markdown="1">

**Table 2.** Main results with frozen calibration and threshold. 95% patient-bootstrap CIs (200 resamples).

| | LightGBM A test | LightGBM B external | GRU A test | GRU B external |
|---|---|---|---|---|
| Hourly AUROC | **0.838** (0.817–0.859) | 0.772 (0.760–0.786) | 0.789 (0.768–0.812) | 0.697 (0.682–0.712) |
| Hourly AUPRC | **0.116** (0.098–0.146) | 0.065 (0.059–0.074) | 0.094 (0.082–0.123) | 0.046 (0.040–0.056) |
| PhysioNet utility | **0.454** (0.399–0.501) | 0.258 (0.236–0.285) | 0.375 (0.325–0.425) | 0.145 (0.120–0.167) |
| ECE | 0.003 | 0.004 | 0.002 | 0.005 |
| Septic patients alerted (≤ onset + 3 h) | 93% | 72% | 80% | 42% |
| Non-septic patients never alerted | 50% | 66% | 63% | 85% |
| False alerts / non-septic patient-day | 0.67 | 0.38 | 0.41 | 0.15 |
| Share of hours with alarm on | 23.8% | 12.4% | 22.6% | 7.4% |

</div>

LightGBM outperforms the GRU at both hospitals, and the gap widens externally (Table 2). Moving to hospital B costs LightGBM 0.066 AUROC and 0.196 utility (43% of its home utility). Calibration remains good (ECE 0.004). The loss is in ranking, not in the operating point. Re-tuning the threshold on a random half of B and evaluating on the other half changes utility only from 0.275 to 0.280. At the utility-optimal threshold the alarm is on in 23.8% of hours at A and half of non-septic patients are alerted at least once. The challenge utility weights false alarms lightly, so a real deployment would need a stricter operating point.

### 5.2 Feature-set variants

<div class="tbl" markdown="1">

**Table 3.** LightGBM feature-set variants under an identical protocol. 95% patient-bootstrap CIs (100 resamples).

| Variant | # feat. | AUROC A | AUROC B | Drop | Utility A | Utility B |
|---|---|---|---|---|---|---|
| (a) Full | 182 | **0.838** (0.820–0.859) | 0.772 (0.757–0.786) | −0.066 | **0.454** (0.399–0.502) | 0.258 (0.236–0.286) |
| (b) Pattern removed | 111 | 0.820 (0.798–0.842) | **0.777** (0.763–0.790) | −0.042 | 0.419 (0.365–0.461) | **0.272** (0.252–0.300) |
| (b′) Physiology only | 105 | 0.785 (0.759–0.811) | 0.751 (0.738–0.764) | −0.034 | 0.363 (0.299–0.411) | 0.205 (0.180–0.234) |
| (c) Pattern only | 71 | 0.783 (0.763–0.806) | 0.711 (0.701–0.725) | **−0.071** | 0.349 (0.291–0.396) | 0.198 (0.173–0.223) |

</div>

<div class="tbl" markdown="1">

**Table 4.** Paired bootstrap differences (500 patient-level resamples; both variants scored on the same patients).

| Test set | Comparison | ΔAUROC (95% CI) | ΔUtility (95% CI) |
|---|---|---|---|
| A | (c) pattern only − (b′) physiology only | −0.002 (−0.025 to +0.020) | −0.012 (−0.061 to +0.035) |
| A | (b) pattern removed − (a) full | −0.018 (−0.026 to −0.009) | −0.035 (−0.065 to −0.008) |
| A | (c) pattern only − (a) full | −0.054 (−0.074 to −0.035) | −0.104 (−0.152 to −0.061) |
| B | (c) pattern only − (b′) physiology only | −0.039 (−0.054 to −0.026) | −0.006 (−0.032 to +0.019) |
| B | (b) pattern removed − (a) full | +0.005 (+0.000 to +0.012) | +0.014 (+0.003 to +0.025) |
| B | (c) pattern only − (a) full | −0.060 (−0.073 to −0.049) | −0.060 (−0.081 to −0.040) |

</div>

At the development hospital, the pattern-only model (c), which never sees a lab or vital-sign value, is statistically indistinguishable from the physiology-only model (b′) (Tables 3–4, Figure 1). It achieves 84% of the full model's AUROC above chance and 77% of its utility. At hospital B, (c) loses the most AUROC of any variant (−0.071) and falls clearly below physiology only (−0.039, CI excludes zero), although the utility gap between them at B is not significant. Removing the pattern features from the full model (b) costs AUROC and utility at home, but at B it is slightly *better* than the full model. The utility gain's paired CI excludes zero (+0.014, +0.003 to +0.025). The AUROC gain's lower bound touches zero (+0.005, +0.000 to +0.012; P(Δ > 0) = 0.976), so we treat it as borderline.


### 5.3 What the full model attends to

Measurement-pattern features receive 23.5% of total mean |SHAP| at A and 23.4% at B. Physiology values receive 61.2% and 59.8%, time/administrative features 13.3% and 15.0%, and demographics about 2%. The single most important feature is `FiO2_hrs_since` (mean |SHAP| 0.270), the hours since FiO2 was last charted. In practice it indicates whether the patient is on supplemental oxygen or ventilation. ICU length of stay (`ICULOS`, 0.235) is second, a related timing shortcut.

Alarms also tend to switch on when labs are drawn. In the hour the alarm switches on, a lab was drawn 63.7% of the time, against 30.6% of all hours at A (2.09×, 3,116 switch-ons). At B the figures are 48.2% vs 25.0% (1.93×, 11,126 switch-ons). Part of this is legitimate, because a new lab brings a new value. The stress test separates the two explanations.

### 5.4 Workflow stress test

<div class="tbl" markdown="1">

**Table 5.** Simulated routine daily labs (last value repeated; no new physiology). Frozen thresholds.

| Model | Test set | False alerts / non-septic pt-day | Hours in alert | AUROC | Utility |
|---|---|---|---|---|---|
| (a) Full | A | 0.666 → 0.745 (**+12%**) | 23.8% → 25.4% | 0.838 → 0.836 | 0.454 → 0.456 |
| (a) Full | B | 0.377 → 0.439 (**+16%**) | 12.4% → 13.2% | 0.772 → 0.770 | 0.258 → 0.247 |
| (b) Pattern removed | A | 0.517 → 0.525 (+2%) | 18.6% → 18.6% | 0.820 → 0.820 | 0.419 → 0.419 |
| (b) Pattern removed | B | 0.280 → 0.283 (+1%) | 10.8% → 10.8% | 0.777 → 0.777 | 0.272 → 0.272 |

</div>

Adding information-free lab draws raises the full model's false-alert rate by 12% at A and 16% at B (Table 5). Ranking metrics barely move, so the damage is to the alarm stream that clinicians would see. The model without pattern features changes by 1–2%; the small residual reflects the timing leak in variant (b) described in Section 4. This is a mild perturbation, a single daily panel, yet it shifts alarm burden noticeably.

### 5.5 Lead time: two numbers, on purpose

"First alert" lead time, the time from a patient's first alarm to onset, has a median of 33 h (IQR 12–73) at A and 37 h at B. This figure is inflated by alarms that switch on early and then off again. The lead time of the **alarm episode running at onset** is the more honest measure: a median of 16 h at A and 18 h at B (Figure 3). We report both.

Does the pattern-only model fire later, as one would expect if it merely echoed the diagnostic work-up? Mostly not. At A its at-onset episode starts a median of 16 h before onset, the same as the full model, while the physiology-only model starts later (10 h). At B the pattern-only model does start later than the full model (10 h vs 18 h), but the physiology-only model is later still (7 h). The measurement signal is not just a late echo of the diagnosis: clinicians often start ordering early.

<figure>
<img src="../results/figures/threshold_and_lead_time.png" alt="Threshold choice and lead-time curves">
<figcaption><b>Figure 3.</b> Left: utility vs alarm threshold on A validation; vertical lines mark the frozen thresholds. Right: share of detected septic patients whose warning started at least <i>x</i> hours before onset, for first alert (dotted) and for the alarm episode running at onset (solid).</figcaption>
</figure>

## 6 Discussion

**The model is partly a mirror of the care team.** At the development hospital, measurement timing alone carries as much signal as physiology. A sepsis model built on these features rewards the cases in which clinicians are already worried. In the cases early warning is meant for, where nobody has noticed yet, that signal is weak or absent. This is the concern raised by Beaulieu-Jones et al. [3], here measured hour by hour in a model of the kind deployed today.

**Process signals are the first thing to break at a new site.** The pattern-only model loses about twice as much AUROC as the physiology-only model when moved to hospital B, and removing pattern features makes the full model slightly better externally. This fits the EDA. The hospitals chart different labs at very different rates, and septic patients at B are over-measured for days before onset, while at A they are not. Ordering behaviour is local practice, and a model that learns it learns a local habit.

**Workflow changes break the model silently.** A new lab protocol, a standing order set, a change in EHR charting interface or in staffing all alter *when* things are measured. None of them look like drift in the vital signs. Our simulated change was mild and still raised false alerts by 12–16%. This is the "changes in behaviour" category of dataset shift described by Finlayson et al. [11], made concrete.

**The label is entangled too.** Sepsis-3 onset requires a suspicion of infection, operationalised as cultures and antibiotics ordered [5, 12], together with a SOFA rise computed from labs that someone chose to order. Our EDA shows lab draws spike at onset at both hospitals. A model can therefore score well partly by predicting the actions that define its own label. Sepsis that clinicians do not recognise generates no such orders, is under-labelled, and is invisible to both the label and the measurement signal. Evaluation against this label cannot fully separate "detects sepsis" from "detects the work-up for sepsis".

**Practical implications.** Two inexpensive mitigations follow. One is to drop measurement-pattern features: in our data this cost 0.018 AUROC at home and was slightly better at a new site. The other is to keep them but treat ordering rates as a monitored deployment-drift signal, and re-validate after any workflow change. Our threshold experiment shows that recalibrating the operating point locally does not fix a ranking loss, so a new site needs local validation and probably local retraining.

## 7 Limitations

This study uses **one dataset and two hospital systems**, both in the US, adult ICU only; the challenge's third hospital was not released. The **stress test is simulated**. Real workflow changes alter many things at once, and our perturbation (repeat-the-last-value daily panels) is one stylised case. The **tuning budget was small** (three LightGBM configurations and two GRU learning rates), identical across variants for fairness. Better-tuned models might change absolute numbers, though we have no reason to expect them to reverse the comparisons. The pattern-removed variant retains some **residual timing information** through forward-filled values and lab deltas. The analysis is **retrospective**, with no prospective or silent-mode evaluation. Septic records end about 4 h after onset, which limits the study of alarm behaviour after onset. Finally, the label itself depends on clinician actions, so all metrics here measure agreement with a process-dependent reference standard.

## 8 Conclusion

In a 6-hour-ahead sepsis model on PhysioNet 2019 data, when things were measured predicted sepsis as well as what was measured at the development hospital. That measurement-process signal transferred worst to a new hospital and made the full model sensitive to an information-free change in lab workflow. These findings build directly on earlier work on healthcare-process bias and informative missingness. Our contribution is an externally validated, paired comparison and a stress test, which we hope make the risk concrete for anyone building or deploying sepsis early-warning models. All code, frozen protocols and result tables are public.

<div class="refs" markdown="1">

## References

[1] Wong A, Otles E, Donnelly JP, et al. External validation of a widely implemented proprietary sepsis prediction model in hospitalized patients. *JAMA Internal Medicine*. 2021;181(8):1065–1070. doi:10.1001/jamainternmed.2021.2626

[2] Agniel D, Kohane IS, Weber GM. Biases in electronic health record data due to processes within the healthcare system: retrospective observational study. *BMJ*. 2018;361:k1479. doi:10.1136/bmj.k1479

[3] Beaulieu-Jones BK, Yuan W, Brat GA, et al. Machine learning for patient risk stratification: standing on, or looking over, the shoulders of clinicians? *npj Digital Medicine*. 2021;4:62. doi:10.1038/s41746-021-00426-3

[4] Reyna MA, Josef CS, Jeter R, et al. Early prediction of sepsis from clinical data: the PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine*. 2020;48(2):210–217. doi:10.1097/CCM.0000000000004145

[5] Singer M, Deutschman CS, Seymour CW, et al. The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). *JAMA*. 2016;315(8):801–810. doi:10.1001/jama.2016.0287

[6] Lipton ZC, Kale DC, Wetzel R. Directly modeling missing data in sequences with RNNs: improved classification of clinical time series. In: *Proceedings of the 1st Machine Learning for Healthcare Conference*, PMLR 56:253–270, 2016.

[7] Che Z, Purushotham S, Cho K, Sontag D, Liu Y. Recurrent neural networks for multivariate time series with missing values. *Scientific Reports*. 2018;8:6085. doi:10.1038/s41598-018-24271-9

[8] Sharafoddini A, Dubin JA, Maslove DM, Lee J. A new insight into missing data in intensive care unit patient profiles: observational study. *JMIR Medical Informatics*. 2019;7(1):e11605. doi:10.2196/11605

[9] Geirhos R, Jacobsen J-H, Michaelis C, et al. Shortcut learning in deep neural networks. *Nature Machine Intelligence*. 2020;2(11):665–673. doi:10.1038/s42256-020-00257-z

[10] Zech JR, Badgeley MA, Liu M, et al. Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: a cross-sectional study. *PLOS Medicine*. 2018;15(11):e1002683. doi:10.1371/journal.pmed.1002683

[11] Finlayson SG, Subbaswamy A, Singh K, et al. The clinician and dataset shift in artificial intelligence. *New England Journal of Medicine*. 2021;385(3):283–286. doi:10.1056/NEJMc2104626

[12] Seymour CW, Liu VX, Iwashyna TJ, et al. Assessment of clinical criteria for sepsis: for the Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). *JAMA*. 2016;315(8):762–774. doi:10.1001/jama.2016.0288

[13] Goldberger AL, Amaral LAN, Glass L, et al. PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals. *Circulation*. 2000;101(23):e215–e220.

[14] Ke G, Meng Q, Finley T, et al. LightGBM: a highly efficient gradient boosting decision tree. In: *Advances in Neural Information Processing Systems 30* (NeurIPS 2017), pp. 3146–3154.

[15] Cho K, van Merriënboer B, Gulcehre C, et al. Learning phrase representations using RNN encoder–decoder for statistical machine translation. In: *Proceedings of EMNLP 2014*, pp. 1724–1734. doi:10.3115/v1/D14-1179

[16] Lundberg SM, Lee S-I. A unified approach to interpreting model predictions. In: *Advances in Neural Information Processing Systems 30* (NeurIPS 2017), pp. 4765–4774.

[17] Lundberg SM, Erion G, Chen H, et al. From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*. 2020;2(1):56–67. doi:10.1038/s42256-019-0138-9

</div>
