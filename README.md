Project overview
This project investigates whether machine-learning models can identify impending acute escalation among adult intensive care unit (ICU) patients using routinely recorded physiological measurements and patterns of clinical measurement activity.

The study compares:
- XGBoost, using an aggregated feature representation.
- A gated recurrent unit (GRU), using a sequence of hourly observations.
Predictions are evaluated at 4-hour and 8-hour horizons, using a 24-hour observation window. Model discrimination, calibration, explanation stability, temporal performance, and the limitations of the study's endpoint are examined.

The work is retrospective and research-focused. It does not constitute a clinically validated or deployable prediction system.
Abstract
Machine-learning models for early detection of clinical deterioration are often evaluated against chance. In an ICU, however, chance is not a realistic operational comparator because patients are already under continuous clinical observation. This study therefore examines what a model can learn from information already recorded during routine care.

Of 73,141 MIMIC-IV v2.2 ICU stays, 25,400 were modelled. The composite acute-escalation endpoint comprised vasopressor initiation, invasive ventilation, or resuscitation. Outcomes were predicted at 4-hour and 8-hour horizons from a preceding 24-hour observation window.

The study compared a gradient-boosted ensemble with a recurrent sequence model. The 81 predictors were divided mechanically into 53 physiological-value features and 28 measurement-behaviour features. XGBoost achieved an AUROC of 0.788 at four hours, compared with 0.733 for the GRU. This comparison is confounded by unequal feature access: the GRU used 14 source variables across 24 hourly steps, whereas XGBoost also received the measurement-behaviour predictors. The result therefore does not isolate the effect of model architecture.

SHAP attribution rankings were highly stable within each model-and-horizon combination, but agreement across horizons was weaker. Exploratory feature-block analyses found that measurement behaviour alone carried substantial discrimination. The two feature blocks were largely redundant rather than separable.

The endpoint represents a treatment decision rather than the patient's complete clinical state. In particular, 1,493 of 2,061 in-hospital deaths were classified as non-events because no qualifying escalation was recorded. Geographic external validation was not established: the eICU demonstration release contained too few post-landmark events to meet the study's precision requirement.

The findings should be interpreted in light of these design and data limitations.

Keywords: clinical deterioration; intensive care; machine learning; explainability; informative missingness; clinical prediction models; MIMIC-IV.
Research questions and findings
The table summarises the registered research questions and the conclusions supported by the analyses. Confirmatory status follows the approved research proposal; departures are documented in the [deviation register](docs/deviation-register.md).
Research question	Focus	Finding
RQ1 / H1	Does a temporal sequence model outperform a static ensemble?	Not resolved. XGBoost performed better in the implemented comparison, but the models received different information. The result compares feature access as well as architecture.
RQ2 / H2a	Does discrimination degrade over time within MIMIC-IV?	Hypothesis not supported; registered criterion met. No decay was detected against a size-matched contemporaneous reference: AUROC differences were +0.021 at four hours and +0.011 at eight hours. Calibration slopes were 1.030 and 0.947.
RQ3 / H2b	Does the model transport to another institution?	Not addressed. The eICU demonstration release provided 27 post-landmark events, below the 266 events required by the study's precision calculation. The protocol was run as a pipeline test only; no transport claim is made.
H3	Are SHAP attribution rankings stable?	Partially supported. Within-cell median Spearman correlations were at least 0.996, but cross-horizon agreement was 0.528, below the pre-specified 0.7 threshold.


Exploratory analyses
The following analyses were not pre-specified and are treated as exploratory:
- Two-block feature decomposition and analyses derived from it.
- NEWS2 reconstruction and comparison.
- Endpoint-validity analysis.
- Trial execution of the external-validation protocol.
Dataset and cohort
Data source
The primary development dataset was MIMIC-IV v2.2. The eICU Collaborative Research Database demonstration release was used only to test the external-validation pipeline; it did not provide enough events for a powered geographic validation.
Cohort stage	ICU stays	Percentage of previous stage
ICU stays extracted from MIMIC-IV v2.2	73,141	—
ICU stay of at least 24 hours	57,702	78.9%
Long enough for one 4-hour prediction window (at least 28 hours)	52,128	90.3%
Excluded because the endpoint occurred before the landmark	26,728	51.3%
Modelled cohort (4-hour horizon)	25,400	48.7%
Modelled cohort (8-hour horizon)	22,981	—


Prediction instances and events
Prediction horizon	ICU stays	Prediction instances	Events	Stay-level event rate	Instance-level event rate
4 hours	25,400	263,675	2,080	8.19%	0.79%
8 hours	22,981	126,155	2,079	9.05%	1.65%


The four-hour cohort contributed approximately 10.4 prediction instances per stay. In the 24-hour eligible cohort, mean age was 65.1 years (SD 16.5), 56.5% were male, and median ICU length of stay was 2.41 days (IQR 1.57–4.43).
Study design and methodology
Prediction design
The study used a landmark design:
1. The first prediction timestamp was 24 hours after ICU admission.
2. Each prediction instance used the preceding 24 hours as its observation window.
3. The outcome was assessed over the following 4-hour or 8-hour label window.
4. Label windows were consecutive and non-overlapping.
5. A stay left the risk set after its first positive instance. Each stay could therefore contribute at most one event, preceded by zero or more non-event instances.
Outcome definition
The composite endpoint was the first occurrence of any of the following:
- Vasopressor or inotrope initiation.
- Invasive mechanical ventilation.
- Resuscitation.
This endpoint captures a treatment decision, not every form of patient deterioration. The implications of this distinction are examined in the endpoint-validity analysis.
Predictors
The model used 81 predictors, divided by a mechanical variable-name rule:
Feature group	Construction	Number of predictors
Physiological values	11 vital-sign channels × 4 statistics (mean, minimum, maximum, ordinary-least-squares trend), plus 3 laboratory channels × 3 statistics	53
Measurement behaviour	14 source variables × 2 indicators (observed during the window; hours since last observation)	28
Total		81


The split was not based on clinical judgement. config.yaml declares the feature counts, and tests/test_config.py checks that the feature lists remain consistent with them.
Models
- XGBoost: trained on the aggregated feature vector.
- GRU: trained on a 24 × 14 hourly input tensor.
Class weighting was used to address class imbalance. Hyperparameter searches included 30 trials for XGBoost and 12 for the GRU, compared with 100 trials planned in the protocol.
Evaluation
- Primary metric: AUROC.
- Secondary metric: AUPRC.
- Patient-level data splits were used to prevent windows from the same patient appearing across splits.
- Patient-clustered bootstrap: 500 resamples for H1 and 200 for SHAP analyses.
- Practical-relevance threshold: 0.02 AUROC.
- Calibration slope thresholds: 0.9–1.1 considered acceptable and 0.8–1.2 considered a warning range.
Key results
1. Discrimination and model comparison
Horizon	Model	Untuned AUROC	Tuned AUROC
4 hours	XGBoost (static)	0.783	0.788
4 hours	GRU (temporal)	0.743	0.733
8 hours	XGBoost (static)	0.747	0.762
8 hours	GRU (temporal)	0.706	0.710


Paired, patient-clustered comparisons on matched test sets:
Comparison	GRU − XGBoost	95% confidence interval	Excludes zero?	Exceeds 0.02 threshold?
4 hours, untuned	−0.039	[−0.057, −0.021]	Yes	Yes
8 hours, untuned	−0.040	[−0.058, −0.021]	Yes	Yes
4 hours, tuned	−0.056	[−0.073, −0.039]	Yes	Yes
8 hours, tuned	−0.051	[−0.067, −0.033]	Yes	Yes


A hidden-size sweep with early stopping changed GRU AUROC by 0.003. Scope-matched searches widened the performance gap at both horizons. However, because the GRU and XGBoost did not receive equivalent input features, these results do not establish that one architecture is inherently superior.
2. Calibration and clinical utility
Horizon	Prediction output	AUROC	Calibration slope	Calibration intercept	Brier score
4 hours	Raw (class-weighted)	0.766	0.939	−4.104	0.08988
4 hours	Platt-recalibrated	0.766	0.963	−0.029	0.00742
8 hours	Raw (class-weighted)	0.741	0.955	−3.453	0.10816
8 hours	Platt-recalibrated	0.741	1.096	−0.010	0.01533


Although the raw four-hour calibration slope met the pre-specified rule, the intercept and Brier score indicated substantial miscalibration. Class weighting contributed to this problem; the slope criterion alone was therefore insufficient.

At 90% sensitivity for the four-hour horizon, the operating point generated 674 alerts per 1,000 prediction instances. Positive predictive value was 1.13%, corresponding to 89 patients flagged for every escalation detected. This equates to approximately 81 alerts per day in a 20-bed ICU unit.

Median lead time was 1.88 hours at the four-hour horizon, below the pre-specified two-hour criterion. The criterion was met at eight hours. The window design structurally limits the attainable lead time.
3. SHAP explanation stability
Model	Horizon	Median Spearman ρ	95% confidence interval
XGBoost	4 hours	0.996	[0.989, 1.000]
XGBoost	8 hours	0.996	[0.982, 1.000]
GRU	4 hours	1.000	[0.994, 1.000]
GRU	8 hours	0.996	[0.986, 1.000]


The within-cell results indicate high Monte Carlo stability of attribution estimates under the fitted models. They do not establish that the models would learn the same attributions after being refitted on different samples. The registered cross-horizon condition was not met: Spearman ρ was 0.528 (p = 0.017, n = 20), below the 0.7 threshold.

A perturbation analysis showed that the metric could detect ranking changes: one random transposition within the top 15 reduced the correlation to 0.859, two to 0.751, and three to 0.649.
4. Feature-block decomposition (exploratory)
Feature group	Predictors	4-hour AUROC	8-hour AUROC
Physiological values only	53	0.711 ± 0.009	0.685 ± 0.013
Measurement behaviour only	28	0.723 ± 0.015	0.708 ± 0.009
Full feature set	81	0.783 ± 0.012	0.759 ± 0.011
Measurement-behaviour share of above-chance discrimination	—	78.8%	80.3%


Measurement-behaviour features contain no clinical values; they encode whether a variable was observed and how recently it was measured. In this analysis, they discriminated at 0.723 AUROC at four hours, compared with 0.711 for the physiological-only block. Within the measurement-behaviour block, recency carried more signal than observation presence.

The analysis does not establish that either block is superior. The paired within-split results were inconsistent, and AUROC above chance is not additive. Shares exceeding 100% reflect overlap between the blocks, not independent contributions. Either block could be removed with an AUROC reduction of approximately 0.05–0.07 in the reported analyses.

The cohort descriptives show the same pattern. Lactate was observed during the window for 20.1% of non-event instances and 45.9% of event instances. Median time since the last lactate measurement was 42.78 hours for non-events and 22.17 hours for events. These are descriptive associations and should not be interpreted as causal effects.
5. Comparison with NEWS2 (exploratory)
Predictor	4-hour AUROC	8-hour AUROC	4-hour AUPRC
NEWS2, five components	0.597 ± 0.012	0.595 ± 0.009	0.0119
Physiology-only model (53 features)	0.711 ± 0.009	0.685 ± 0.013	0.0260
Measurement-behaviour model (28 features)	0.723 ± 0.015	0.708 ± 0.009	0.1107
Full model (81 features)	0.783 ± 0.012	0.759 ± 0.011	0.1166
Full model increment over NEWS2	+0.186	+0.164	9.8-fold


The apparent model increment depends on the comparator. Against NEWS2, the four-hour AUROC increment was +0.186. Against a comparator based only on measurement behaviour, the increment was +0.060. The latter is important because routine observation patterns are generated by the clinical unit regardless of whether a prediction score is used.

The NEWS2 score was reconstructed using the worst observation in each 24-hour window, which is not the usual bedside application. A bedside-style construction changed the discrimination gap by at most 0.024 AUROC. Further details are in [reproducibility.md](docs/reproducibility.md).
6. Endpoint validity
Endpoint status	Survived	Died in hospital	Total	In-hospital mortality
No escalation in any window	21,827	1,493	23,320	6.4%
Escalation	1,512	568	2,080	27.3%
Total	23,339	2,061	25,400	8.1%


Of 2,061 in-hospital deaths, 1,493 (72%) were classified as non-events because no qualifying escalation was recorded. The negative class therefore includes patients who experienced the worst possible outcome.

When the feature-block analysis was repeated with a death-inclusive endpoint, the measurement-behaviour share decreased from 78.8% to 75.2% at four hours and from 80.3% to 72.0% at eight hours. It did not disappear. This suggests that the observed pattern is not explained solely by the original endpoint definition.
7. Temporal and geographic transport
Temporal analysis — executed. No decay was detected against the size-matched contemporaneous reference. AUROC differences were +0.021 at four hours and +0.011 at eight hours; calibration slopes were 1.030 and 0.947.

Geographic external validation — not established. The eICU demonstration release contained 2,520 unit stays across 186 hospitals. After eligibility filtering, 1,455 stays remained, of which 1,282 were modelled. The four-hour analysis contained 17,776 instances and 27 post-landmark events.

The precision calculation estimated that 266 events were required for a one-sample test with 80% power. The protocol's registered precondition of 150 events was itself insufficient to detect the specified 0.05 AUROC decrease. The eICU demonstration data therefore could not support the planned transport claim.

The external-validation protocol was run twice as a pipeline test. The two implementations reproduced the cohort and internal figure to three decimal places, but returned external AUROCs of 0.749 and 0.716. The 0.033 difference reinforces why no geographic transport conclusion is reported.
Limitations
The results should be interpreted with the following limitations:
1. Unequal model inputs: The XGBoost-versus-GRU comparison is confounded by different feature access and cannot isolate architecture effects.
2. No completed geographic validation: The eICU demonstration release had too few events. The frozen model artefacts required by the external-validation protocol were also unavailable, so external calibration could not be assessed.
3. Treatment-based endpoint: The composite endpoint records clinical interventions rather than the full state of patient deterioration. Measurement behaviour may partly capture the consistency of clinical practice with the endpoint.
4. Informative censoring: Terminal windows were dropped. Discharge is associated with non-escalation, while death or transfer is associated with different outcome patterns. The resulting bias has no assured direction. The minimum 28-hour eligibility requirement also conditions on future information.
5. First 24 hours excluded: The landmark design excludes the first day in the ICU, which may include the period of highest acuity. Findings apply to adult ICU patients who remain event-free through the first 24 hours.
6. Underpowered subgroup analysis: The study does not establish equitable performance across subgroups. Earlier subgroup findings were withdrawn after they did not replicate under a paired within-split test.
7. Exploratory feature decomposition: The decomposition is exploratory and depends on the selected feature representation and the measurement practices of the study institution.
8. Incomplete archival of model artefacts: The original trained models and GRU sequence-construction code were not retained, limiting exact reproduction of some reported results.
