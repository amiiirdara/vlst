---
title: "Leakage, recording artefacts and the apparent performance of machine learning for very late stent thrombosis: a staged reanalysis of a public acute coronary syndrome cohort"
bibliography: references.json
csl: vancouver-brackets.csl
link-citations: true
reference-section-title: References
---

**Running title:** Staged reanalysis of a public VLST cohort

**Authors:** [Author names, degrees and ORCID iDs]

**Affiliations:** [Affiliations]

**Corresponding author:** [Name, postal address, e-mail]

**Word count:** abstract 330; main text 7,870 · **Tables:** 5 · **Figures:** 7

\newpage

# Abstract

**Background.** Very late stent thrombosis (VLST) is rare, and dedicated clinical scores discriminate it only moderately. A public derivation cohort with a published integer score allows flexible learners to be compared with a clinical reference on the same patients, but rare outcomes in small public files are vulnerable to leakage and to differences in how cases and controls were recorded.

**Methods.** We reanalysed the deposited derivation file of Wang et al. (5,185 patients with acute coronary syndrome treated by PCI; 92 definite VLST events). After a recording audit, controls were added in stages: exclusion of follow-up time and white-cell count with within-fold encoding (80 predictors); removal of follow-up antiplatelet fields and recalculation of eGFR (R1, 76); and removal of a troponin field with a case-concentrated placeholder plus binning of an undefined dimension (R3, main analysis, 75). Tuned conventional learners, local TabPFN v3 and v3.5, and hosted TabPFN v3.5 with metric-targeted fitting shared one 5 × 4 nested cross-validation. The primary metric was pooled out-of-fold average precision (AP).

**Results.** Recorded eGFR was not reproducible from creatinine in 56.0% of controls and 45.7% of cases; recalculated eGFR was 91.9 and 91.5 mL/min/1.73 m². Formatting, medication coding and a repeated troponin value also differed by outcome, and decimal-precision indicators alone gave AP 0.43. AP of local TabPFN v3.5 fell from 0.896 to 0.668 to 0.465 (95% interval 0.372–0.567) across the stages. In R3, the best tuned conventional model, XGBoost, reached 0.266 (0.191–0.358); local TabPFN v3.5 exceeded it by 0.199 (0.105–0.292). The frozen published score gave ROC-AUC 0.801 and AP 0.103. With recalculated eGFR, the inverse eGFR association disappeared (odds ratio 1.18 per SD, 95% CI 0.97–1.44).

**Conclusions.** Most of the near-perfect discrimination first seen in this file came from follow-up information and recording differences, not patient risk. TabPFN retained an advantage under the strictest controls, but residual artefacts and an outcome without a fixed horizon make these results an upper bound for this file rather than evidence of clinical predictive value.

**Keywords:** very late stent thrombosis; percutaneous coronary intervention; machine learning; tabular foundation model; data leakage; data quality; risk score; average precision

\newpage

# Introduction

Stent thrombosis is among the most serious complications of percutaneous coronary intervention (PCI). It usually presents as myocardial infarction and carries a high early mortality [@iakovou2005; @armstrong2012; @kimura2010]. Survivors need emergency angiography, usually repeat PCI and a further hospital stay [@klein2023], and in a recent Japanese registry 6% to 7% had a second thrombosis within three years [@kakimoto2026]. The Academic Research Consortium classifies thrombosis occurring more than one year after implantation as very late stent thrombosis (VLST) [@cutlip2007; @garcia2018]. With first-generation drug-eluting stents, VLST accrued at a steady annual rate after the first year rather than ceasing once the endothelium had healed [@daemen2007; @wenaweser2008]. Newer-generation devices have lowered, but not removed, this risk [@palmerini2012]. Pathological and intravascular imaging studies have tied very late events to delayed arterial healing, neoatherosclerosis, malapposition and stent underexpansion [@joner2006; @nakazawa2011; @taniwaki2016; @adriaenssens2017]. Observational registries have added clinical correlates such as diabetes, renal impairment, presentation with an acute coronary syndrome (ACS) and procedural complexity [@iakovou2005; @vanwerkum2009; @byrne2015].

Predicting VLST matters because the main lever for preventing it, prolonged antiplatelet therapy, also causes bleeding. Extending dual antiplatelet therapy (DAPT) beyond one year reduces stent thrombosis and myocardial infarction at the cost of more bleeding [@mauri2014; @bonaca2015]. Current guidelines therefore recommend tailoring treatment duration to each patient's ischaemic and bleeding risks [@valgimigli2018; @byrne2023]. Scores such as the DAPT, PRECISE-DAPT and PARIS scores were built to inform that trade-off [@yeh2016; @costa2017; @baber2016]. They target broader ischaemic or bleeding outcomes, however, rather than VLST itself. A validated estimate of very late thrombotic risk could also shape follow-up after discharge. Patients at higher predicted risk could have their symptoms, medication adherence and risk factors reviewed more closely and be investigated earlier when symptoms change, whereas those at lower risk could be spared additional visits and tests while continuing guideline-directed care [@klein2023; @byrne2023]. Dedicated VLST scores are few and discriminate modestly [@dangas2012; @baran2011; @godschalk2018]. Wang et al. developed an eight-item integer score from 5,185 Chinese patients with ACS treated by PCI. They reported c-statistics of 0.80 at derivation and 0.82 in an external cohort, and they deposited the derivation data publicly [@wang2020; @wangdata].

Machine learning has been applied widely to outcomes after PCI. Systematic reviews find frequent high risk of bias, little external validation and gains over conventional regression that are inconsistent and often small [@zaka2025; @nayebirad2025; @christodoulou2019]. Individual studies have reported good discrimination for in-hospital mortality and for ischaemic and bleeding events after ACS [@alaref2019; @dascenzo2021]. Most of these models target mortality, bleeding or composite cardiac events rather than stent thrombosis, and definite VLST has received little attention [@zaka2025; @nayebirad2025], an outcome rare enough that the choice of performance measure itself becomes consequential [@saito2015]. On tabular data, gradient-boosted tree ensembles have generally matched or outperformed deep networks [@grinsztajn2022; @shwartzziv2022]. Tabular foundation models change this picture. TabPFN is a transformer pretrained on synthetic tasks that predicts by in-context learning from the training rows, with no gradient training on the target dataset. It has outperformed tuned tree ensembles on many small and medium-sized benchmarks [@hollmann2023; @hollmann2025]. Recent releases add new checkpoints and a hosted mode that spends extra fitting computation against a metric chosen by the user. Both are described in a technical report and in vendor documentation but have not been evaluated in peer-reviewed clinical work [@jager2026; @priorlabs2026].

These developments carry a specific risk when the data are small, the outcome is rare and the file is reused by people who did not collect it. Data leakage, in which predictors encode the outcome or information recorded after the prediction time, is among the commonest causes of irreproducible machine-learning results [@kaufman2012; @kapoor2023]. A related problem is shortcut learning, in which a model exploits incidental features of how the data were generated. In medical imaging, such models have identified the hospital or scanner, or the way images were acquired, instead of the disease [@geirhos2020; @zech2018; @degrave2021; @roberts2021]. Structured records are not exempt. The timing and pattern of laboratory testing in electronic health records can predict outcomes better than the test results themselves [@agniel2018]. A flexible learner applied to a public table may therefore score highly by reading how cases were recorded. Checks on recording precision, terminal digits and internal consistency, long used in central statistical monitoring of trials [@buyse1999; @venet2012], are rarely applied before a public clinical dataset is used to benchmark classifiers.

Rather than treat the published score as the last word on this cohort, we returned to the same clinical question with newer methods, intending the work as groundwork for future studies of VLST prediction. We used the Wang derivation file for four purposes. The first was to audit it for recording properties that could produce discrimination unrelated to clinical risk. The second was to compare conventional learners and TabPFN models for discrimination of the recorded VLST label under one shared nested cross-validation, adding leakage and recording-artefact controls in stages so that the effect of each could be seen. The third was to evaluate the published integer score, unchanged, as a clinical reference on the same labels. The fourth was to describe exploratory clinical associations and model attributions as hypotheses. The intended clinical use, prediction at discharge of VLST in the years after PCI, motivated the design, but this study does not establish such a model.

# Methods

## Data source and study population

This was a retrospective secondary analysis of the publicly deposited derivation cohort of Wang et al. [@wang2020; @wangdata]. The original study enrolled consecutive patients aged 18 years or older with ACS who underwent PCI at the First Hospital of Jilin University, China, between 1 January 2014 and 1 June 2015. All gave written informed consent. Patients were excluded if survival was expected to be under one year, or if they had severe organ failure, malignancy, or planned major surgery requiring interruption of antiplatelet therapy. Patients who died before discharge, declined follow-up interviews or were lost to follow-up were also excluded. No new participants were enrolled for the present analysis. Of 6,038 eligible patients, 5,185 were enrolled. All received newer-generation drug-eluting stents and at least one year of DAPT [@wang2020]. The original study was approved by the institutional ethics committee (No. 2013-256) and registered (NCT03491891). The file is released under a CC0 1.0 public-domain dedication [@wangdata].

The file has one row per patient (5,185 rows) and contains 92 VLST events (prevalence 1.77%). We analysed it exactly as deposited and verified its SHA-256 hash in every run. Wang et al.'s external validation cohort (n = 2,058) is not public and was not analysed. This analysis was not preregistered.

## Outcome, time origin and prediction time

The outcome was the file's binary stent thrombosis field. The source study defined it as definite stent thrombosis more than one year after implantation under the Academic Research Consortium criteria, confirmed angiographically and adjudicated by two interventional cardiologists [@wang2020; @cutlip2007]. Time zero was the index PCI.

The file also contains a "time since stent implantation" (TSSI) field. Its values ranged from 380 to 1,575 days among patients with VLST (median 736) and from 1,241 to 1,605 days among those without (median 1,419). TSSI is therefore time to the event in cases and time to the end of follow-up in controls. These medians do not reproduce the median follow-up (1,502 days) or the median time to VLST (697 days) reported in the original article [@wang2020], and we could not confirm with the original authors how the field was constructed. Two consequences follow. First, the label records VLST at any time during follow-up of variable length rather than within a fixed window: 12 of the 92 events occurred after four years, while 3,090 of 5,093 event-free patients (60.7%) were followed for less than four years. Second, the file contains no information on deaths after discharge, so a patient who died without VLST is either absent or counted as event-free.

The intended prediction time was hospital discharge after the index PCI. Discharge, rather than the end of the procedure, is the earliest point at which in-hospital laboratory results such as peak troponin would be available. Every analysis reported here should accordingly be read as an estimate of how well recorded variables discriminate the recorded label. None of them evaluates a fixed-horizon risk model.

## Candidate predictors

After removal of identifiers, the outcome and TSSI, 81 candidate predictors remained. They covered demographics, risk factors, presentation, angiographic and procedural characteristics, stent type and brand, laboratory values and antiplatelet therapy. Supplementary Table S1 lists each with its documented meaning and its presumed availability at discharge. No data dictionary was deposited, so several definitions had to be inferred by matching the file against the published baseline table [@wang2020]. The aspirin, clopidogrel, ticagrelor and DAPT fields describe treatment during follow-up rather than at discharge. Aspirin was recorded in only 61.8% of event-free patients, although every patient had received at least a year of DAPT, and the original article describes DAPT as given "during follow-up". The field labelled CaI has group means and standard deviations identical to those published for peak troponin I, but its units and timing are not documented. A field labelled LV (integer values 37 to 73) has no counterpart in the published tables or text; its range is consistent with a left-ventricular dimension in millimetres, but we make no physiological interpretation of it. The flag labelled PES matched the published frequencies of sirolimus-eluting stents, and every brand coded PES = 1 is a sirolimus-eluting product, so we read it as a sirolimus-eluting stent flag. Recorded creatinine is in µmol/L. CKD stage and the eGFR < 60 and < 90 flags are exact functions of the recorded eGFR. There were no missing values.

## Recording audit

Before any modelling we checked whether cases and controls had been recorded or exported differently. The checks covered row order, the number of decimal places in the raw text of each numeric field, the share of integer-valued entries, terminal-digit distributions, values repeated within a group, the internal consistency of derived fields, and agreement with the published baseline table. Checks of this kind are standard in central statistical monitoring of clinical trials [@buyse1999; @venet2012]. We use them here descriptively and draw no inference about how the differences arose.

To examine eGFR, we recalculated it from creatinine (converted to mg/dL), age and sex using the 2009 CKD-EPI equation without the race coefficient [@levey2009]. Before relying on this equation, we tested whether the recorded values followed any other documented one: the 2021 CKD-EPI equation [@inker2021], the MDRD equation with constants 175 and 186 [@levey2006], and the modified MDRD equation for Chinese patients [@ma2006]. For the Cockcroft–Gault formula, which needs body weight [@cockcroft1976], we derived the weight each recorded value would imply. Agreement was defined as a difference within ±2%.

As a probe of formatting alone, we trained a histogram gradient-boosting classifier in 5-fold cross-validation on 243 binary indicators. Each indicator recorded whether a raw numeric value lay on a 0-, 1- or 2-decimal grid, and no clinical magnitude was supplied.

## Leakage and recording-artefact controls

We distinguished two problems. *Data leakage* refers to predictors that encode the outcome or were recorded after the prediction time [@kaufman2012; @kapoor2023]. *Outcome-dependent recording differences* refer to differences between cases and controls in how values were recorded or exported, rather than in what was measured. We make no assumption about the origin of the latter. Controls were adopted in stages, each after a diagnostic finding in this file (Figure 1). We specified each stage completely before seeing any of its results, and we report every stage, so that the effect of each step is visible.

Four controls were applied in every analysis; the resulting 80-predictor matrix is called the unrestricted analysis. Identifiers and TSSI were excluded, because follow-up time belongs on the time axis of a survival model and encodes the outcome in a binary classifier. White-cell count (WBC) was excluded because its recording precision almost perfectly separated cases from controls (see Results). The original authors had also left WBC out of their score, on the grounds that an elevated count might reflect infection [@wang2020]. Creatinine, CaI, fibrinogen and fasting glucose were rounded to 0, 2, 1 and 1 decimal places. These row-wise rules use no outcome information and no statistic from other patients, so applying them before or after splitting gives identical values. Finally, stent brand strings were standardised, and brands with fewer than 30 training observations were grouped as "other". Because this grouping is learned from the data, it was fitted within each training partition, and brands not seen in training were mapped to "other" in the held-out data.

R1 (76 predictors) added two controls. The four follow-up antiplatelet fields were removed. Recorded eGFR and the three CKD fields derived from it were replaced with values recalculated by the 2009 CKD-EPI equation. This recalculation is a fixed published formula applied to each patient's own values and was applied before splitting.

R3 (75 predictors), the main analysis, added two further rules aimed at the two recording differences that remained after R1. CaI was removed, because the exact value 0.034 was concentrated in cases and because CaI ranked first under every attribution method in R1. LV was rounded to 5-mm bins, which removes its terminal-digit difference while keeping its magnitude. Folds, seeds and all other settings were identical across stages.

## Sensitivity analyses

Three variants of R3 bounded the cost of its two most debatable choices and checked reproducibility. In the first, CaI was retained but every value below 0.1 was set to 0.1 (298 patients: 21 cases and 277 controls). This hides the 0.034 value among the controls' low values while keeping every larger troponin. In the second, WBC was retained after rounding to whole numbers for every patient, so that its integer pattern could carry no information; hosted TabPFN was not run in this variant. In the third, the R3 benchmark was repeated with identical code and settings on a second compute account. The earlier run serves as the replicate, and the later run, which gave the smaller TabPFN lead over LightGBM, is reported as the main record.

Within every run we also performed precision equalisation: each numeric column was rounded to the coarsest precision present anywhere in its raw text, and the local and conventional models were refitted on the same outer folds. Hosted models were not refitted because of service quotas. Equalisation also discards genuine clinical resolution, so the fall in AP it produces is an upper bound on the share of discrimination attributable to formatting, not a measure of it.

Finally, to show the scale of inflation a naive analysis would report, we contrasted a with-leakage condition (TSSI and WBC retained, no rounding, brand codebook fitted on all rows) with the unrestricted controls. This contrast used a single stratified 70/30 split (3,629 and 1,556 patients; 64 and 28 events). Seven conventional models were tuned by 5-fold grid search on AP, and neither condition used oversampling. Because WBC and unrounded values are recording artefacts rather than leakage in the strict sense, the contrast measures the combined effect of these sources and cannot be attributed to any one of them.

## Models

The conventional models were logistic regression, random forest [@breiman2001], XGBoost [@chen2016], LightGBM [@ke2017] and CatBoost [@prokhorenkova2018], implemented with scikit-learn [@pedregosa2011] and the respective libraries. Each used class weighting, with balanced class weights or, for XGBoost, a positive-class weight computed in each training partition. Numeric features were median-imputed and standardised, and stent brand was one-hot encoded, all within training partitions. In R1, R3 and the sensitivity runs, each conventional model was tuned inside every outer training partition by a random search of 20 configurations [@bergstra2012], scored by AP over the same four inner folds used to choose the threshold. The search spaces are listed in Supplementary Table S2. The unrestricted analysis used library defaults.

TabPFN was run in three arms [@hollmann2025; @jager2026]. Two local arms used the v3 and v3.5 classifier checkpoints with default ensembling and were not tuned. The hosted arm used v3.5 through the vendor's client with thinking mode on, effort "micro" and average precision as the target metric. According to the vendor, thinking mode "uses more compute during fitting" against the chosen metric [@priorlabs2026]; its internal procedure is not documented. Effort "micro" was the only setting whose quoted cost for the full nested protocol (about 6.8 million tokens) fitted the service allowance; effort "high" was quoted at about 149 million. The unrestricted analysis had used effort "high" for hosted v3 and v3.5, so hosted results are not compared across that boundary. Hosted fitting saw only the training partition of each fold.

Optimisation therefore fell into two tiers. The conventional models and hosted TabPFN were optimised (by inner random search and by metric-targeted fitting, respectively), whereas local TabPFN was not. This asymmetry favours the comparators.

Benchmark runs used Python 3.12, tabpfn 9.2.0, tabpfn-client 0.7.1, scikit-learn 1.6.1, XGBoost 3.2.0, LightGBM 4.6.0, CatBoost 1.2.10 and PyTorch 2.10.0 on one NVIDIA T4 GPU. The unrestricted analysis used tabpfn 9.0.0 and tabpfn-client 0.6.0. The local v3.5 checkpoint is identical in both releases, and local TabPFN gave identical out-of-fold predictions in R1 under both software sets. Supplementary Table S3 lists every run with its date, matrix and settings.

## Nested cross-validation and performance measures

Every arm in every run used the same stratified 5-fold outer split (seed 42; 18 or 19 events per held-out fold). Within each outer training partition, a stratified 4-fold inner split was used for hyperparameter search where it applied and to produce inner out-of-fold probabilities, from which the threshold maximising F1 was chosen. That threshold was applied once to the outer held-out fold. Nothing was selected on outer held-out data, which avoids the optimistic bias of tuning and evaluating on the same folds [@varma2006; @cawley2010].

The primary metric was AP computed on the pooled out-of-fold probabilities. AP is a step-wise summary of the precision–recall curve, and a non-informative ranking has AP equal to the prevalence (0.0177). We chose it because precision–recall summaries describe positive predictive value across recall levels and are more informative than ROC curves when positives are rare [@davis2006; @saito2015; @boyd2013]. AP is not uniformly preferable, since it weights errors among the highest-ranked patients most heavily [@mcdermott2024], so ROC-AUC was reported alongside it. Secondary measures were the Brier score [@brier1950], the scaled Brier score (one minus the ratio of the Brier score to that of predicting the prevalence for everyone, 0.0174) [@steyerberg2010], the observed-to-expected ratio, the calibration slope [@cox1958; @vancalster2019], calibration plots by decile of predicted risk, and sensitivity, precision and F1 at the inner-loop thresholds.

Percentile 95% intervals came from 2,000 stratified bootstrap resamples of the stored pooled predictions, without refitting [@efron1979]. Paired differences in AP, within a run or between runs on the same patients, used the same resamples. For each paired difference we report the share of resamples in which it was zero or less; when none was, we write "bootstrap P < 0.0005" rather than P = 0. These intervals reflect sampling variation of the evaluation rows given the fitted predictions and not variation from refitting or fold assignment. Fold-level ranges and the replicate run address the latter.

## Comparison with the published score

The published integer points were applied to every patient without refitting. Diabetes, admission with acute myocardial infarction, recorded eGFR < 90 mL/min/1.73 m², three-vessel disease and a sirolimus-eluting stent each scored 1 point, previous PCI scored 3, absence of post-dilation scored 4, and the number of stents per lesion scored 2 points per stent [@wang2020]. The original article is internally inconsistent about the coding of post-dilation. Before computing any metric, we fixed the coding so that absence of post-dilation carried the 4 points, in keeping with the positive regression coefficient, the risk points, the article's text, the file's column names and the known association of underexpansion with thrombosis [@fujii2005; @adriaenssens2017] (Supplementary Note S1).

We report ROC-AUC, AP and observed event rates in the published risk categories (≤ 7, 8–9 and ≥ 10 points). Because these are the score's own derivation patients, its performance here is apparent rather than validated. The original c-statistic is a concordance index for time to event, whereas our ROC-AUC concerns the binary any-time label, so the two are different quantities. In a sensitivity analysis the eGFR item was based on recalculated eGFR.

## Exploratory association analyses

Continuous variables were compared with Welch's t-test when absolute skewness was ≤ 1 and excess kurtosis ≤ 3 [@welch1947], and with the Mann–Whitney U test otherwise [@mann1947]. Binary variables were compared with the χ² test, or with Fisher's exact test when an expected count was below 5. Multiplicity within variable families was controlled by the Benjamini–Hochberg procedure [@benjamini1995]. A multivariable logistic model included 13 covariates, one representative of each collinear block chosen after the univariate screen, giving about 7 events per covariate. This is below conventional guidance [@peduzzi1996; @vansmeden2019; @riley2020], so we also fitted Firth-penalised estimates [@firth1993; @heinze2002] and a 2,000-replicate bootstrap. We refitted the model three ways (reanalysis R2): with recorded eGFR (specification A), with recalculated eGFR (B), and with recalculated eGFR but without the follow-up clopidogrel field (C). Because covariates were selected after screening on the same data, intervals and P values are descriptive. The estimates are odds ratios for the recorded label, not hazard ratios or causal effects.

## Exploratory model attribution

Attribution analyses used one stratified 70/30 split of the R3 matrix (seed 42). Models were fitted on 3,629 patients (64 events), and the 1,556 held-out patients (28 events) were explained. For local TabPFN v3.5 we computed four quantities. The first was k-nearest-neighbour mutual information on the training rows [@kraskov2004]. The second was repeated forward selection of 8 of 75 features in eight resamples, scored by AP in inner 3-fold cross-validation. The third was partial dependence for binary features [@friedman2001]. The fourth was Shapley values for every held-out patient, estimated with shapiq through the TabPFN extensions package with a budget of 256 evaluations and the training rows as background [@lundberg2017; @muschalik2024]. The Shapley values are on the scale of the class-1 logit; the baseline plus a patient's values reproduced the model's logit to within 0.0014. A rank-based consensus combined the three rankings.

To check that conclusions did not depend on TabPFN, seven conventional models were also ranked on the R3 matrix by three methods, giving 21 rankings in all. The methods were leave-one-covariate-out loss in AP [@lei2018], mean absolute SHAP value and forward selection by AP. These analyses used a fit/validation split of 4,148 and 1,037 patients. We did not explain the hosted model: a single high-effort fit on the training rows was quoted at about 5.9 million tokens, and Shapley estimation requires thousands of evaluations per patient. Attributions describe the fitted models and are not evidence of causation or biology [@rudin2019].

## Reporting

Reporting follows TRIPOD+AI where applicable [@collins2024]. Items concerning development of a model for clinical use do not apply, because no such model is proposed. Risk-of-bias considerations in the PROBAST framework informed the description of limitations [@wolff2019].

# Results

## Cohort

Table 1 summarises characteristics by outcome. Patients with VLST more often had diabetes (39.1% vs 25.4%), previous PCI (10.9% vs 1.8%) and three-vessel disease (45.7% vs 27.9%). They received more stents per lesion and longer total stent length, more often had a sirolimus-eluting stent (82.6% vs 68.8%), and less often underwent post-dilation (15.2% vs 49.0%). Creatinine was identical in the two groups (72.4 vs 72.5 µmol/L), but recorded eGFR differed by 24 units.

A few counts in the file differ from the published baseline table. Previous PCI is recorded in 10 cases rather than 13, and admission with myocardial infarction in 3,095 controls and 65 cases rather than 3,046 and 72. The two HbA1c columns are interchanged. The file's values are consistent with diabetes status in both groups (mean 7.61% among patients with diabetes in each), which suggests that the published columns, not the file, are transposed.

## Recording audit

The file was sorted by outcome, with all 92 cases in the last 92 rows. Laboratory values of controls were stored with three decimal places in the raw text, those of cases with none to two. After parsing, WBC was integer-valued in 3,780 of 5,093 controls (74.2%) and in no case. LV ended in an even digit in 65.1% of controls and 47.8% of cases (Table 2, Figure 2B). Using only the decimal-grid indicators and no clinical values, the precision probe reached AP 0.427 and ROC-AUC 0.952. Integer-valued WBC alone gave ROC-AUC 0.871.

Recorded eGFR reproduced the CKD-EPI 2009 value within one unit in 2,243 controls (44.0%) and 50 cases (54.3%) (Figure 2A). In most of the remaining controls the recorded value was 1.3 to 1.9 times the recalculated one. No other documented equation explained the discrepancy. Within ±2%, at least one of the five equations matched 44% of controls but 85% of cases (Supplementary Table S4). For unmatched controls, Cockcroft–Gault would imply a median body weight of 110 kg (interquartile range 101–121). Their recorded-to-recalculated ratio also rose with age (r = 0.48), the reverse of what a clearance estimate would do. Recalculated eGFR was similar in the two groups (91.9 and 91.5 mL/min/1.73 m²), and eGFR below 90 occurred in 35.6% of controls and 40.2% of cases, compared with 16.9% and 34.8% for recorded eGFR.

Medication fields were internally consistent in controls: DAPT = 1 always coincided with aspirin plus a P2Y12 inhibitor (2,260 of 2,260). In cases this held in 27 of 35, and four cases had DAPT = 1 with all three drug fields set to zero. The CaI value 0.034 occurred in 20 of 92 cases (21.7%) and 10 of 5,093 controls (0.2%), and no other CaI value was repeated more than twice among cases. Rounding to two decimals turned it into 0.03, which 20 cases and 16 controls shared, so the stage-0 rounding did not neutralise it. A weaker pattern was seen for LVEF, where the value 56% was recorded in 25.0% of cases and 14.4% of controls. No control addressed it.

## Main analysis (R3)

Table 3 and Figure 3 show pooled out-of-fold performance on the 75-predictor R3 matrix. Hosted TabPFN v3.5 (effort micro) had the highest AP, 0.475 (95% interval 0.381–0.583), with ROC-AUC 0.957. Local TabPFN v3.5 followed closely, with AP 0.465 (0.372–0.567) and ROC-AUC 0.947. Among the tuned conventional models, AP was 0.266 (0.191–0.358) for XGBoost, 0.229 for LightGBM and 0.181 for CatBoost. Local TabPFN v3 reached 0.250. Logistic regression (0.094) and random forest (0.068) ranked the label at roughly four to five times the prevalence.

Local TabPFN v3.5 exceeded XGBoost by 0.199 (0.105–0.292) and hosted TabPFN exceeded it by 0.209 (0.107–0.310). Neither difference was zero or negative in any of the 2,000 resamples (bootstrap P < 0.0005). Local TabPFN v3.5 exceeded LightGBM by 0.236 (0.135–0.328). Hosted thinking did not differ detectably from local v3.5 (difference 0.010, −0.032 to 0.055; zero or negative in 562 of 2,000 resamples). Across the five outer folds, AP ranged from 0.411 to 0.564 for hosted TabPFN, from 0.313 to 0.610 for local v3.5 and from 0.252 to 0.339 for XGBoost.

At thresholds chosen in the inner folds, hosted TabPFN identified 43 of 92 events with 55 false positives (sensitivity 0.47, precision 0.44). Local v3.5 identified 45 with 52 false positives (0.49 and 0.46), and XGBoost 34 with 105 false positives (0.37 and 0.25) (Table 3).

Calibration differed more than discrimination (Figure 5). Both TabPFN v3.5 arms had a scaled Brier score of 0.28. Local v3.5 was well calibrated on average (observed-to-expected ratio 1.01, slope 1.10), and hosted TabPFN slightly under-predicted (1.23 and 1.20). The boosted trees had slopes between 0.40 and 0.57, so their predictions were too extreme, and XGBoost, random forest and logistic regression had negative scaled Brier scores. For logistic regression the mean predicted risk was 26.6%, against an observed 1.8%, a direct consequence of class weighting.

Repeating R3 with identical code gave bit-identical predictions for every local and conventional arm except LightGBM, whose AP was 0.214 rather than 0.229. Hosted TabPFN gave AP 0.478 against 0.475 (paired difference 0.002, −0.008 to 0.012; correlation of predictions 0.998). Precision equalisation within R3 lowered AP from 0.465 to 0.327 for local v3.5, from 0.266 to 0.206 for XGBoost, from 0.229 to 0.188 for LightGBM and from 0.181 to 0.136 for CatBoost. Logistic regression and random forest changed by less than 0.01.

## Effect of each control

Table 4 and Figure 4 trace AP through the sequence of controls. In the unrestricted analysis, hosted TabPFN v3.5 at effort high reached AP 0.921 (ROC-AUC 0.996), local v3.5 0.896, and the best default conventional models 0.632 (XGBoost) and 0.627 (LightGBM). In R1, AP fell in every arm, to 0.668 for local v3.5 and 0.409 for tuned XGBoost. R1 changed two things at once, so the fall cannot be divided between the medication fields and eGFR. An earlier R1 run with conventional models at their defaults gave higher AP than the tuned versions for four of the five (XGBoost 0.447, LightGBM 0.422, CatBoost 0.384, logistic regression 0.123), while local TabPFN gave identical results. Moving from R1 to R3 lowered AP by a further 0.203 (0.126–0.277) for local v3.5, 0.248 (0.167–0.320) for hosted TabPFN and 0.142 (0.059–0.226) for XGBoost.

Censoring CaI at 0.1 instead of removing it recovered little of this loss for local v3.5 (AP 0.482; difference from R3 0.017, −0.019 to 0.055). Hosted TabPFN recovered a little more (0.522; difference 0.046, 0.011 to 0.079). Keeping WBC in rounded form raised local v3.5 to 0.516 (difference 0.051, 0.002 to 0.105; zero or negative in 40 of 2,000 resamples) and did not detectably change XGBoost (0.288; difference 0.022, −0.043 to 0.093). Across the whole sequence, local TabPFN v3.5, unchanged in checkpoint and settings, fell from 0.896 to 0.668 to 0.465. The lead of the best TabPFN arm over the best conventional arm was 0.289 in the unrestricted analysis, 0.315 in R1 and 0.209 in R3.

In the separate leakage contrast, hold-out AP with leakage exceeded AP without it by 0.12 to 0.71 in every model (Supplementary Figure S1). Four models exceeded 0.95 with leakage: LightGBM 0.959 vs 0.668 without, random forest 0.957 vs 0.487, XGBoost 0.955 vs 0.592 and CatBoost 0.951 vs 0.494.

## Comparison with the published score

The frozen Wang score gave ROC-AUC 0.801 and AP 0.103. The observed VLST rate was 0.51% at ≤ 7 points (16 of 3,135), 2.22% at 8–9 points (35 of 1,577) and 8.67% at ≥ 10 points (41 of 473) (Figure 7). The low- and high-risk group sizes equal those published. The published intermediate group (1,837) cannot be reconciled with the cohort total, whereas the file's 1,577 completes it and reproduces the published 2.2% rate. Reversing the post-dilation coding gave ROC-AUC 0.508. Basing the eGFR item on recalculated eGFR qualified 1,848 patients instead of 892 and gave ROC-AUC 0.789 and AP 0.090.

## Exploratory associations and attributions

In the 13-covariate logistic model with recorded eGFR (Table 5, specification A), previous PCI (odds ratio 6.71, 95% CI 2.88–15.61), LV (1.83 per SD) and WBC (1.97 per SD) were associated with higher odds of the recorded label. Post-dilation (0.15, 0.08–0.29), recorded eGFR (0.57 per SD, 0.45–0.72) and follow-up clopidogrel (0.48, 0.29–0.79) were associated with lower odds. Firth estimates were almost identical. Replacing recorded with recalculated eGFR (specification B) moved the eGFR estimate to 1.18 per SD (0.97–1.44), and removing clopidogrel (C) left it at 1.19. Other estimates moved little. The number of diseased vessels (1.32, 1.04–1.67) and the sirolimus-eluting stent flag (1.81, 1.01–3.23 in C) now had intervals excluding 1. These were small shifts within overlapping intervals.

For local TabPFN v3.5 on the R3 matrix, mean absolute Shapley values were largest for HbA1c (0.41), LDL cholesterol (0.36), stent brand (0.34), the two post-dilation fields (0.33 and 0.31), previous PCI (0.31) and binned LV (0.28) (Figure 6A). No single feature dominated: the largest contribution was under a tenth of the total of 5.31. Recalculated eGFR ranked 32nd. HbA1c and LV were chosen in all eight forward-selection resamples. Among the 21 rankings of the conventional models, absence of post-dilation appeared in the top 20 of 15 rankings and previous PCI in 9 (Figure 6B). HbA1c ranked first in five. In the earlier attribution run on the R1 matrix, CaI had ranked first under every method, with a mean absolute Shapley value twice that of the next feature. In rankings derived before R1, a field later removed or recalculated had ranked first in 16 of 21 conventional rankings.

# Discussion

The first analysis of this public file suggested that TabPFN could identify nearly every patient who went on to have VLST, with AP 0.92 and ROC-AUC near 1. The audit showed why that figure should not be taken at face value. The predictor matrix contained antiplatelet fields recorded during follow-up. The file also showed outcome-dependent recording differences that a flexible learner can exploit without any clinical signal: an eGFR that could not be reproduced from creatinine in most controls, systematically different number formats, inconsistent derived fields in cases and a troponin value repeated in a fifth of cases. When these were addressed in stages, discrimination fell at every stage and in every model, and local TabPFN, whose settings never changed, lost roughly half of its AP. Under the strictest controls TabPFN still ranked the recorded label better than tuned conventional learners, with AP about 27 times the prevalence. That residual discrimination is not explained by any recording difference we identified, but it has not been shown to be clinical either.

These findings fit a growing literature on shortcut learning. In imaging, models have recognised the hospital, the scanner or a radiographic label instead of the disease, and performance has collapsed at external sites [@zech2018; @degrave2021; @roberts2021]. Kapoor and Narayanan identified leakage in several hundred published machine-learning studies across many fields, and in one case study correcting it removed the apparent advantage of complex models over logistic regression [@kapoor2023]. The present file shows the tabular counterpart of these problems. The most damaging features were not obviously post-outcome variables but properties of recording: decimal precision, a derived renal field inconsistent with its inputs and a repeated placeholder value. A probe that saw nothing but decimal grids ranked cases with ROC-AUC 0.95. Agniel and colleagues showed that the timing of laboratory tests in health records can carry more prognostic information than their results [@agniel2018]. In a deposited research table, the analogous signal is how each record was transcribed. We do not know how these differences arose, and they may have an innocent explanation, for example separate abstraction of cases and controls. Whatever their source, they make an unaudited benchmark on this file uninterpretable.

The renal finding has clinical as well as statistical consequences. Recorded eGFR was 24 units lower in cases than in controls despite identical creatinine, and none of five documented equations, nor Cockcroft–Gault with plausible body weights, reproduced the controls' values. A renal effect is clinically plausible. Chronic kidney disease brings persistent inflammation, endothelial injury, vascular calcification and altered platelet and coagulation function [@saeed2024]. Renal impairment has been associated with stent thrombosis in large registries [@iakovou2005; @vanwerkum2009], and renal disease was among the predictors of thrombosis in the second year in the ARRIVE registry [@baran2011]. Patients on haemodialysis who have had a stent thrombosis also fare worse afterwards [@kakimoto2026], although that registry examined outcomes after the event rather than its first occurrence. It is precisely this plausibility that made the recorded difference persuasive: it appeared to confirm an expected association. With eGFR recalculated from the same creatinine, the inverse association disappeared and the odds ratio crossed one. A true renal effect on VLST remains plausible on external evidence, but these data neither support nor refute it, and a clinician reading the recorded table would have been misled. One item of the published score, eGFR below 90, depends on the recorded field. Using recalculated eGFR doubled the number of patients meeting that item and lowered the score's ROC-AUC only slightly, to 0.789. The remaining score items therefore carry most of its discrimination.

The comparison between learners was conducted under conditions that favour the conventional models. They were tuned within every training partition while local TabPFN was not, and tuning did not help them: in R1, where both versions exist, four of the five tuned models were worse than their defaults. With about 14 events in each inner validation fold, a random search mostly fits noise, as expected from the variance of model selection in small samples [@cawley2010; @riley2020]. The advantage of TabPFN is in keeping with its reported strengths on small tables [@hollmann2025]. It contrasts with the systematic finding that conventional machine learning rarely beats logistic regression in clinical prediction [@christodoulou2019] and with the advantage of tree ensembles on medium-sized tabular benchmarks [@grinsztajn2022; @shwartzziv2022]. At the same time, TabPFN lost more of its AP than the conventional models as controls were added: 65% for v3 and 48% for v3.5 between the unrestricted analysis and R3. A model designed to recognise relations between columns and patterns in values will detect an eGFR inconsistent with its creatinine, or a repeated placeholder, as readily as a clinical association. A high ranking for such a model is therefore a reason to audit the data before drawing a clinical conclusion. Hosted thinking at effort micro added nothing detectable over local v3.5 in R3, and we could not test higher effort within the service quota.

Calibration showed a further difference. Class weighting, used here as is common practice for rare outcomes, shifted the probabilities of logistic regression and the tree ensembles away from observed risk. Logistic regression predicted a mean risk of 26.6% against an event rate of 1.8%. This agrees with simulation evidence that imbalance corrections worsen calibration without improving discrimination [@goorbergh2022]. Local TabPFN v3.5, which was not reweighted, was close to calibrated on average. Calibration is essential for any model meant to inform decisions [@vancalster2019], but at this prevalence the decile plots rest on few events in the upper bins and should be read with that in mind.

The published score, evaluated without refitting on its own derivation patients, gave ROC-AUC 0.80 and AP 0.10 and separated observed risk from 0.5% to 8.7%. TabPFN's AP in R3 was higher, but this does not show that machine learning is better than the score. The score uses eight routinely available items, whereas the R3 matrix has 75 columns. The score was derived on these patients, whereas the machine-learning predictions are out-of-fold but come from a file whose residual recording differences remain. The score has also been tested in an external cohort [@wang2020], while the learners have not. Concordance with the published c-statistic does not mean the original analysis was reproduced, because that statistic was computed for time to event with censoring that was not reported. A fair comparison would give the learners the same eight inputs, use a fixed-horizon outcome and test both on independent data [@steyerberg2016].

The clinical associations are exploratory and correlate with the recorded label during variable follow-up. Previous PCI was the strongest and most consistent predictor across association and attribution analyses (odds ratio 6.2 to 6.7 across specifications). A history of PCI may mark more extensive coronary disease, repeated vessel injury and several treated sites, any of which could raise the likelihood of later thrombotic events [@klein2023], although these data cannot show that previous PCI itself contributes. The association agrees with the original model and with the inclusion of prior PCI in the Dangas score [@wang2020; @dangas2012], but agreement within the same derivation data is not independent confirmation. Independent cohorts point in a similar direction without testing the same variable. In the ARRIVE registry, prior myocardial infarction and multiple stenting, both markers of disease burden, predicted thrombosis in the second year after paclitaxel-eluting stent implantation [@baran2011], and prior infarction was associated with late stent thrombosis after ACS in ATLAS ACS 2–TIMI 51 [@chi2024]. After primary PCI for ST-elevation infarction, by contrast, drug-eluting stent use was the only independent predictor of VLST [@brodie2012]. The prognostic weight of previous PCI may therefore depend on the population, the stent generation and the other variables considered.

Post-dilation was associated with lower odds (odds ratio 0.15 in every specification) and ranked highly in every attribution method. High-pressure balloon inflation after deployment improves stent expansion and apposition to the vessel wall, and underexpansion and malapposition are recognised substrates of very late thrombosis in imaging studies [@fujii2005; @taniwaki2016; @adriaenssens2017]. In the PRESTIGE consortium, however, neoatherosclerosis was almost as common as malapposition in very late events, so the adequacy of the initial result cannot account for VLST on its own [@adriaenssens2017]. Clinical evidence is also mixed. In a Swedish registry of over 90,000 stents, post-dilation was not associated with lower stent thrombosis and was associated with more restenosis [@frobert2013], although that analysis was not restricted to definite very late events. Post-dilation was chosen by operators rather than randomised, so the association probably reflects in part the patients and lesions in which it was, or was not, performed.

The field labelled LV deserves separate comment, because binned LV was among the most influential features for TabPFN in R3 and was selected in every forward-selection resample. The field has been read as an index of left-ventricular diastolic function, which carries prognostic weight: tissue-Doppler evidence of raised filling pressure predicted cardiac death after ACS [@richardson2008], and more severe diastolic dysfunction predicted adverse long-term outcomes in patients with preserved ejection fraction [@seko2019]. Its integer range of 37 to 73 fits a left-ventricular end-diastolic dimension in millimetres better than any Doppler index, however, and a dilated ventricle would equally mark more advanced heart disease. Reduced systolic function has been associated with stent thrombosis [@iakovou2005; @vanwerkum2009], but none of these studies examined definite VLST, and in this file LV also carried a terminal-digit difference between cases and controls. Whether left-ventricular size or function adds to the prediction of VLST is therefore a fair clinical question that these data raise but cannot answer.

The lower odds associated with follow-up clopidogrel point in the same direction as trials of prolonged P2Y12 inhibition, in which continued therapy beyond one year reduced stent thrombosis at the cost of more bleeding [@mauri2014; @bonaca2015], and with the strong association between absence of clopidogrel therapy and thrombosis in the Dutch Stent Thrombosis Registry [@vanwerkum2009]. In this file, though, the field describes treatment at an undocumented time and is coded inconsistently in cases, so it cannot be read as the effect of prescribing clopidogrel at discharge. WBC was strongly associated with the label. A raised count may reflect inflammation, but it also rises with infection and many other conditions, which is why Wang et al. left it out of their score [@wang2020]. In ATLAS ACS 2–TIMI 51, a high count was associated with overall and early stent thrombosis but not with very late events [@chi2024]. Here WBC also carried the strongest recording difference, and once rounded it added little to discrimination. Diabetes, HbA1c, stents per lesion, total stent length and fibrinogen did not have intervals excluding one in any specification. The number of diseased vessels did once eGFR was recalculated, and the sirolimus-eluting stent flag only when clopidogrel was also removed. The original Cox model retained diabetes, three-vessel disease, stents per lesion and stent type [@wang2020]. Differences in model form, adjustment set and outcome definition, together with only 92 events, readily explain the discrepancies, and an interval that includes one does not show that a variable is clinically irrelevant. Glycaemic and lipid variables ranked highly in the attributions. Diabetes is an established correlate of stent thrombosis [@iakovou2005; @vanwerkum2009], but attribution ranks describe how a model separates labels in this file and are not effect estimates [@rudin2019].

These results have three implications. For investigators reusing this dataset, follow-up time, WBC and the medication fields should not be used as baseline predictors, eGFR and its derived fields should be recalculated, the CaI placeholder should be neutralised, and terminal digits of LV should be hidden from models. More generally, a very high score for a classifier on a public clinical table should prompt a recording audit, and results should be reported across a sequence of controls rather than as one number. Our probe of decimal precision is simple enough to run on any such file. For clinicians, the data do not support using any of these models to guide the duration of antiplatelet therapy, a decision that needs evidence on the balance of ischaemic and bleeding outcomes [@yeh2016; @costa2017; @valgimigli2018]. A clinically useful model for VLST would need a defined prediction time, predictors limited to information available then, an outcome window with complete follow-up or a landmark or survival approach that handles censoring and competing death, external validation, and assessment of calibration and of net benefit at clinically relevant thresholds [@collins2024; @steyerberg2016; @vickers2006]. The external cohort of Wang et al. would be a natural first test, provided that predictor definitions and measurement times can be harmonised [@wang2020]. Only a model that passed these steps could responsibly be used to plan the intensity of follow-up or to inform antiplatelet decisions for individual patients.

## Strengths and limitations

The study's strengths are a reproducible audit of a public dataset, a single nested cross-validation shared by every model and every stage, a design that favoured the comparators, paired bootstrap comparisons, a replicate run and full reporting of every stage and sensitivity analysis. Every number can be regenerated from the stored predictions.

Several limitations apply. All analyses use one file from one centre in China, and the patients were treated for ACS; their profile may differ from that of patients with stable coronary disease or those treated elsewhere [@wang2020]. Only 92 patients had a definite event, which limits the precision of every clinical estimate. The controls remove only the recording differences we detected. The LVEF pattern was not addressed, and precision equalisation still lowered AP in R3 by about a third, so residual artefacts probably remain. The controls were chosen after diagnostics on the same file and were not preregistered. We specified each stage before seeing its results and reported every one, and the sensitivity analyses bound the cost of the two most debatable removals, but a reader may reasonably prefer a different set. The label is not a fixed-horizon outcome and deaths after discharge are undocumented. Measurement times of laboratory variables and the meaning of LV and CaI could not be confirmed, because the original authors could not be reached. The evaluation used a single nested cross-validation per configuration, hyperparameter search with few events per inner fold, untuned local TabPFN and bootstrap intervals conditional on the fitted predictions. LightGBM was not bit-reproducible. Hosted models ran on a service whose internal procedures are undocumented and at different effort levels before and after R1. No independent cohort with the same variables was available, and the original external cohort is not public. The association analyses had about seven events per covariate and selected covariates after screening. Attributions were computed on a 70/30 split and, for TabPFN, only for the local model. Several clinical determinants could not be examined. Stent expansion and apposition assessed by intravascular imaging, changes in adherence to antiplatelet therapy over follow-up, and conditions other than inflammation that raise WBC were not recorded, and the timing of antiplatelet use cannot be separated from differences in prescribing and follow-up care [@adriaenssens2017; @klein2023]. Finally, definite VLST required angiographic confirmation, so events not investigated by angiography, including sudden deaths, may have been missed.

# Conclusions

In the public derivation file of a published VLST score, the near-perfect discrimination first obtained with a tabular foundation model was produced largely by follow-up treatment data and by outcome-dependent recording differences, including an eGFR inconsistent with creatinine, different number formats and a repeated troponin value. When these were addressed in stages, AP fell at every stage and in every model. Under the strictest controls, TabPFN still ranked the recorded label better than tuned conventional learners and better than the published eight-item score. Because recording differences remain, one highly ranked variable is undefined and the label lacks a fixed horizon, these figures are an upper bound for this file rather than evidence of clinical predictive performance. A model for VLST after PCI remains to be developed with clearly timed predictors and a fully observed outcome window, and validated in independent data.

# Declarations

**Ethics approval and consent to participate.** This secondary analysis used publicly available, de-identified data released under a CC0 1.0 dedication. The original study received ethics approval (No. 2013-256) and obtained written informed consent from all participants [@wang2020]. [Statement on local ethics review to be added by the authors.]

**Data availability.** The source data are available from Figshare [@wangdata]. Analysis code, run manifests and all out-of-fold prediction files are available at [repository URL and commit].

**Competing interests.** [To be completed by the authors.]

**Funding.** [To be completed by the authors.]

**Authors' contributions.** [CRediT statement to be completed by the authors.]

**Use of AI-assisted tools.** [To be completed by the authors in line with the target journal's policy.]

**Acknowledgements.** We thank Wang and colleagues for making their data publicly available.

\newpage

# Tables

Table: **Table 1.** Characteristics of patients with and without recorded very late stent thrombosis.

| Characteristic | No VLST (n = 5,093) | VLST (n = 92) | P |
|:---|---:|---:|---:|
| Age, years | 59.8 (9.9) | 60.7 (11.3) | 0.46 |
| Men | 3,489 (68.5) | 68 (73.9) | 0.27 |
| Diabetes | 1,293 (25.4) | 36 (39.1) | 0.003 |
| Hypertension | 2,670 (52.4) | 51 (55.4) | 0.57 |
| Current smoker | 2,860 (56.2) | 54 (58.7) | 0.63 |
| Previous myocardial infarction | 347 (6.8) | 10 (10.9) | 0.13 |
| Previous PCI^a^ | 94 (1.8) | 10 (10.9) | < 0.001 |
| Admission with acute myocardial infarction^a^ | 3,095 (60.8) | 65 (70.7) | 0.054 |
| Three-vessel disease | 1,422 (27.9) | 42 (45.7) | < 0.001 |
| Number of diseased vessels | 1.87 (0.82) | 2.18 (0.84) | < 0.001 |
| Stents per lesion | 1.21 (0.46) | 1.42 (0.65) | < 0.001 |
| Total stent length, mm | 31.7 (15.6) | 38.5 (20.7) | 0.001 |
| Minimum stent diameter, mm | 2.99 (0.41) | 2.92 (0.39) | 0.11 |
| Sirolimus-eluting stent^b^ | 3,502 (68.8) | 76 (82.6) | 0.004 |
| Post-dilation performed^c^ | 2,496 (49.0) | 14 (15.2) | < 0.001 |
| LVEF, % | 55.2 (4.5) | 54.6 (3.7) | 0.033 |
| LV^d^ | 44.5 (4.0) | 49.1 (4.2) | < 0.001 |
| White-cell count, ×10^9^/L | 8.75 (3.24) | 12.49 (3.92) | < 0.001 |
| Creatinine, µmol/L | 72.5 (24.8) | 72.4 (19.0) | 0.88 |
| eGFR as recorded, mL/min/1.73 m² | 120.0 (34.1) | 95.9 (19.6) | < 0.001 |
| eGFR recalculated (CKD-EPI 2009), mL/min/1.73 m² | 91.9 (17.7) | 91.5 (18.4) | 0.69 |
| HbA1c, %^a^ | 5.80 (1.61) | 6.27 (1.53) | < 0.001 |
| LDL cholesterol, mmol/L | 2.86 (0.81) | 3.05 (1.08) | 0.33 |
| Fasting glucose, mmol/L | 6.70 (2.73) | 7.82 (3.98) | 0.025 |
| Fibrinogen, g/L | 3.17 (0.88) | 3.37 (1.01) | 0.012 |
| CaI^d^ | 37.4 (61.6) | 40.5 (72.3) | 0.051 |
| Aspirin during follow-up^e^ | 3,148 (61.8) | 45 (48.9) | 0.012 |
| Clopidogrel during follow-up^e^ | 2,368 (46.5) | 28 (30.4) | 0.002 |
| DAPT during follow-up^e^ | 2,260 (44.4) | 35 (38.0) | 0.23 |

Values are mean (SD) or n (%). P values are from Welch's t-test or the Mann–Whitney U test for continuous variables and from the χ² or Fisher's exact test for binary variables, unadjusted. ^a^Differs from the published baseline table (see Results). ^b^Field labelled PES in the file; frequencies and brands correspond to sirolimus-eluting stents. ^c^Field labelled 1.1:1 post-dilation; its complement is the score item "no post-dilation". ^d^Dataset labels whose definitions were not documented; CaI matches the published peak troponin I. ^e^Therapy recorded during follow-up, not at discharge. DAPT, dual antiplatelet therapy; eGFR, estimated glomerular filtration rate; LV, see footnote d; LVEF, left-ventricular ejection fraction; PCI, percutaneous coronary intervention.

Table: **Table 2.** Recording audit of the public derivation file.

| Property | No VLST (n = 5,093) | VLST (n = 92) |
|:---|---:|---:|
| Position in the file | Rows 1–5,093 | Rows 5,094–5,185 |
| Decimal places in raw laboratory text | 3 | 0–2 |
| Integer-valued WBC, n (%) | 3,780 (74.2) | 0 (0) |
| LV ending in an even digit, % | 65.1 | 47.8 |
| Recorded eGFR within ±1 of CKD-EPI 2009, n (%) | 2,243 (44.0) | 50 (54.3) |
| Recorded eGFR within ±2% of any of five equations, % | 44 | 85 |
| eGFR < 90 mL/min/1.73 m², recorded / recalculated, % | 16.9 / 35.6 | 34.8 / 40.2 |
| DAPT = 1 consistent with aspirin plus P2Y12 inhibitor | 2,260 / 2,260 | 27 / 35 |
| CaI exactly 0.034, n (%) | 10 (0.2) | 20 (21.7) |
| LVEF exactly 56%, n (%) | 733 (14.4) | 23 (25.0) |

A classifier given only 243 indicators of decimal precision, with no clinical values, reached AP 0.427 and ROC-AUC 0.952 in 5-fold cross-validation. Abbreviations as in Table 1.

Table: **Table 3.** Main analysis (R3): pooled out-of-fold discrimination, calibration and operating point (75 predictors; 5 × 4 nested cross-validation; 92 events).

| Model | Tuned | AP (95% interval) | ROC-AUC (95% interval) | Scaled Brier | Events detected | False positives |
|:---|:---:|:---:|:---:|---:|---:|---:|
| TabPFN v3.5, hosted thinking (effort micro) | Yes | 0.475 (0.381–0.583) | 0.957 (0.936–0.975) | 0.28 | 43 | 55 |
| TabPFN v3.5, local | No | 0.465 (0.372–0.567) | 0.947 (0.921–0.969) | 0.28 | 45 | 52 |
| XGBoost | Yes | 0.266 (0.191–0.358) | 0.871 (0.826–0.912) | −0.03 | 34 | 105 |
| TabPFN v3, local | No | 0.250 (0.183–0.356) | 0.900 (0.863–0.932) | 0.13 | 32 | 91 |
| LightGBM | Yes | 0.229 (0.165–0.322) | 0.870 (0.827–0.911) | 0.07 | 29 | 66 |
| CatBoost | Yes | 0.181 (0.123–0.267) | 0.826 (0.781–0.869) | 0.03 | 30 | 118 |
| Logistic regression | Yes | 0.094 (0.067–0.148) | 0.783 (0.720–0.837) | −6.33 | 25 | 216 |
| Random forest | Yes | 0.068 (0.046–0.117) | 0.772 (0.728–0.812) | −1.08 | 30 | 164 |
| Wang integer score (frozen, apparent) | — | 0.103 | 0.801 | — | — | — |

Intervals are percentiles of 2,000 stratified bootstrap resamples of the stored predictions. The scaled Brier score is 1 − Brier/0.0174; zero corresponds to predicting the prevalence for everyone. Events detected and false positives are summed over the outer folds at thresholds maximising F1 in the inner folds. Conventional models were tuned by inner random search; hosted TabPFN was fitted against AP. The Wang score was applied to its own derivation patients and is not cross-validated.

Table: **Table 4.** Pooled out-of-fold AP (95% bootstrap interval) across the sequence of controls.

| Model | Unrestricted (80) | R1 (76) | R3, CaI censored (76) | **R3 (75)** | R3 + rounded WBC (76) |
|:---|:---:|:---:|:---:|:---:|:---:|
| TabPFN v3.5, hosted thinking | 0.921 (0.878–0.961)^a^ | 0.724 (0.639–0.807) | 0.522 (0.426–0.624) | **0.475 (0.381–0.583)** | not run |
| TabPFN v3.5, local | 0.896 (0.845–0.943) | 0.668 (0.583–0.757) | 0.482 (0.391–0.585) | **0.465 (0.372–0.567)** | 0.516 (0.422–0.625) |
| XGBoost | 0.632 (0.533–0.725)^b^ | 0.409 (0.313–0.514) | 0.234 (0.151–0.332) | **0.266 (0.191–0.358)** | 0.288 (0.211–0.388) |
| LightGBM | 0.627 (0.531–0.720)^b^ | 0.389 (0.294–0.493) | 0.277 (0.195–0.380) | **0.229 (0.165–0.322)** | 0.250 (0.175–0.347) |
| TabPFN v3, local | 0.715 (0.626–0.807) | 0.322 (0.237–0.426) | 0.257 (0.189–0.362) | **0.250 (0.183–0.356)** | 0.323 (0.251–0.433) |
| CatBoost | 0.571 (0.475–0.673)^b^ | 0.344 (0.251–0.452) | 0.150 (0.098–0.229) | **0.181 (0.123–0.267)** | 0.178 (0.119–0.260) |
| Logistic regression | 0.260 (0.183–0.359)^b^ | 0.096 (0.068–0.149) | 0.093 (0.066–0.148) | **0.094 (0.067–0.148)** | 0.137 (0.100–0.205) |
| Random forest | 0.351 (0.266–0.463)^b^ | 0.202 (0.147–0.297) | 0.094 (0.064–0.154) | **0.068 (0.046–0.117)** | 0.100 (0.067–0.169) |
| *TabPFN v3.5 local after precision equalisation* | *0.844* | *0.443* | *0.322* | ***0.327*** | *0.382* |
| *XGBoost after precision equalisation* | *0.581* | *0.237* | *0.187* | ***0.206*** | *0.210* |

Number of predictors in parentheses. All runs share the same outer folds and seed. ^a^Hosted effort "high" in the unrestricted analysis and "micro" in later runs. ^b^Library defaults; conventional models were tuned in all later runs. A replicate R3 run gave 0.478 for hosted TabPFN and 0.214 for LightGBM, with all other arms identical.

Table: **Table 5.** Exploratory multivariable logistic regression for the recorded VLST label: odds ratios (95% CI).

| Covariate | A: recorded eGFR | B: recalculated eGFR | C: B without clopidogrel |
|:---|:---:|:---:|:---:|
| Previous PCI | 6.71 (2.88–15.61) | 6.74 (2.93–15.51) | 6.22 (2.73–14.18) |
| Post-dilation performed | 0.15 (0.08–0.29) | 0.15 (0.08–0.28) | 0.15 (0.08–0.27) |
| WBC, per SD | 1.97 (1.67–2.33) | 2.04 (1.72–2.42) | 2.04 (1.72–2.42) |
| LV, per SD | 1.83 (1.54–2.18) | 1.93 (1.62–2.30) | 1.91 (1.60–2.27) |
| eGFR, per SD | 0.57 (0.45–0.72) | 1.18 (0.97–1.44) | 1.19 (0.97–1.45) |
| Clopidogrel during follow-up | 0.48 (0.29–0.79) | 0.51 (0.31–0.82) | — |
| Number of diseased vessels, per SD | 1.21 (0.95–1.54) | 1.32 (1.04–1.67) | 1.32 (1.04–1.67) |
| Stents per lesion, per SD | 1.42 (0.97–2.08) | 1.39 (0.96–2.00) | 1.39 (0.96–2.01) |
| Total stent length, per SD | 1.16 (0.78–1.73) | 1.17 (0.80–1.71) | 1.16 (0.79–1.71) |
| Sirolimus-eluting stent | 1.73 (0.95–3.15) | 1.75 (0.98–3.13) | 1.81 (1.01–3.23) |
| Diabetes | 1.45 (0.80–2.65) | 1.58 (0.87–2.87) | 1.67 (0.92–3.02) |
| HbA1c, per SD | 0.96 (0.72–1.27) | 0.98 (0.75–1.29) | 0.97 (0.74–1.27) |
| Fibrinogen, per SD | 1.02 (0.85–1.24) | 1.08 (0.90–1.31) | 1.09 (0.90–1.32) |

Wald intervals. One SD is 34.0 mL/min/1.73 m² for recorded and 17.7 for recalculated eGFR. Covariates were chosen after univariate screening, so estimates are descriptive. WBC and unbinned LV are retained here although they are excluded from or transformed in the prediction matrices. Abbreviations as in Table 1.

\newpage

# Figures

![**Figure 1.** Study design. The public derivation file was audited before modelling. Leakage and recording-artefact controls were then added in stages; R3 is the main analysis and sensitivity runs vary its two most debatable choices. Every run used the same nested cross-validation folds. CaI, dataset field matching peak troponin I; LV, undefined dimension field; TSSI, time since stent implantation; WBC, white-cell count.](figures/Figure1_study_design.png){width=100%}

![**Figure 2.** Recording differences between patients with and without VLST. (A) Recorded eGFR against eGFR recalculated with the CKD-EPI 2009 equation from the same creatinine, age and sex. Most controls lie above the line of identity, whereas most cases lie on it. (B) Share of patients with each recording property. None of these properties is expected to differ by outcome if both groups were recorded in the same way.](figures/Figure2_recording_audit.png){width=100%}

![**Figure 3.** Discrimination of the recorded VLST label in the main analysis (R3). (A) Precision–recall and (B) ROC curves of pooled out-of-fold predictions from the 5 × 4 nested cross-validation; values in the legends are AP and ROC-AUC. The dotted line in (A) marks the prevalence, the AP of a non-informative ranking. Hosted TabPFN used thinking effort "micro".](figures/Figure3_R3_pr_roc.png){width=100%}

![**Figure 4.** Pooled out-of-fold AP across the sequence of controls, with 95% bootstrap intervals. The main analysis (R3) is drawn in heavier blue. Hosted TabPFN ran at effort "high" in the unrestricted analysis and at "micro" afterwards; conventional models used defaults in the unrestricted analysis and were tuned afterwards. The dotted line marks the prevalence.](figures/Figure4_sequence_of_controls.png){width=100%}

![**Figure 5.** Calibration in the main analysis (R3). (A) Observed proportion with VLST against mean predicted probability in deciles of predicted risk; the dashed line is perfect calibration. Logistic regression and random forest lie outside the plotted range. (B) Scaled Brier score; values below zero are worse than predicting the prevalence for everyone, and the logistic-regression bar is truncated.](figures/Figure5_calibration.png){width=100%}

![**Figure 6.** Exploratory attributions on the R3 matrix. (A) Mean absolute Shapley value (class-1 logit scale) for local TabPFN v3.5 fitted on a 70% training split, over 1,556 held-out patients; the 12 largest of 75 features are shown. (B) Number of the 21 conventional-model rankings (seven models × three methods) in which a feature appeared among the top 20. Attributions describe the fitted models, not causal effects.](figures/Figure6_attribution.png){width=100%}

![**Figure 7.** Observed VLST rate by the frozen Wang integer score. Labels give events/patients at each score; shading marks the published low, intermediate and high categories, with their observed rates at the top. Pale bars are scores held by fewer than 20 patients, and the bar for the single patient with 16 points is truncated. The dashed line marks the prevalence.](figures/Figure7_wang_score.png){width=100%}

\newpage

# Supplementary material

## Supplementary Note S1. Coding of post-dilation in the published score

The file stores two exact complements, "1.1:1 post-dilation" and "no post-dilation". The original article lists "no post-dilation" with a regression coefficient of +1.93 and 4 risk points, and its abstract and discussion name the absence of post-dilation as a risk factor [@wang2020]. The same table gives a hazard ratio of 0.145, which equals exp(−1.93), and the published baseline table labels as "no post-dilation" the frequencies (49.0% of controls and 15.2% of cases) that the file stores under "1.1:1 post-dilation". Both of these entries are what a reversed reference category would produce, and neither can be reconciled with a positive coefficient and positive points. We therefore assigned the 4 points to absence of post-dilation before any metric was computed; the opposite coding gave ROC-AUC 0.508.

## Supplementary Table S3. Registry of benchmark runs

| Run | Date (2026) | Predictors | Beyond the common controls | Conventional models | Hosted TabPFN | Role |
|:---|:---|:---:|:---|:---|:---|:---|
| Unrestricted | 17 Sep | 80 | — | Defaults | v3.5 and v3, effort high | Sensitivity |
| R1 | 16 Nov | 76 | Medication fields removed; eGFR and CKD fields recalculated | Random search | v3.5, effort micro | Sensitivity |
| R3 | 15 Nov | 75 | As R1; CaI removed; LV in 5-mm bins | Random search | v3.5, effort micro | Main |
| R3 replicate | 14 Nov | 75 | As R3 | Random search | v3.5, effort micro | Reproducibility |
| R3, CaI censored | 16 Nov | 76 | As R1; CaI floored at 0.1; LV in 5-mm bins | Random search | v3.5, effort micro | Sensitivity |
| R3 + rounded WBC | 19 Nov | 76 | As R3; WBC kept, rounded to whole numbers | Random search | Not run | Sensitivity |

All runs used the unmodified file, stratified 5 × 4 nested cross-validation with seed 42 and one NVIDIA T4 GPU. The common controls are exclusion of identifiers, TSSI and WBC; rounding of creatinine, CaI, fibrinogen and fasting glucose; and a stent-brand codebook fitted within training partitions. An earlier R1 run with default conventional models (7 November) is reported only for the comparison of tuned and default settings.

## Supplementary Table S4. Agreement of recorded eGFR with documented equations

| Equation | No VLST, % within ±2% | VLST, % within ±2% |
|:---|---:|---:|
| CKD-EPI 2009 [@levey2009] | 44.0 | 57.6 |
| CKD-EPI 2021 [@inker2021] | 12.2 | 20.7 |
| MDRD, constant 175 [@levey2006] | 4.0 | 12.0 |
| MDRD, constant 186 [@levey2006] | 7.3 | 23.9 |
| Modified MDRD for Chinese patients [@ma2006] | 0 | 9.8 |
| Any of the five | 44 | 85 |

For controls not matched by any equation, the Cockcroft–Gault formula [@cockcroft1976] would require a median body weight of 110 kg (interquartile range 101–121) to reproduce the recorded value.

Supplementary Tables S1 (variable dictionary) and S2 (search spaces and tuned settings), and the remaining supplementary tables, are provided as separate files generated from the analysis repository.

![**Supplementary Figure S1.** Leakage contrast on one stratified 70/30 split without oversampling: hold-out AP with leakage (follow-up time and WBC retained, no rounding, brand codebook fitted on all rows) and without leakage (common controls) for seven conventional models tuned by 5-fold grid search. The dotted line marks the prevalence.](figures/FigureS1_leakage_contrast.png){width=80%}
