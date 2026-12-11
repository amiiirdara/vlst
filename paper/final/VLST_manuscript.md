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

**Word count:** abstract 299; main text 6,395 · **Tables:** 5 · **Figures:** 7

\newpage

# Abstract

**Background.** Very late stent thrombosis (VLST) is rare, and dedicated scores discriminate it only moderately. Small public files used to compare learners with such scores are vulnerable to leakage and recording differences.

**Methods.** We reanalysed the public derivation file of Wang et al. (5,185 patients with acute coronary syndrome treated by PCI; 92 definite VLST events). After a recording audit, leakage and artefact controls were added in stages (80, 76 [R1] and 75 [R3, main analysis] predictors). Tuned conventional learners and local and hosted TabPFN shared one 5 × 4 nested cross-validation. Further runs separated the parts of R1, relaxed each R3 rule, removed all laboratory and echocardiographic fields (index-anchored, 59 predictors) and, as a negative control, used decimal-precision indicators only. The primary metric was pooled out-of-fold average precision (AP).

**Results.** Recorded eGFR was not reproducible from creatinine in 56.0% of controls; formatting and a repeated troponin value also differed by outcome. AP of local TabPFN v3.5 fell from 0.896 to 0.668 to 0.465 (95% interval 0.372–0.567). Recalculating eGFR alone accounted for the fall to R1 (0.656); removing the medication fields alone changed nothing (0.899). In R3, TabPFN exceeded tuned XGBoost (0.266) by 0.199 (0.105–0.292). Index-anchored AP was 0.143 (0.092–0.223; ROC-AUC 0.805), not detectably different from the frozen published score (0.103; ROC-AUC 0.801). Decimal-precision indicators alone gave AP 0.35–0.54, with no advantage for TabPFN. Recalculated eGFR also removed the inverse eGFR association (odds ratio 1.18 per SD, 0.97–1.44).

**Conclusions.** Most of the near-perfect discrimination first seen in this file came from recording differences, chiefly an inconsistent eGFR. TabPFN's advantage did not come from reading number formats, but most of what remained rested on fields of undocumented timing; with information fixed at the index procedure, discrimination matched the published score. R3 is an upper bound for this file, not evidence of clinical value.

**Keywords:** very late stent thrombosis; percutaneous coronary intervention; machine learning; tabular foundation model; data leakage; data quality; risk score; average precision

\newpage

# Introduction

Stent thrombosis is among the most serious complications of percutaneous coronary intervention (PCI). It usually presents as myocardial infarction, carries a high early mortality and requires emergency angiography and usually repeat PCI [@iakovou2005; @armstrong2012; @kimura2010; @klein2023]. In a recent Japanese registry, 6% to 7% of survivors had a second thrombosis within three years [@kakimoto2026]. Thrombosis more than one year after implantation is classified as very late stent thrombosis (VLST) [@cutlip2007; @garcia2018]. With first-generation drug-eluting stents it accrued at a steady annual rate [@daemen2007; @wenaweser2008], and newer devices have lowered but not removed the risk [@palmerini2012]. Delayed arterial healing, neoatherosclerosis, malapposition and underexpansion underlie many very late events [@joner2006; @nakazawa2011; @taniwaki2016; @adriaenssens2017], and registries add diabetes, renal impairment, presentation with an acute coronary syndrome (ACS) and procedural complexity as clinical correlates [@iakovou2005; @vanwerkum2009; @byrne2015].

Prolonged dual antiplatelet therapy (DAPT) reduces stent thrombosis and myocardial infarction at the cost of more bleeding [@mauri2014; @bonaca2015], so guidelines tailor its duration to each patient's ischaemic and bleeding risks [@valgimigli2018; @byrne2023]. The DAPT, PRECISE-DAPT and PARIS scores inform that trade-off but target broader outcomes than VLST [@yeh2016; @costa2017; @baber2016]. An estimate of very late thrombotic risk could also shape follow-up, with closer review and earlier investigation for patients at higher risk and fewer visits for those at lower risk [@klein2023; @byrne2023]. Dedicated VLST scores are few and discriminate modestly [@dangas2012; @baran2011; @godschalk2018]. Wang et al. derived an eight-item integer score from 5,185 Chinese patients with ACS treated by PCI, reported c-statistics of 0.80 at derivation and 0.82 in an external cohort, and deposited the derivation data publicly [@wang2020; @wangdata].

Machine-learning models for outcomes after PCI often carry a high risk of bias and little external validation, and their gains over regression are inconsistent [@zaka2025; @nayebirad2025; @christodoulou2019]. Most target mortality, bleeding or composite events rather than VLST [@alaref2019; @dascenzo2021], an outcome rare enough that the choice of performance measure itself matters [@saito2015]. Gradient-boosted tree ensembles have generally led on tabular data [@grinsztajn2022; @shwartzziv2022], but TabPFN, a transformer pretrained on synthetic tasks that predicts by in-context learning from the training rows, has outperformed tuned ensembles on many small tables [@hollmann2023; @hollmann2025]. Its newest checkpoints, and a hosted mode that spends extra fitting computation on a metric chosen by the user, have not been evaluated in peer-reviewed clinical work [@jager2026; @priorlabs2026].

Small files with rare outcomes, reused by people who did not collect them, carry a specific risk. Data leakage, in which predictors encode the outcome or information recorded after the prediction time, is among the commonest causes of irreproducible machine-learning results [@kaufman2012; @kapoor2023]. Models can also learn shortcuts from the way data were generated, such as the hospital or scanner in medical imaging [@geirhos2020; @zech2018; @degrave2021; @roberts2021] or the timing of laboratory tests in health records [@agniel2018]. Checks of recording precision, terminal digits and internal consistency, routine in central statistical monitoring of trials [@buyse1999; @venet2012], are rarely applied before a public clinical table is used to benchmark classifiers.

We returned to the Wang derivation file with newer methods, as groundwork for future studies of VLST prediction. We aimed to audit the file for recording properties that could produce discrimination unrelated to clinical risk; to compare conventional learners and TabPFN under one nested cross-validation while adding leakage and recording-artefact controls in stages; to evaluate the published score, unchanged, on the same labels; and to describe clinical associations and model attributions as hypotheses. Prediction at discharge of VLST in the years after PCI motivated the design, but this study does not establish such a model.

# Methods

## Data source and study population

This was a retrospective secondary analysis of the public derivation cohort of Wang et al. [@wang2020; @wangdata]: consecutive adults with ACS who underwent PCI at the First Hospital of Jilin University, China, between January 2014 and June 2015 and gave written informed consent. Patients with expected survival under one year, severe organ failure, malignancy or planned surgery requiring interruption of antiplatelet therapy were excluded, as were those who died before discharge, declined follow-up interviews or were lost to follow-up. Of 6,038 eligible patients, 5,185 were enrolled; all received newer-generation drug-eluting stents and at least one year of DAPT. The study was approved by the institutional ethics committee (No. 2013-256) and registered (NCT03491891), and the file is released under a CC0 1.0 dedication [@wangdata]. No new participants were enrolled. The file has one row per patient and 92 VLST events (prevalence 1.77%); we analysed it as deposited and verified its SHA-256 hash in every run. The external validation cohort (n = 2,058) is not public. The analysis was not preregistered.

## Outcome and prediction time

The outcome was the file's binary stent thrombosis field, defined by the source study as definite stent thrombosis more than one year after implantation under the Academic Research Consortium criteria, confirmed angiographically and adjudicated by two interventional cardiologists [@wang2020; @cutlip2007]. Time zero was the index PCI. A "time since stent implantation" (TSSI) field ranged from 380 to 1,575 days in cases (median 736) and from 1,241 to 1,605 days in controls (median 1,419); it is time to the event in cases and to the end of follow-up in controls, and its medians do not reproduce the published median follow-up (1,502 days) or time to VLST (697 days) [@wang2020]. The label therefore records VLST at any time during follow-up of variable length: 12 events occurred after four years, while 3,090 of 5,093 event-free patients (60.7%) were followed for less than four years. Deaths after discharge are not recorded. The intended prediction time was discharge, the earliest point at which in-hospital results such as peak troponin are available. Every analysis here estimates how well recorded variables discriminate the recorded label; none evaluates a fixed-horizon risk model.

## Candidate predictors

After removal of identifiers, the outcome and TSSI, 81 candidate predictors remained (Supplementary Table S1). No data dictionary was deposited, so several definitions were inferred by matching the file against the published baseline table [@wang2020]. The aspirin, clopidogrel, ticagrelor and DAPT fields describe treatment during follow-up: aspirin was recorded in only 61.8% of event-free patients, although all had received at least a year of DAPT. The field labelled CaI matches the published means and standard deviations of peak troponin I, but its units and timing are undocumented. A field labelled LV (integers 37 to 73) has no published counterpart; its range fits a left-ventricular dimension in millimetres, but we make no physiological interpretation of it. The flag labelled PES matches the published frequencies of sirolimus-eluting stents, and every brand coded PES = 1 is sirolimus-eluting. Creatinine is in µmol/L, and the CKD stage and eGFR < 60 and < 90 flags are exact functions of recorded eGFR. There were no missing values.

## Recording audit

Before modelling we checked row order, the decimal places in the raw text of each numeric field, integer-valued entries, terminal digits, values repeated within a group, the internal consistency of derived fields and agreement with the published table, as in central statistical monitoring of trials [@buyse1999; @venet2012]. We recalculated eGFR with the 2009 CKD-EPI equation [@levey2009] and tested four other documented equations (Supplementary Note S2). As a probe of formatting alone, a histogram gradient-boosting classifier was trained in 5-fold cross-validation on 243 binary indicators of whether each raw numeric value lay on a 0-, 1- or 2-decimal grid, with no clinical magnitudes.

## Leakage and recording-artefact controls

We distinguished *data leakage*, meaning predictors that encode the outcome or were recorded after the prediction time [@kaufman2012; @kapoor2023], from *outcome-dependent recording differences* in how values were recorded or exported, whose origin we do not assume. Controls were added in stages, each after a diagnostic finding in this file (Figure 1) and each specified completely before its results were seen, and every stage is reported.

Four controls were applied in every run, giving the 80-predictor unrestricted analysis. TSSI was excluded because it encodes the outcome in a binary classifier. White-cell count (WBC) was excluded because its recording precision almost separated cases from controls; Wang et al. had also left it out of their score [@wang2020]. Creatinine, CaI, fibrinogen and fasting glucose were rounded to 0, 2, 1 and 1 decimal places, a row-wise rule that uses no outcome information. Stent brands with fewer than 30 training observations were grouped as "other", with the grouping fitted within each training partition. R1 (76 predictors) removed the four follow-up antiplatelet fields and replaced recorded eGFR and its three derived fields with CKD-EPI 2009 values, a fixed formula applied to each patient's own values. R3 (75 predictors), the main analysis, removed CaI, because the exact value 0.034 was concentrated in cases and CaI ranked first under every attribution method in R1, and rounded LV to 5-mm bins, which removes its terminal-digit difference while keeping its magnitude.

## Sensitivity analyses and checks of the controls

Two variants of R3 bounded its most debatable choices: CaI retained with every value below 0.1 set to 0.1 (298 patients: 21 cases and 277 controls), and WBC retained after rounding to whole numbers. A replicate of R3 with identical code on a second compute account checked reproducibility; the run that gave the smaller TabPFN lead over LightGBM is reported as the main record.

After the R3 results were known, two questions remained: whether the controls had removed useful clinical information along with the artefacts, and whether what remained depended on measurements of uncertain timing. Seven further runs, each specified in full before it was run, addressed them (Supplementary Table S3). Two separated the parts of R1, either only removing the medication fields or only recalculating eGFR. Two varied the LV rule. Lowering every odd value by 1 mm hides the terminal digit at 2-mm resolution and, because cases held more odd values, works against them; leaving LV unrounded gives an upper bound on what the field can add. A least restrictive run combined R1 with CaI censored at 0.1, LV in even millimetres and rounded WBC (77 predictors). An index-anchored run removed from R3 every laboratory and echocardiographic field (LV, LVEF, WBC, haemoglobin, platelets, creatinine, eGFR and its derived flags, lipids, fasting glucose, HbA1c and fibrinogen; 59 predictors). It kept demographics, history, presentation, angiographic and procedural characteristics and stent type, which are fixed by the index admission, and was prompted by the laboratory profile of the cases (see Results), for which no sampling time is recorded. Finally, as a negative control, every model received only the 243 decimal-precision indicators under the same nested protocol; a model that leads here owes part of its lead elsewhere to reading recording format. These runs used the R3 folds and settings without the hosted arm.

In every run, precision equalisation rounded each numeric column to the coarsest precision in its raw text and refitted the local and conventional models on the same folds. Because it also discards genuine resolution, the fall it produces is an upper bound on the share of discrimination due to formatting. A separate contrast on one 70/30 split showed the inflation that a naive analysis would report (Supplementary Note S2).

## Models

The conventional models were logistic regression, random forest [@breiman2001], XGBoost [@chen2016], LightGBM [@ke2017] and CatBoost [@prokhorenkova2018], implemented with scikit-learn [@pedregosa2011] and the respective libraries, with class weighting, and with median imputation, standardisation and one-hot encoding of stent brand fitted within training partitions. From R1 onwards each was tuned inside every outer training partition by a random search of 20 configurations [@bergstra2012] scored by AP on the inner folds (Supplementary Table S2); the unrestricted analysis used library defaults. TabPFN ran in three arms [@hollmann2025; @jager2026]: untuned local v3 and v3.5 checkpoints, and hosted v3.5 in thinking mode, which according to the vendor "uses more compute during fitting" against a chosen metric [@priorlabs2026], here AP at effort "micro". That was the only effort whose quoted cost for the nested protocol (about 6.8 million tokens, against about 149 million for "high") fitted the service allowance. The unrestricted analysis had used effort "high", so hosted results are not compared across that boundary. Hosted fitting saw only training partitions. The conventional models and hosted TabPFN were therefore optimised and local TabPFN was not, an asymmetry meant to favour the comparators. Software versions are listed in Supplementary Note S2.

## Validation and performance measures

Every arm in every run used the same stratified 5-fold outer split (seed 42; 18 or 19 events per held-out fold). Within each outer training partition a stratified 4-fold inner split served for tuning and for choosing the threshold that maximised F1, which was then applied once to the outer fold, so nothing was selected on held-out data [@varma2006; @cawley2010]. The primary metric was AP of the pooled out-of-fold probabilities; a non-informative ranking has AP equal to the prevalence (0.0177). Precision–recall summaries are more informative than ROC curves when positives are rare [@davis2006; @saito2015; @boyd2013], but AP weights the highest-ranked patients most heavily [@mcdermott2024], so ROC-AUC is reported alongside. Secondary measures were the Brier score [@brier1950], the scaled Brier score (one minus the ratio to the Brier score of predicting the prevalence for everyone, 0.0174) [@steyerberg2010], the observed-to-expected ratio, the calibration slope [@cox1958; @vancalster2019], decile calibration plots, and sensitivity, precision and F1 at the inner-loop thresholds. Percentile 95% intervals came from 2,000 stratified bootstrap resamples of the stored predictions without refitting [@efron1979], and paired differences within or between runs used the same resamples. For each paired difference we report the share of resamples in which it was zero or less, writing "bootstrap P < 0.0005" when none was. These intervals do not include variation from refitting or fold assignment, which the fold ranges and the replicate address.

## Published score, associations and attributions

The published integer points were applied without refitting: 1 point each for diabetes, admission with acute myocardial infarction, recorded eGFR < 90 mL/min/1.73 m², three-vessel disease and a sirolimus-eluting stent, 3 for previous PCI, 4 for absence of post-dilation and 2 per stent per lesion [@wang2020]. The article is inconsistent about the coding of post-dilation, and before computing any metric we assigned the 4 points to its absence, in keeping with the coefficient, the points, the text and the known role of underexpansion [@fujii2005; @adriaenssens2017] (Supplementary Note S1). Because these are the score's derivation patients, its performance is apparent, and our ROC-AUC for the binary label is a different quantity from the published concordance index for time to event.

Exploratory associations used univariate tests with Benjamini–Hochberg control [@welch1947; @mann1947; @benjamini1995] and a 13-covariate logistic model (about 7 events per covariate) with Firth-penalised and bootstrap estimates [@peduzzi1996; @vansmeden2019; @riley2020; @firth1993; @heinze2002]. It was fitted with recorded eGFR (specification A), with recalculated eGFR (B), and with recalculated eGFR but without follow-up clopidogrel (C). Attributions for local TabPFN v3.5 and seven conventional models on the R3 matrix are described in Supplementary Note S2 [@kraskov2004; @friedman2001; @lundberg2017; @muschalik2024; @lei2018]. Covariates were chosen after screening, so the estimates are descriptive odds ratios for the recorded label, and attributions describe the fitted models rather than causation [@rudin2019]. Reporting follows TRIPOD+AI where applicable [@collins2024], and PROBAST informed the description of limitations [@wolff2019].

# Results

## Cohort

Table 1 summarises characteristics by outcome. Patients with VLST more often had diabetes (39.1% vs 25.4%), previous PCI (10.9% vs 1.8%), three-vessel disease (45.7% vs 27.9%) and a sirolimus-eluting stent (82.6% vs 68.8%), received more stents per lesion and longer total stent length, and less often underwent post-dilation (15.2% vs 49.0%). Creatinine was identical (72.4 vs 72.5 µmol/L), but recorded eGFR differed by 24 units. Cases also had a higher white-cell count (12.5 vs 8.8 × 10^9^/L), fasting glucose (7.8 vs 6.7 mmol/L), fibrinogen (3.37 vs 3.17 g/L), HbA1c (6.27% vs 5.80%) and LV (49.1 vs 44.5). Every patient was enrolled at an admission for ACS, so values drawn then should reflect the same acute phase in both groups; the file records no sampling time, so we cannot tell whether these differences describe a sicker index presentation or values obtained at another time. A few counts differ from the published table: previous PCI in 10 cases rather than 13, and myocardial infarction at admission in 3,095 controls and 65 cases rather than 3,046 and 72. The two published HbA1c columns are interchanged; the file's values are consistent with diabetes status (mean 7.61% among patients with diabetes in each group).

## Recording audit

The file was sorted by outcome, with all 92 cases in the last 92 rows. Laboratory values of controls were stored with three decimal places, those of cases with none to two. WBC was integer-valued in 74.2% of controls and in no case, and LV ended in an even digit in 65.1% of controls and 47.8% of cases (Table 2, Figure 2B). The precision probe, with no clinical values, reached AP 0.427 and ROC-AUC 0.952, and integer-valued WBC alone gave ROC-AUC 0.871.

Recorded eGFR reproduced the CKD-EPI 2009 value within one unit in 44.0% of controls and 54.3% of cases (Figure 2A). Most remaining controls had values 1.3 to 1.9 times the recalculated one, and no other documented equation explained the discrepancy (Supplementary Table S4). Unmatched controls would need a median body weight of 110 kg under Cockcroft–Gault, and their ratio of recorded to recalculated eGFR rose with age (r = 0.48), the reverse of what a clearance estimate would do. Recalculated eGFR was 91.9 and 91.5 mL/min/1.73 m² in the two groups. DAPT = 1 coincided with aspirin plus a P2Y12 inhibitor in all 2,260 such controls but in 27 of 35 cases. CaI was exactly 0.034 in 20 of 92 cases (21.7%) and 10 of 5,093 controls (0.2%), and survived the rounding as 0.03. LVEF of exactly 56% was recorded in 25.0% of cases and 14.4% of controls; no control addressed it.

## Main analysis (R3)

Table 3 and Figure 3 show pooled out-of-fold performance on the R3 matrix. Hosted TabPFN v3.5 had the highest AP, 0.475 (95% interval 0.381–0.583; ROC-AUC 0.957), followed by local v3.5 at 0.465 (0.372–0.567; ROC-AUC 0.947). Among tuned conventional models, AP was 0.266 (0.191–0.358) for XGBoost, 0.229 for LightGBM and 0.181 for CatBoost. Local TabPFN v3 reached 0.250, and logistic regression (0.094) and random forest (0.068) about four to five times the prevalence. Local v3.5 exceeded XGBoost by 0.199 (0.105–0.292) and LightGBM by 0.236 (0.135–0.328), and hosted TabPFN exceeded XGBoost by 0.209 (0.107–0.310), each with bootstrap P < 0.0005. Hosted and local v3.5 did not differ detectably (0.010, −0.032 to 0.055; zero or negative in 562 of 2,000 resamples). Fold AP ranged from 0.411 to 0.564 for hosted TabPFN, from 0.313 to 0.610 for local v3.5 and from 0.252 to 0.339 for XGBoost. At inner-fold thresholds, local v3.5 identified 45 of 92 events with 52 false positives, hosted TabPFN 43 with 55 and XGBoost 34 with 105.

Both v3.5 arms had a scaled Brier score of 0.28 (Figure 5). Local v3.5 was calibrated on average (observed-to-expected ratio 1.01, slope 1.10), and hosted TabPFN slightly under-predicted (1.23 and 1.20). The boosted trees had slopes of 0.40 to 0.57, and XGBoost, random forest and logistic regression had negative scaled Brier scores; logistic regression predicted a mean risk of 26.6% against an observed 1.8%, a consequence of class weighting. The replicate gave bit-identical predictions for every local and conventional arm except LightGBM (AP 0.214 rather than 0.229), and hosted AP of 0.478 (paired difference 0.002, −0.008 to 0.012; correlation of predictions 0.998). Precision equalisation lowered AP from 0.465 to 0.327 for local v3.5, from 0.266 to 0.206 for XGBoost, from 0.229 to 0.188 for LightGBM and from 0.181 to 0.136 for CatBoost; logistic regression and random forest changed by less than 0.01.

## Effect of each control

Table 4 and Figure 4 trace AP through the sequence of controls and the checks; Supplementary Table S5 and Supplementary Figure S2 give every arm of the first five runs. In the unrestricted analysis, hosted TabPFN v3.5 at effort high reached AP 0.921 (ROC-AUC 0.996), local v3.5 0.896, and default XGBoost and LightGBM 0.632 and 0.627. R1 lowered local v3.5 to 0.668 (difference 0.227, 0.152–0.305) and tuned XGBoost to 0.409. An earlier R1 run with default conventional models gave higher AP than the tuned versions for four of five (XGBoost 0.447, LightGBM 0.422, CatBoost 0.384, logistic regression 0.123), while local TabPFN gave identical results. R3 lowered AP by a further 0.203 (0.126–0.277) for local v3.5, 0.248 (0.167–0.320) for hosted TabPFN and 0.142 (0.059–0.226) for XGBoost. The lead of the best TabPFN arm over the best conventional arm was 0.289, 0.315 and 0.209 in the three stages. In the separate leakage contrast, retaining TSSI and WBC raised hold-out AP of every conventional model by 0.12 to 0.71, to above 0.95 for four of them (Supplementary Figure S1).

## Checks of the controls

Removing only the medication fields left local v3.5 at 0.899, whereas recalculating only eGFR lowered it to 0.656, within 0.013 (−0.033 to 0.007) of R1; XGBoost behaved alike (0.655 and 0.356). The whole fall to R1 therefore came from eGFR. Precision equalisation hardly changed the medication-only run (0.858), so recorded eGFR carried its information in its magnitude rather than its format.

Censoring CaI recovered little of the loss to R3 for local v3.5 (0.482; difference 0.017, −0.019 to 0.055), while hosted TabPFN gained 0.046 (0.011–0.079). Rounded WBC added 0.051 (0.002–0.105) for local v3.5 and nothing detectable for XGBoost (0.022, −0.043 to 0.093). LV in even millimetres added 0.034 (0.000–0.067); unrounded LV added 0.094 (0.048–0.138), of which 0.060 (0.027–0.092) came from the terminal-digit pattern. The least restrictive matrix reached 0.637, 0.172 (0.115–0.229) above R3 and not detectably below R1 (−0.031, −0.099 to 0.040), but precision equalisation lowered it to 0.467.

Removing every laboratory and echocardiographic field had the largest effect of any step. Index-anchored local v3.5 reached AP 0.143 (0.092–0.223) and ROC-AUC 0.805, 0.322 (0.211–0.416) below R3. It still exceeded the best conventional model, logistic regression (0.076), by 0.067 (0.019–0.137), while the tree ensembles fell to between 0.033 and 0.056, and it did not differ detectably from the frozen Wang score (0.040, −0.006 to 0.106). Local v3.5 was calibrated in this run (observed-to-expected ratio 1.00, slope 1.03, scaled Brier score 0.06), whereas every conventional model had a negative scaled Brier score. Precision equalisation changed no arm by more than 0.01.

In the negative control, decimal-precision indicators alone gave AP between 0.470 and 0.543 for every model except random forest (0.354), with ROC-AUC above 0.94. TabPFN v3.5 (0.543) did not differ detectably from CatBoost (0.529; 0.014, −0.030 to 0.055). Every model had a higher AP on formats alone than on the R3 matrix, by 0.078 (−0.029 to 0.184) for TabPFN v3.5 and 0.239 (0.125–0.349) for XGBoost.

## Comparison with the published score

The frozen Wang score gave ROC-AUC 0.801 and AP 0.103, with observed VLST rates of 0.51% at ≤ 7 points (16 of 3,135), 2.22% at 8–9 points (35 of 1,577) and 8.67% at ≥ 10 points (41 of 473) (Figure 7). The low- and high-risk group sizes equal those published. The published intermediate group (1,837) cannot be reconciled with the cohort total, whereas the file's 1,577 completes it and reproduces the published 2.2% rate. Reversing the post-dilation coding gave ROC-AUC 0.508. Basing the eGFR item on recalculated eGFR qualified 1,848 patients instead of 892 and gave ROC-AUC 0.789 and AP 0.090.

## Exploratory associations and attributions

With recorded eGFR (Table 5, specification A), previous PCI (odds ratio 6.71, 95% CI 2.88–15.61), LV (1.83 per SD) and WBC (1.97 per SD) were associated with higher odds of the recorded label, and post-dilation (0.15, 0.08–0.29), recorded eGFR (0.57 per SD, 0.45–0.72) and follow-up clopidogrel (0.48, 0.29–0.79) with lower odds; Firth estimates were almost identical. With recalculated eGFR (B), the eGFR estimate became 1.18 per SD (0.97–1.44), and 1.19 without clopidogrel (C). Other estimates moved little, although the number of diseased vessels (1.32, 1.04–1.67) and the sirolimus-eluting stent flag (1.81, 1.01–3.23 in C) now had intervals excluding 1.

For local TabPFN v3.5 on the R3 matrix, mean absolute Shapley values were largest for HbA1c (0.41), LDL cholesterol (0.36), stent brand (0.34), the two post-dilation fields (0.33 and 0.31), previous PCI (0.31) and binned LV (0.28), none above a tenth of the total of 5.31 (Figure 6A). Recalculated eGFR ranked 32nd, and HbA1c and LV were selected in all eight forward-selection resamples. Among the 21 conventional rankings, absence of post-dilation appeared in the top 20 of 15 and previous PCI in 9, and HbA1c ranked first in five (Figure 6B). On the R1 matrix CaI had ranked first under every method, and before R1 a field later removed or recalculated ranked first in 16 of 21 conventional rankings.

# Discussion

The first analysis of this public file suggested that TabPFN could identify nearly every patient who went on to have VLST, with AP 0.92 and ROC-AUC near 1. The audit showed why that figure should not be taken at face value. Besides antiplatelet fields recorded during follow-up, the file showed outcome-dependent recording differences that a flexible learner can exploit without any clinical signal: an eGFR that could not be reproduced from creatinine in most controls, different number formats, inconsistent derived fields in cases and a troponin value repeated in a fifth of cases. Addressed in stages, these lowered AP at every stage and in every model, and local TabPFN, whose settings never changed, lost about half of its AP. Under the strictest controls it still ranked the label better than tuned conventional learners, at about 27 times the prevalence. About two-thirds of that residual depended on laboratory and echocardiographic fields of undocumented timing; with only information fixed at the index procedure, AP was 0.14, about eight times the prevalence and close to the published score.

A fall from 0.90 to 0.47 invites the question of whether the controls discarded real clinical information along with the artefacts. The checks give a largely negative answer. The medication fields, the clearest case of leakage, contributed nothing, and the whole fall to R1 came from recorded eGFR, a field that could not be reproduced from its own inputs; that part of the fall is a correction rather than a loss. The R3 rules did have a cost, and relaxing them all recovered AP almost to the level of R1. The recovered discrimination, however, came from LV, including its terminal digits, and from WBC, precision equalisation removed much of it again, and these are the fields whose values look least like those of a single index admission. Every patient was admitted with ACS, yet cases had a white-cell count 3.7 × 10^9^/L higher than controls, together with higher fasting glucose, fibrinogen and HbA1c and a larger LV. A sicker index presentation could explain part of this, but so could sampling at a later time, including at the thrombotic event itself, and the file cannot distinguish the two. Without any such field TabPFN kept an AP of 0.14 and a ROC-AUC of 0.81, similar to the published score on the same patients and to the modest discrimination of other dedicated VLST scores [@dangas2012; @baran2011; @godschalk2018]. We regard this index-anchored estimate as the most defensible statement of what the file supports, and R3 as an upper bound.

These findings extend the literature on shortcut learning, in which imaging models recognised the hospital or scanner instead of the disease and failed at external sites [@zech2018; @degrave2021; @roberts2021], and on leakage, whose correction removed the apparent advantage of complex models in published studies [@kapoor2023]. Here the most damaging features were properties of recording rather than post-outcome variables: decimal precision, a renal field inconsistent with its inputs and a repeated placeholder. Just as the timing of laboratory tests can carry more prognostic information than their results [@agniel2018], the transcription of a deposited table can carry the label. These differences may have an innocent origin, such as separate abstraction of cases and controls, but they make an unaudited benchmark on this file uninterpretable.

The renal finding has clinical consequences. Recorded eGFR was 24 units lower in cases despite identical creatinine, and no documented equation reproduced the controls' values. A renal effect is clinically plausible. Chronic kidney disease brings persistent inflammation, endothelial injury, vascular calcification and altered platelet and coagulation function [@saeed2024]; renal impairment has been associated with stent thrombosis in large registries [@iakovou2005; @vanwerkum2009] and predicted thrombosis in the second year in ARRIVE [@baran2011]; and patients on haemodialysis fare worse after a stent thrombosis [@kakimoto2026]. That plausibility is what made the recorded difference persuasive. With eGFR recalculated, the inverse association disappeared, so a true renal effect remains possible but these data neither support nor refute it. One item of the published score depends on the recorded field, yet basing it on recalculated eGFR lowered the score's ROC-AUC only to 0.789, so its other items carry most of its discrimination.

The conventional models were tuned and local TabPFN was not, but tuning did not help them: in R1 four of five tuned models were worse than their defaults, as expected with about 14 events in each inner fold [@cawley2010; @riley2020]. TabPFN's advantage is consistent with its reported strengths on small tables [@hollmann2025] and contrasts with the rarity of gains over logistic regression in clinical prediction [@christodoulou2019] and the strength of tree ensembles on larger tabular benchmarks [@grinsztajn2022; @shwartzziv2022]. TabPFN also lost more AP than the conventional models as controls were added, 65% for v3 and 48% for v3.5. A model built to detect relations between columns will find an eGFR inconsistent with its creatinine as readily as a clinical association, so a high score for such a model is a reason to audit the data. The negative control showed that its lead under the controls did not come from reading number formats better, since every model did similarly on formats alone. Its lead in R3 therefore rests on the clinical values, and a smaller lead remained in the index-anchored matrix, where the tree ensembles fell close to the prevalence. Hosted thinking at effort micro added nothing detectable, and higher effort could not be tested within the quota.

Class weighting, common practice for rare outcomes, pulled the probabilities of logistic regression and the tree ensembles away from observed risk, in line with simulation evidence that imbalance corrections worsen calibration without improving discrimination [@goorbergh2022]. Unweighted local TabPFN was close to calibrated in R3 and in the index-anchored run. Calibration is essential for any model meant to inform decisions [@vancalster2019], but at this prevalence the upper deciles rest on few events.

The frozen score separated observed risk from 0.5% to 8.7%. TabPFN's higher AP in R3 does not show that machine learning is better: the score uses eight routine items against 75 columns, it was derived on these patients while the learners' predictions come from a file with residual recording differences, and it has been tested in an external cohort [@wang2020]. Restricted to information fixed at the index procedure, the learners' advantage disappeared: index-anchored TabPFN did not differ detectably from the score, and logistic regression on 59 predictors was no better than its eight items. A fair comparison would give both the same inputs, a fixed-horizon outcome and independent test data [@steyerberg2016].

The score itself was derived with care: it leaves out WBC and follow-up information, uses items recorded at the index procedure and was tested in a second cohort [@wang2020]. Some aspects of its derivation nevertheless bear on how its published performance is read. Predictors were selected by univariable screening and backward stepwise Cox regression with 92 events, and leave-one-out cross-validation in the original report lowered the c-statistic from 0.81 to 0.75 [@wang2020], so the derivation estimate of 0.80 is likely optimistic [@riley2020; @steyerberg2016]. Calibration was assessed mainly by the Hosmer–Lemeshow test, which has little power with so few events, rather than by calibration slope and intercept [@vancalster2019]. The predicted risk categories are not tied to a stated time horizon, although follow-up varied by more than a year. In addition to the post-dilation coding (Supplementary Note S1), the recorded eGFR on which one item rests could not be reproduced from creatinine, and some published counts differ from the deposited file (for example, previous PCI in 13 cases in the article and 10 in the file). None of these points changes the score's discrimination on the file, but together they argue for recalibration and validation at a fixed horizon before clinical use.

The clinical associations are exploratory. Previous PCI was the strongest and most consistent (odds ratio 6.2 to 6.7 across specifications). It may mark extensive disease, repeated vessel injury and several treated sites [@klein2023], and it appears in the original model and in the Dangas score [@wang2020; @dangas2012], although agreement within the same derivation data is not independent confirmation. In ARRIVE, prior myocardial infarction and multiple stenting predicted second-year thrombosis [@baran2011], and prior infarction was associated with late stent thrombosis after ACS in ATLAS ACS 2–TIMI 51 [@chi2024], whereas after primary PCI for ST-elevation infarction drug-eluting stent use was the only independent predictor of VLST [@brodie2012]. Post-dilation was associated with lower odds (0.15 in every specification) and ranked highly in every attribution method. It improves stent expansion and apposition, whose failure underlies very late events in imaging studies [@fujii2005; @taniwaki2016; @adriaenssens2017]; in PRESTIGE, however, neoatherosclerosis was almost as common as malapposition [@adriaenssens2017], and in a Swedish registry of over 90,000 stents post-dilation was not associated with less stent thrombosis and was associated with more restenosis [@frobert2013]. Because operators chose it, the association partly reflects the patients and lesions in which it was used.

LV was among the most influential features for TabPFN in R3. It has been read as an index of diastolic function, which carries prognostic weight after ACS [@richardson2008; @seko2019], but its range fits a left-ventricular end-diastolic dimension in millimetres, and reduced systolic function has been associated with stent thrombosis [@iakovou2005; @vanwerkum2009], though not specifically with definite VLST. Its terminal digits were worth an AP of 0.06 and its timing is as undocumented as that of the laboratory values, so whether ventricular size or function predicts VLST remains an open clinical question. The lower odds with follow-up clopidogrel agree with trials of prolonged P2Y12 inhibition [@mauri2014; @bonaca2015] and with the Dutch Stent Thrombosis Registry [@vanwerkum2009], but the field records treatment at an undocumented time and is coded inconsistently in cases. A raised WBC may reflect inflammation but also infection and much else, which is why Wang et al. left it out of their score [@wang2020], and in ATLAS ACS 2–TIMI 51 a high count was associated with early but not very late thrombosis [@chi2024]. Diabetes, HbA1c, stent number and length and fibrinogen had intervals including one, whereas the original Cox model retained diabetes, three-vessel disease, stents per lesion and stent type [@wang2020]; model form, adjustment set and only 92 events readily explain this, and an interval including one does not show that a variable is irrelevant. Glycaemic variables ranked highly in the attributions, and diabetes is an established correlate of stent thrombosis [@iakovou2005; @vanwerkum2009], but attribution ranks are not effect estimates [@rudin2019].

For investigators reusing this dataset, follow-up time, WBC and the medication fields should not be used as baseline predictors, eGFR should be recalculated, the CaI placeholder neutralised and the terminal digits of LV hidden, and results should be reported with and without the laboratory and echocardiographic fields until their sampling times are known. More generally, a very high classifier score on a public clinical table should prompt a recording audit and a staged report rather than a single number; our probe of decimal precision is simple to run, and fitting every model to it is a cheap negative control. For clinicians, the data do not support using these models to guide the duration of antiplatelet therapy, which needs evidence on ischaemic and bleeding outcomes [@yeh2016; @costa2017; @valgimigli2018]. A useful VLST model would need a defined prediction time, predictors available then, complete follow-up or a landmark or survival approach that handles censoring and competing death, external validation, and assessment of calibration and net benefit [@collins2024; @steyerberg2016; @vickers2006]. Wang et al.'s external cohort would be a natural first test if predictor definitions and measurement times can be harmonised [@wang2020]. Only a model that passed these steps should be used to plan follow-up or to inform antiplatelet decisions for individual patients.

## Strengths and limitations

The strengths of the study are a reproducible audit of a public dataset, one nested cross-validation shared by every model and stage, inner-loop tuning of every conventional comparator, paired bootstrap comparisons, a replicate run, a negative control and full reporting of every run. Every number can be regenerated from the stored predictions.

All analyses use one file from one centre in China, in patients treated for ACS [@wang2020], with only 92 events. The controls remove only the recording differences we detected; the LVEF pattern was not addressed, and precision equalisation still lowered AP in R3 by about a third. The controls were chosen after diagnostics on the same file and were not preregistered, and the seven checks were added after the R3 results were known, although each was specified before it was run and every one is reported. The index-anchored matrix discards values that may be genuine index measurements, so it is a conservative estimate. The label is not a fixed-horizon outcome, deaths after discharge are undocumented, and the measurement times of laboratory variables and the meaning of LV and CaI could not be confirmed because the original authors could not be reached. The evaluation used a single nested cross-validation per configuration, tuning with few events per inner fold, untuned local TabPFN and intervals conditional on the fitted predictions; LightGBM was not bit-reproducible, and hosted models ran on an undocumented service at different effort levels before and after R1. No independent cohort with the same variables was available. The association analyses had about seven events per covariate after screening, and attributions used one split and, for TabPFN, only the local model. Intravascular imaging, adherence over follow-up and other causes of a raised WBC were not recorded, the timing of antiplatelet use cannot be separated from differences in prescribing and follow-up care [@adriaenssens2017; @klein2023], and events not investigated by angiography, including sudden deaths, may have been missed.

# Conclusions

In the public derivation file of a published VLST score, the near-perfect discrimination first obtained with a tabular foundation model came largely from outcome-dependent recording differences, above all an eGFR inconsistent with creatinine, while the follow-up medication fields contributed nothing once eGFR was corrected. Under the strictest controls TabPFN still ranked the recorded label better than tuned conventional learners, and not because it read number formats better. Most of that remaining discrimination, however, rested on laboratory and echocardiographic fields of undocumented timing, and restricted to information fixed at the index procedure TabPFN did not detectably outperform the published eight-item score. The main analysis is therefore an upper bound for this file. A VLST model remains to be developed with clearly timed predictors and a fully observed outcome window, and validated in independent data.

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

Table: **Table 4.** Pooled out-of-fold AP across the sequence of controls and the checks of each control.

| Run (predictors) | TabPFN v3.5, local (95% interval) | Paired difference from reference (95% interval) | XGBoost | Logistic regression | TabPFN v3.5 after precision equalisation |
|:---|:---:|:---:|:---:|:---:|:---:|
| *Sequence of controls* | | | | | |
| Unrestricted (80) | 0.896 (0.845–0.943) | +0.227 (0.152–0.305) | 0.632^a^ | 0.260^a^ | 0.844 |
| R1 (76) | 0.668 (0.583–0.757) | +0.203 (0.126–0.277) | 0.409 | 0.096 | 0.443 |
| **R3, main analysis (75)** | **0.465 (0.372–0.567)** | — | **0.266** | **0.094** | **0.327** |
| *Components of R1* | | | | | |
| Medication fields removed only (76) | 0.899 (0.847–0.945) | +0.230 (0.154–0.312) | 0.655 | 0.213 | 0.858 |
| eGFR recalculated only (80) | 0.656 (0.569–0.745) | −0.013 (−0.033 to 0.007) | 0.356 | 0.144 | 0.462 |
| *Variants of R3* | | | | | |
| CaI censored at 0.1 (76) | 0.482 (0.391–0.585) | +0.017 (−0.019 to 0.055) | 0.234 | 0.093 | 0.322 |
| WBC kept, rounded (76) | 0.516 (0.422–0.625) | +0.051 (0.002–0.105) | 0.288 | 0.137 | 0.382 |
| LV in even millimetres (75) | 0.499 (0.405–0.600) | +0.034 (0.000–0.067) | 0.309 | 0.098 | 0.380 |
| LV unrounded (75) | 0.559 (0.465–0.655) | +0.094 (0.048–0.138) | 0.393 | 0.095 | 0.440 |
| Least restrictive (77)^b^ | 0.637 (0.547–0.730) | +0.172 (0.115–0.229) | 0.389 | 0.135 | 0.467 |
| Index-anchored (59)^c^ | 0.143 (0.092–0.223) | −0.322 (−0.416 to −0.211) | 0.056 | 0.076 | 0.141 |
| *Negative control* | | | | | |
| Recording format only (243)^d^ | 0.543 (0.451–0.637) | +0.078 (−0.029 to 0.184) | 0.505 | 0.500 | — |

Number of predictors in parentheses. All runs share the same outer folds and seed; intervals and paired differences use the same 2,000 stratified bootstrap resamples. The reference is R1 for the unrestricted analysis and the two components of R1, and R3 for R1 and every later row; differences are run minus reference. Hosted TabPFN was not run in the checks and is shown for the first five runs in Supplementary Table S5. ^a^Library defaults; conventional models were tuned in every later run. ^b^R1 with CaI censored at 0.1, LV in even millimetres and WBC rounded to whole numbers. ^c^R3 without any laboratory or echocardiographic field. ^d^Only the 243 decimal-precision indicators of the probe, with no clinical values; precision equalisation does not apply.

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

![**Figure 4.** Pooled out-of-fold AP of local TabPFN v3.5, XGBoost and logistic regression across the sequence of controls and the checks of each control, with 95% bootstrap intervals; number of predictors in parentheses. The main analysis (R3) is shaded. The dotted line marks the prevalence and the dashed line the AP of the frozen Wang score on the same patients. Conventional models used defaults in the unrestricted analysis and were tuned in every other run.](figures/Figure4_control_checks.png){width=100%}

![**Figure 5.** Calibration in the main analysis (R3). (A) Observed proportion with VLST against mean predicted probability in deciles of predicted risk; the dashed line is perfect calibration. Logistic regression and random forest lie outside the plotted range. (B) Scaled Brier score; values below zero are worse than predicting the prevalence for everyone, and the logistic-regression bar is truncated.](figures/Figure5_calibration.png){width=100%}

![**Figure 6.** Exploratory attributions on the R3 matrix. (A) Mean absolute Shapley value (class-1 logit scale) for local TabPFN v3.5 fitted on a 70% training split, over 1,556 held-out patients; the 12 largest of 75 features are shown. (B) Number of the 21 conventional-model rankings (seven models × three methods) in which a feature appeared among the top 20. Attributions describe the fitted models, not causal effects.](figures/Figure6_attribution.png){width=100%}

![**Figure 7.** Observed VLST rate by the frozen Wang integer score. Labels give events/patients at each score; shading marks the published low, intermediate and high categories, with their observed rates at the top. Pale bars are scores held by fewer than 20 patients, and the bar for the single patient with 16 points is truncated. The dashed line marks the prevalence.](figures/Figure7_wang_score.png){width=100%}

\newpage

# Supplementary material

## Supplementary Note S1. Coding of post-dilation in the published score

The file stores two exact complements, "1.1:1 post-dilation" and "no post-dilation". The original article lists "no post-dilation" with a regression coefficient of +1.93 and 4 risk points, and its abstract and discussion name the absence of post-dilation as a risk factor [@wang2020]. The same table gives a hazard ratio of 0.145, which equals exp(−1.93), and the published baseline table labels as "no post-dilation" the frequencies (49.0% of controls and 15.2% of cases) that the file stores under "1.1:1 post-dilation". Both of these entries are what a reversed reference category would produce, and neither can be reconciled with a positive coefficient and positive points. We therefore assigned the 4 points to absence of post-dilation before any metric was computed; the opposite coding gave ROC-AUC 0.508.

## Supplementary Note S2. Additional methods

*eGFR equations.* Creatinine was converted to mg/dL by dividing by 88.4. Besides the 2009 CKD-EPI equation without the race coefficient [@levey2009], we tested the 2021 CKD-EPI equation [@inker2021], the MDRD equation with constants 175 and 186 [@levey2006] and the modified MDRD equation for Chinese patients [@ma2006]. Agreement was a difference within ±2% of the recorded value. For the Cockcroft–Gault formula, which needs body weight [@cockcroft1976], we derived the weight that each recorded value would imply.

*Leakage contrast.* To show the scale of inflation a naive analysis would report, a with-leakage condition (TSSI and WBC retained, no rounding, brand codebook fitted on all rows) was contrasted with the unrestricted controls on one stratified 70/30 split (3,629 and 1,556 patients; 64 and 28 events). Seven conventional models were tuned by 5-fold grid search on AP, without oversampling. Because WBC and unrounded values are recording artefacts rather than leakage in the strict sense, the contrast measures the combined effect of these sources. With leakage, hold-out AP was 0.959 for LightGBM (0.668 without), 0.957 for random forest (0.487), 0.955 for XGBoost (0.592) and 0.951 for CatBoost (0.494).

*Software.* Benchmark runs used Python 3.12, tabpfn 9.2.0, tabpfn-client 0.7.1, scikit-learn 1.6.1, XGBoost 3.2.0, LightGBM 4.6.0, CatBoost 1.2.10 and PyTorch 2.10.0 on one NVIDIA T4 GPU. The unrestricted analysis used tabpfn 9.0.0 and tabpfn-client 0.6.0. The local v3.5 checkpoint is identical in both releases, and local TabPFN gave identical out-of-fold predictions in R1 under both software sets. The December checks ran the benchmark code unchanged from one generated notebook.

*Association analyses.* Continuous variables were compared with Welch's t-test when absolute skewness was ≤ 1 and excess kurtosis ≤ 3 [@welch1947], and with the Mann–Whitney U test otherwise [@mann1947]; binary variables with the χ² test, or Fisher's exact test when an expected count was below 5. Multiplicity within variable families was controlled by the Benjamini–Hochberg procedure [@benjamini1995]. The multivariable model included one representative of each collinear block chosen after the univariate screen, and was also fitted with Firth penalisation [@firth1993; @heinze2002] and in 2,000 bootstrap replicates.

*Attributions.* Attribution analyses used one stratified 70/30 split of the R3 matrix (seed 42): 3,629 training patients (64 events) and 1,556 held-out patients (28 events). For local TabPFN v3.5 we computed k-nearest-neighbour mutual information on the training rows [@kraskov2004]; repeated forward selection of 8 of 75 features in eight resamples, scored by AP in inner 3-fold cross-validation; partial dependence for binary features [@friedman2001]; and Shapley values for every held-out patient, estimated with shapiq through the TabPFN extensions package with a budget of 256 evaluations and the training rows as background [@lundberg2017; @muschalik2024]. Shapley values are on the class-1 logit scale; the baseline plus a patient's values reproduced the model's logit to within 0.0014. A rank-based consensus combined the three rankings. Seven conventional models were ranked by leave-one-covariate-out loss in AP [@lei2018], mean absolute SHAP value and forward selection by AP, on a fit/validation split of 4,148 and 1,037 patients, giving 21 rankings. The hosted model was not explained: one high-effort fit was quoted at about 5.9 million tokens, and Shapley estimation needs thousands of evaluations per patient.

## Supplementary Table S3. Registry of benchmark runs

| Run | Date (2026) | Predictors | Beyond the common controls | Conventional models | Hosted TabPFN | Role |
|:---|:---|:---:|:---|:---|:---|:---|
| Unrestricted | 17 Sep | 80 | — | Defaults | v3.5 and v3, effort high | Sensitivity |
| R1 | 16 Nov | 76 | Medication fields removed; eGFR and CKD fields recalculated | Random search | v3.5, effort micro | Sensitivity |
| R3 | 15 Nov | 75 | As R1; CaI removed; LV in 5-mm bins | Random search | v3.5, effort micro | Main |
| R3 replicate | 14 Nov | 75 | As R3 | Random search | v3.5, effort micro | Reproducibility |
| R3, CaI censored | 16 Nov | 76 | As R1; CaI floored at 0.1; LV in 5-mm bins | Random search | v3.5, effort micro | Sensitivity |
| R3 + rounded WBC | 19 Nov | 76 | As R3; WBC kept, rounded to whole numbers | Random search | Not run | Sensitivity |
| Least restrictive | 4 Dec | 77 | As R1; CaI floored at 0.1; LV in even millimetres; WBC kept, rounded | Random search | Not run | Check |
| R3, LV in even millimetres | 4 Dec | 75 | As R3; LV odd values lowered by 1 mm instead of 5-mm bins | Random search | Not run | Check |
| R3, LV unrounded | 4 Dec | 75 | As R3; LV unrounded | Random search | Not run | Check |
| Medication fields removed only | 4 Dec | 76 | Medication fields removed; recorded eGFR kept | Random search | Not run | Check |
| Index-anchored | 6 Dec | 59 | As R3; all laboratory and echocardiographic fields removed | Random search | Not run | Check |
| Recording format only | 6 Dec | 243 | Decimal-precision indicators only; no clinical values | Random search | Not run | Negative control |
| eGFR recalculated only | 6 Dec | 80 | eGFR and CKD fields recalculated; medication fields kept | Random search | Not run | Check |

All runs used the unmodified file, stratified 5 × 4 nested cross-validation with seed 42 and one NVIDIA T4 GPU. The common controls are exclusion of identifiers, TSSI and WBC; rounding of creatinine, CaI, fibrinogen and fasting glucose; and a stent-brand codebook fitted within training partitions. An earlier R1 run with default conventional models (7 November) is reported only for the comparison of tuned and default settings. The seven checks ran in two sessions of one generated notebook that executes the benchmark code unchanged for each configuration.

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

## Supplementary Table S5. Pooled out-of-fold AP (95% bootstrap interval) of every arm in the first five runs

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

Supplementary Tables S1 (variable dictionary) and S2 (search spaces and tuned settings), and the remaining supplementary tables, are provided as separate files generated from the analysis repository.

![**Supplementary Figure S1.** Leakage contrast on one stratified 70/30 split without oversampling: hold-out AP with leakage (follow-up time and WBC retained, no rounding, brand codebook fitted on all rows) and without leakage (common controls) for seven conventional models tuned by 5-fold grid search. The dotted line marks the prevalence.](figures/FigureS1_leakage_contrast.png){width=80%}

![**Supplementary Figure S2.** Pooled out-of-fold AP of every arm across the first five runs, with 95% bootstrap intervals. The main analysis (R3) is drawn in heavier blue. Hosted TabPFN ran at effort "high" in the unrestricted analysis and at "micro" afterwards; conventional models used defaults in the unrestricted analysis and were tuned afterwards. The dotted line marks the prevalence.](figures/FigureS2_sequence_all_arms.png){width=100%}
