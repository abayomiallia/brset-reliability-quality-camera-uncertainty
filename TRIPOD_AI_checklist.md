# TRIPOD+AI checklist, working draft, 10 November 2026, updated 30 December 2026

Reporting guideline: TRIPOD+AI (Collins et al., BMJ 2024;385:e078378), 27 items with 52 sub-items, for studies that develop or evaluate a prediction model. This study develops and evaluates a diagnostic classifier (referable DR), with an exploratory external test.

Source and caveat: the item list below comes from a summary of the published checklist (Oxford ORA copy), and the wording is paraphrased. The BMJ page could not be fetched from here. Copy each response into the official form from tripod-statement.org and check the wording item by item before submission. Table and figure numbers are provisional and will be renumbered at the end.

Status codes: DONE (reported in our files, to be written into the paper), PARTLY (some of it done), MANUSCRIPT (to be written), CHECK (needs a fact we do not have), GAP (not done), N/A.

## Table and figure numbers

Numbers in this document are the internal numbers used while the analyses were run. The paper (manuscript v4, 30 December 2026) renumbers them. Main tables: 1 to Table 6, 3 to Table 7, 5 to Table 8, 9 to Table 9, 12 to Table 10, 16 to Table 11, 18 to Table 12, 20 (compact) to Table 13, 22 to Table 14. Supplementary tables: 4 to S1, 6 to S2, 8 to S3, 10 to S4, 13 (GEE) to S5, 17 to S6, 19 to S7. Figures: 3 to Figure 2, 8 to Figure 3, 16 to Figure 4, 17 to Figure 5, 18 to Figure 6, 4 to S1, 6 to S2, 14 to S3. Internal Tables 2, 7, 11, 14, 15 and 21 and the internal supplementary Tables S1 to S13 of the study plan that are not listed here (group sizes S7, severity S8 and S9, confusion matrix S10, sex and age S11, external S12 and S13, camera error detection S5, camera conformal S6) are not in the paper; they exist as outputs in the repository scripts. The full mapping is at the end of RUN_ORDER.md.

| Item | Requirement (paraphrased) | Status | Where in our work | Action |
|---|---|---|---|---|
| **Title** | | | | |
| 1 | Title identifies the study as developing or evaluating a prediction model, with target population and outcome. | MANUSCRIPT | Title to say: development and evaluation of a deep learning classifier for referable diabetic retinopathy on fundus images, with robustness and uncertainty analysis. | Write title at the end. |
| **Abstract** | | | | |
| 2 | Abstract follows the separate TRIPOD+AI for Abstracts checklist. | MANUSCRIPT | Abstract not yet written. | Download the Abstracts checklist from tripod-statement.org when drafting. |
| **Introduction** | | | | |
| 3a | Healthcare context (diagnostic), rationale, existing models. | MANUSCRIPT | Diagnostic classification of referable DR; prior work on BRSET and FOCUS benchmark (Restrepo et al., 2026). | Write; cite related BRSET work after checking each reference. |
| 3b | Target population, intended purpose in the care pathway, intended users. | MANUSCRIPT | Model card A2: research use only, no clinical pathway. | State clearly that the model is not for clinical use. |
| 3c | Known health inequalities between sociodemographic groups. | MANUSCRIPT | BRSET page: aims to address under-representation of non-high-income populations; one nationality; race not provided. Literature on inequalities not in our files. | Literature paragraph needed (e.g. access to retinal screening); cite after verification. |
| 4 | Objectives, and whether development, evaluation or both. | DONE | Registered hypotheses H1 to H7b (Zenodo DOI 10.5281/zenodo.23957486); external test pre-specified (commit 998abbb). | Both development and evaluation; say the external test is exploratory. |
| **Methods** | | | | |
| 5a | Data sources for development and evaluation, rationale, representativeness. | DONE | DATA_DESCRIPTION.md sections 1 and 4; MODEL_AND_DATA_CARD.md Part B. | Add representativeness caveat (one country, two cameras). |
| 5b | Dates of participant data collection and follow-up. | PARTLY | BRSET: patients evaluated 2010 to 2020 (months not stated), cross-sectional, no follow-up. mBRSET and IDRiD dates: not in our files. | Take mBRSET and IDRiD dates from their pages; state that exact BRSET months are not reported. |
| 6a | Study setting, number and location of centres. | PARTLY | BRSET: three ophthalmology centres in Sao Paulo, Brazil (not named); camera used as proxy for centre. IDRiD: one eye clinic in Nanded, India. mBRSET centres: not in our files. | Take mBRSET setting from its page. |
| 6b | Eligibility criteria. | DONE | BRSET provider criteria: fovea-centred 45 degree images with both temporal arcades; angiograms, non-retinal and duplicate images excluded. Our exclusions: none for BRSET; mBRSET 280 ungraded images. | Add to Methods. |
| 6c | Treatments received and how handled. | DONE | BRSET records comorbidities and insulin use (mostly missing, unused); no treatment data used as predictor or outcome. | State that treatment was not used. |
| 7 | Data preprocessing and quality checks, including across sociodemographic groups. | DONE | Stage 0 audit (missing data, near-duplicates, label conflicts, quality flags); preprocessing in model card A1; subgroup counts S7, S10, S11. | Add one sentence that preprocessing was identical for all groups. |
| 8a | Outcome definition, time horizon, how and when assessed, rationale. | PARTLY | Referable DR = ICDR >= 2 from the dataset grade; time horizon not applicable (cross-sectional). | Rationale for the ICDR >= 2 threshold; citation. |
| 8b | If subjective, assessors' qualifications and demographics. | DONE | BRSET: one retinal specialist ophthalmologist labelled all images, criteria set by the research group; no demographics or agreement reported. mBRSET: two ophthalmologists plus adjudicator. IDRiD: experts not named. | State that qualifications and demographics are not reported beyond this. |
| 8c | Actions to blind outcome assessment. | DONE | Blinding is not described on the BRSET page. | State not reported. |
| 9a | How initial predictors were chosen and any pre-selection. | DONE | Predictors are image pixels only; no clinical predictors used. | One sentence in Methods. |
| 9b | Define all predictors, timing, blinding. | DONE | Input: cropped, resized 384 px green channel (model card A1); camera, quality flag, sex, age used only for subgroup analysis, not as inputs. | Say this explicitly. |
| 9c | If predictor measurement is subjective, assessors' details. | N/A | Pixels are not subjective measurements. The quality flags are dataset labels (see 8b). | State not applicable. |
| 10 | How the study size was determined, justification. | GAP | No a priori calculation; fixed dataset. Precision statement: 145 test positives give about +/-4.9 points half-width for sensitivity. | Report as fixed dataset with a precision statement; replace the approximation with S10 CIs. |
| 11 | Missing data handling and why data omitted. | DONE | Age missing 33% (not used as input, subgroup only); no missing ICDR, quality or finding values; mBRSET 280 ungraded excluded. | Add to Methods. |
| 12a | How data were used and partitioned. | DONE | Patient-level 70/15/15 split, seed 42, checksum published; validation used for checkpoint, threshold, temperature, conformal calibration; test for all reported results. | Add the flowchart (see 20a). |
| 12b | How predictors were handled (rescaling, transformation, standardisation). | DONE | Crop, resize, green channel, ImageNet normalisation (timm config); four transforms compared in Stage 3. | Confirm normalisation constants from the saved run config. |
| 12c | Model type and rationale, build steps, hyperparameter tuning, internal validation. | DONE | Model card A1; Methods 3.2 of the paper (learning-rate search, seed 0); winner rule; limitations 6 to 9. | State that tuning used seed 0 only. |
| 12d | Heterogeneity across clusters, handled and quantified. | DONE | Patient-level cluster bootstrap; GEE interaction tests (Table 13); camera as proxy for centre; limitations 3b and 5c. | Say centre could not be modelled (no centre column). |
| 12e | Performance measures and plots, rationale, model comparisons. | DONE | AUROC, AUPRC, sensitivity, specificity, PPV, ECE, Brier, NLL, conformal coverage, error-detection AUROC; Holm families; descriptive-only rule. | Methods paragraph listing measures. |
| 12f | Model updating arising from evaluation. | DONE | Recalibration and temperature scaling (Table 19); target-camera calibration in S6; no retraining or refitting after test. | State that no model was updated after viewing test results. |
| 12g | For evaluation, how predictions were calculated. | DONE | Ensemble mean of 5 sigmoids; float32 final predictions; external datasets scored with the fixed BRSET threshold, temperature and quantiles. | Add. |
| 13 | Class imbalance methods and any recalibration. | DONE | No class weights or resampling (5.9% prevalence); recalibration in Table 19. | State that no imbalance method was used and why. |
| 14 | Approaches to model fairness and rationale. | PARTLY | Subgroup analysis by camera, quality, sex, age band (S7, S10, S11); no mitigation; BRSET provides no race or ethnicity. | Say subgroup evaluation only, no mitigation, and that ethnicity is not available. |
| 15 | Model output, rationale and how thresholds were set. | DONE | Probability and binary label; threshold 0.3319 fixed on validation for 90% sensitivity; conformal sets; limitation 10b. | Add. |
| 16 | Differences between development and evaluation data in setting, eligibility, outcome, predictors. | DONE | Table 22 and limitation 27 (devices, grading protocols, prevalence 5.9%, 17.6%, 62.6%). | Add one table or paragraph comparing datasets. |
| 17 | Ethics committee and consent or waiver. | PARTLY | BRSET approved by the UNIFESP review board (CAAE 33842220.7.0000.5505), consent waived. Our study is a secondary analysis of de-identified data; author states no university approval is needed because no human subjects were directly involved. Manuscript v4 has no ethics statement yet: add one. | Write the statement; add mBRSET and IDRiD ethics lines from their pages. |
| **Open science** | | | | |
| 18a | Funding source and funder's role. | DONE | No external funding (author statement, 16 December 2026). | Use: This research received no external funding. |
| 18b | Conflicts of interest and financial disclosures, all authors. | DONE | The authors declare no conflicts of interest (author statement, 16 December 2026). | Use this wording; confirm with co-authors if any. |
| 18c | Where the protocol can be accessed. | DONE | PREREGISTRATION on GitHub release v1.0-preregistration, Zenodo DOI 10.5281/zenodo.23957486; POST_REGISTRATION_CHANGES.md. In manuscript v4: Methods 3.1 (registration paragraph) and Data and Code Availability. | Cite both. |
| 18d | Registration details. | DONE | Pre-registered on Zenodo and GitHub, not in a clinical trial or prediction-model registry. | State exactly that. |
| 18e | Data availability. | DONE | BRSET and mBRSET via PhysioNet credentialed access; IDRiD CC BY 4.0; no images, labels or identifier files released. Manuscript v4 Data Availability states this. | Write the statement; no PhysioNet reply received, so no BRSET or mBRSET images are shown in the paper. |
| 18f | Analytical code availability. | PARTLY | Repository (MIT) holds the pre-registration; newer Stage 4 and 5 scripts to be added with the v1.1 release. Manuscript v4 Code Availability names release v1.1; done when v1.1 is tagged. | Commit scripts, notes and RUN_ORDER.md at release; tag; archive on Zenodo. |
| **Patient and public involvement** | | | | |
| 19 | Patient and public involvement, or statement that there was none. | MANUSCRIPT | None. | State there was none. |
| **Results** | | | | |
| 20a | Participant flow, numbers with and without the outcome. | PARTLY | Counts known (S7, DATA_DESCRIPTION.md); flowchart not drawn. | Draw one flowchart: 16,266 images to splits to subsets, plus external datasets. |
| 20b | Participant characteristics overall and by data source, missing data, demographic differences. | DONE | Table 6 of manuscript v4 (train 11,384 images, 5,966 patients, 639 referable, confirmed). | None. |
| 20c | For evaluation, compare predictor and outcome distributions with development data. | PARTLY | Prevalence and device compared (Table 22); image appearance not compared quantitatively. | Optional: state image size and field of view differences; no further analysis planned. |
| 21 | Number of participants and events in each analysis. | DONE | Table S7; Table 22 sample rows; cells below 30 events marked descriptive. | Keep n in every table. |
| 22 | Full model details enabling predictions and third-party evaluation, with access restrictions. | PARTLY | Architecture and hyperparameters documented; weights not released (licence question unresolved); code released at v1.1. | Resolve whether weights can be shared; otherwise state the restriction. |
| 23a | Performance with confidence intervals, including key subgroups. | DONE | Tables 3 to 22, S8 to S12; patient-level cluster-bootstrap 95% CIs. | None. |
| 23b | Heterogeneity in performance across clusters. | PARTLY | Camera and quality subgroups; external datasets; no per-centre analysis possible. | Say centre analysis was not possible. |
| 24 | Results of any model updating. | DONE | Table 19; S6 (camera calibration). | None. |
| **Discussion** | | | | |
| 25 | Overall interpretation, including fairness. | MANUSCRIPT | Findings in limitations 10b, 17b, 28 to 30; the registered clinician review was not done. | Write; interpret external results as exploratory. |
| 26 | Limitations and effects on bias, uncertainty, generalisability. | DONE | limitations_and_deviations.md (items 1 to 32). | Condense into Discussion. |
| 27a | How poor-quality or unavailable input data should be assessed and handled. | PARTLY | Uncertainty does not detect low quality (native AUROC 0.535); dataset quality flags are not available at deployment. | Write a paragraph; a separate quality-control step would be needed before use. |
| 27b | User interaction requirements and expertise needed. | MANUSCRIPT | Not a deployed tool. | State not applicable for research use; describe what human oversight would be needed. |
| 27c | Next steps for applicability and generalisability. | MANUSCRIPT | External test, clinician review of errors, prospective evaluation. | Write. |

## Counts (52 sub-items)
DONE 30, GAP 1, MANUSCRIPT 9, N/A 1, PARTLY 11

## Still open
- Dates, setting and ethics lines for mBRSET and IDRiD from their pages (5b, 6a, 17); ethics statement in the manuscript (17).
- Decision on sharing model weights (22).
- Flowchart (20a). Train counts (20b) are confirmed.
- Citations for the introduction (3a, 3c) and the outcome rationale (8a).
